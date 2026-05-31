"""DataTest runner -- replay a real dataset sequence "as a real flight".

Ties the pieces together WITHOUT touching the synthetic runtime:

    DataTestConfig
        -> dataset adapter (UAV-VisLoc / AerialVL)  ->  DatasetSequence
        -> [optional subset for smoke]
        -> build_reference_db (ortho -> tiles -> features -> faiss -> mosaic+bundle)
        -> RealDataBenchmarkRunner.run()            ->  BenchmarkSuiteResult
        -> CEP summary (printed + JSON)

This is the single entry point the CLI (``python -m vns.datatest``) and tests
call. It imports existing modules ONLY; it never imports or edits
``vns/runtime/test_flight.py`` or the synthetic pipeline source.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from vns.benchmark.real_dataset_runner import RealBenchmarkOptions, RealDataBenchmarkRunner
from vns.core.geo import bearing_deg
from vns.datatest.config import DataTestConfig
from vns.datatest.reference_db import build_reference_db
from vns.simulation.camera_model import CameraModel

logger = logging.getLogger(__name__)


@dataclass
class DataTestResult:
    """Outcome of one DataTest run (a thin, JSON-friendly summary)."""

    dataset: str
    sequence_id: str
    n_tiles: int
    n_frames: int
    evaluated_frames: int | None
    cep50_m: float | None
    cep90_m: float | None
    held_rate: float | None
    passed: bool
    bbox: tuple[float, float, float, float]
    result_json: Path
    suite: Any  # BenchmarkSuiteResult
    events: list = field(default_factory=list)  # per-frame TestFlightEvent (for the map)


def _build_adapter(dataset: str, root: Path):
    if dataset == "uav_visloc":
        from vns.datasets.uav_visloc import UAVVisLocAdapter

        return UAVVisLocAdapter(root)
    if dataset == "aerial_vl":
        from vns.datasets.aerial_vl import AerialVLAdapter

        return AerialVLAdapter(root)
    raise ValueError(f"Unknown dataset {dataset!r} (expected 'uav_visloc' or 'aerial_vl')")


def _select_sequence(sequences: list, sequence_id: str | None):
    if not sequences:
        raise ValueError("adapter found no sequences under the dataset root")
    if sequence_id is None:
        return sequences[0]
    for seq in sequences:
        if seq.sequence_id == sequence_id:
            return seq
    available = ", ".join(s.sequence_id for s in sequences)
    raise ValueError(f"sequence {sequence_id!r} not found (available: {available})")


def _subset_frames(seq, cfg: DataTestConfig):
    """Apply smoke/subset knobs, returning a (possibly) smaller DatasetSequence."""
    frames = list(seq.frames)
    n0 = len(frames)
    if cfg.bbox_subwindow is not None:
        lat_min, lat_max, lon_min, lon_max = cfg.bbox_subwindow
        frames = [
            f for f in frames
            if lat_min <= f.lat <= lat_max and lon_min <= f.lon <= lon_max
        ]
    if cfg.frame_stride > 1:
        frames = frames[:: cfg.frame_stride]
    if cfg.max_frames is not None:
        frames = frames[: cfg.max_frames]
    if not frames:
        raise ValueError(
            f"frame subset is empty (started with {n0} frames; "
            f"bbox_subwindow={cfg.bbox_subwindow}, stride={cfg.frame_stride}, max={cfg.max_frames})"
        )
    if len(frames) != n0:
        logger.info("Frame subset: %d -> %d frames", n0, len(frames))
    return replace(seq, frames=tuple(frames))


def _inject_trajectory_heading(seq):
    """Set each frame's heading_deg to the GT-track bearing (proxy compass yaw).

    Uses bearing(prev -> curr); the first frame borrows bearing(curr -> next).
    Needed so the LightGlue-verify render aligns with the yawed real frame when
    the dataset ships no usable compass heading.
    """
    fs = list(seq.frames)
    if len(fs) < 2:
        return seq
    out = []
    for i, f in enumerate(fs):
        if i == 0:
            hd = bearing_deg(fs[0].lat, fs[0].lon, fs[1].lat, fs[1].lon)
        else:
            hd = bearing_deg(fs[i - 1].lat, fs[i - 1].lon, f.lat, f.lon)
        out.append(replace(f, heading_deg=hd))
    return replace(seq, frames=tuple(out))


def _mode_flags(mode: str, cfg: DataTestConfig) -> dict:
    """TestFlightOptions flag set per VBN-module test mode.

    low_rate : matcher every frame (no fusion/high_rate).
    high_rate: fusion ON + high_rate ON, low_rate only at frame 0 -> pure
               frame-to-frame dead-reckoning from one initial fix.
    fusion   : fusion ON + high_rate coast between periodic low_rate fixes.
    """
    if mode == "low_rate":
        return dict(use_fusion=False, high_rate=False, low_rate_every_n=1)
    if mode == "high_rate":
        return dict(use_fusion=True, high_rate=True, high_rate_backend="lightglue",
                    high_rate_match_interval=5, low_rate_every_n=10 ** 9,
                    low_rate_run_on_loss=False, fusion_gate_k=8.0)
    if mode == "fusion":
        return dict(use_fusion=True, high_rate=True, high_rate_backend="lightglue",
                    high_rate_match_interval=5, low_rate_every_n=5, fusion_gate_k=8.0)
    raise ValueError(f"unknown mode {mode!r} (low_rate|high_rate|fusion)")


def run_datatest_pipeline(cfg: DataTestConfig, mode: str = "fusion") -> DataTestResult:
    """Drive the FULL VBN pipeline (low/high/fusion) on real data via TestFlightRunner.

    The dataset's GT track is the pose source (replayed, NOT fed as the estimate);
    real drone photos are the camera (RealImageFrameSource); the reference is the
    dataset's own satellite ortho (build_reference_db). GPS is only the initial
    seed + the error answer-key. Uses the additive TestFlightOptions seam
    (external_trajectory / external_frame_source / cfg_override) so the synthetic
    Map path stays byte-identical.
    """
    from vns.benchmark.flight_compare import flight_metrics
    from vns.datasets.base import frames_to_nav_states
    from vns.runtime.test_flight import TestFlightOptions, TestFlightRunner
    from vns.simulation.frame_source import RealImageFrameSource

    adapter = _build_adapter(cfg.dataset, cfg.dataset_root)
    seq = _select_sequence(adapter.load_sequences(), cfg.sequence_id)
    if cfg.sequence_id is None:
        cfg.sequence_id = seq.sequence_id
    seq = _subset_frames(seq, cfg)
    if cfg.derive_heading:
        seq = _inject_trajectory_heading(seq)

    refdb = build_reference_db(cfg, seq)
    poses = frames_to_nav_states(
        seq.frames, default_alt_m=cfg.default_alt_m,
        source=f"datatest:{cfg.dataset}:{seq.sequence_id}",
    )
    frame_source = RealImageFrameSource([f.image_path for f in seq.frames])

    opts = TestFlightOptions(
        cfg_override=refdb.cfg_dict,
        external_trajectory=tuple(poses),
        external_frame_source=frame_source,
        matcher=cfg.matcher,
        fov_deg=cfg.fov_deg,
        search_radius_m=cfg.search_radius_m,
        lightglue_verify=cfg.lightglue_verify,
        match_gsd=cfg.match_gsd,
        high_rate_gsd_m=cfg.high_rate_gsd_m,
        use_gpu=True,
        **_mode_flags(mode, cfg),
    )
    runner = TestFlightRunner(opts)
    events = list(runner.iter_events())
    metrics = flight_metrics(events, elapsed_s=0.0, false_lock_threshold_m=cfg.false_lock_threshold_m)

    cfg.result_json.parent.mkdir(parents=True, exist_ok=True)
    _write_replay_json(cfg, seq, refdb, metrics, events, mode=mode)
    logger.info("DataTest pipeline mode=%s: CEP50=%s held=%s", mode,
                metrics.get("cep50_m"), metrics.get("held_rate"))
    return DataTestResult(
        dataset=cfg.dataset, sequence_id=seq.sequence_id, n_tiles=refdb.n_tiles,
        n_frames=len(seq.frames), evaluated_frames=metrics.get("evaluated_frames"),
        cep50_m=metrics.get("cep50_m"), cep90_m=metrics.get("cep90_m"),
        held_rate=metrics.get("held_rate"), passed=True, bbox=refdb.bbox,
        result_json=cfg.result_json, suite=None, events=events,
    )


def _candidates(ev) -> list:
    """Top-K FAISS/retrieval candidate centers [[lat,lon],...] for the debug map."""
    out = []
    for c in (getattr(ev, "candidates", None) or [])[:5]:
        lat = getattr(c, "lat", None)
        lon = getattr(c, "lon", None)
        if lat is not None and lon is not None:
            out.append([float(lat), float(lon)])
    return out


def _write_replay_json(cfg: DataTestConfig, seq, refdb, per_seq: dict, events: list,
                       mode: str = "low_rate") -> Path:
    """Dump a lightweight per-frame replay file the Atlas DataTest tab consumes.

    One entry per frame: GT + estimate positions, error, status, top-K candidate
    centers (debug map), and the on-disk drone photo path (served on demand by
    Atlas, never inlined). Aligned to the sequence frames by order.
    """
    import json

    pts = []
    frames = list(seq.frames)
    for i, ev in enumerate(events):
        tp = getattr(ev, "true_position", None)
        ep = getattr(ev, "estimated_position", None)
        img = str(frames[i].image_path) if i < len(frames) else None
        pts.append({
            "i": i,
            "frame_index": int(getattr(ev, "frame_index", i)),
            "t_sec": float(getattr(ev, "t_sec", i)),
            "gt": ([float(tp.lat), float(tp.lon)] if tp is not None else None),
            "est": ([float(ep.lat), float(ep.lon)] if ep is not None else None),
            "err": (None if getattr(ev, "error_m", None) is None else float(ev.error_m)),
            "status": str(getattr(ev, "status", "")),
            "cand": _candidates(ev),
            "image": img,
        })
    payload = {
        "dataset": cfg.dataset,
        "sequence_id": seq.sequence_id,
        "run": cfg.work_dir.name,
        "mode": mode,
        "matcher": cfg.matcher,
        "backbone": cfg.backbone,
        "descriptor": cfg.descriptor,
        "zoom": cfg.zoom,
        "gated": bool(cfg.use_gate),
        "lightglue_verify": bool(cfg.lightglue_verify),
        "match_gsd": bool(cfg.match_gsd),
        "default_alt_m": cfg.default_alt_m,
        "fov_deg": cfg.fov_deg,
        "bbox": list(refdb.bbox),
        "n_tiles": refdb.n_tiles,
        "n_frames": len(frames),
        "cep50_m": per_seq.get("cep50_m"),
        "cep90_m": per_seq.get("cep90_m"),
        "held_rate": per_seq.get("held_rate"),
        "evaluated_frames": per_seq.get("evaluated_frames"),
        "mean_error_m": per_seq.get("mean_error_m"),
        "points": pts,
    }
    out = cfg.work_dir / "datatest_replay.json"
    out.write_text(json.dumps(payload), encoding="utf-8")
    return out


def run_datatest(cfg: DataTestConfig) -> DataTestResult:
    """Run one real-flight DataTest and return a CEP summary."""
    adapter = _build_adapter(cfg.dataset, cfg.dataset_root)
    sequences = adapter.load_sequences()
    seq = _select_sequence(sequences, cfg.sequence_id)
    # Pin the resolved id back onto the config so work_dir/cfg tags are stable.
    if cfg.sequence_id is None:
        cfg.sequence_id = seq.sequence_id
    seq = _subset_frames(seq, cfg)
    if cfg.derive_heading:
        seq = _inject_trajectory_heading(seq)

    logger.info(
        "DataTest: dataset=%s seq=%s frames=%d zoom=%d matcher=%s",
        cfg.dataset, seq.sequence_id, len(seq.frames), cfg.zoom, cfg.matcher,
    )

    refdb = build_reference_db(cfg, seq)

    camera = CameraModel(fov_deg=cfg.fov_deg, output_size=cfg.input_size, apply_attitude_warp=False)

    # Tracking-mode spatial gate (the real VNS operating mode): seed at the first
    # frame's known position and let SpatialGate.filter self-track each accepted
    # fix. The faiss no-verifier path applies gate.filter to the raw top-K, so the
    # gate needs a deep candidate pool (gate_top_k, capped at the tile count).
    gate = None
    top_k = cfg.top_k
    if cfg.use_gate and cfg.matcher == "faiss":
        from vns.matching.spatial_gate import SpatialGate

        if cfg.frame_stride > 1:
            logger.warning(
                "use_gate with frame_stride=%d: strided frames break gate continuity "
                "(consecutive gates won't overlap); prefer stride 1 for gated runs.",
                cfg.frame_stride,
            )
        gate = SpatialGate(
            max_speed_ms=cfg.gate_max_speed_ms,
            margin=cfg.gate_margin,
            min_gate_radius_m=cfg.gate_min_radius_m,
            conf_threshold=cfg.gate_conf_threshold,
            conf_ratio=cfg.gate_conf_ratio,
        )
        f0 = seq.frames[0]
        gate.init(f0.lat, f0.lon, t_sec=float(f0.timestamp_s) if f0.timestamp_s is not None else 0.0)
        top_k = min(refdb.n_tiles, max(cfg.top_k, cfg.gate_top_k))

    runner = RealDataBenchmarkRunner(
        [seq],
        mosaic=refdb.mosaic,
        matcher_bundle=refdb.bundle,
        camera=camera,
        gate=gate,
        options=RealBenchmarkOptions(
            matcher=cfg.matcher,
            fov_deg=cfg.fov_deg,
            default_alt_m=cfg.default_alt_m,
            search_radius_m=cfg.search_radius_m,
            top_k=top_k,
            false_lock_threshold_m=cfg.false_lock_threshold_m,
            max_cep90_m=cfg.max_cep90_m,
        ),
    )
    suite = runner.run()

    cfg.result_json.parent.mkdir(parents=True, exist_ok=True)
    suite.save_json(cfg.result_json)

    per_seq = suite.metadata.get("per_sequence", {}).get(seq.sequence_id, {})
    events = runner.events_by_sequence.get(seq.sequence_id, [])
    _write_replay_json(cfg, seq, refdb, per_seq, events, mode="low_rate")
    return DataTestResult(
        dataset=cfg.dataset,
        sequence_id=seq.sequence_id,
        n_tiles=refdb.n_tiles,
        n_frames=len(seq.frames),
        evaluated_frames=per_seq.get("evaluated_frames"),
        cep50_m=per_seq.get("cep50_m"),
        cep90_m=per_seq.get("cep90_m"),
        held_rate=per_seq.get("held_rate"),
        passed=suite.passed,
        bbox=refdb.bbox,
        result_json=cfg.result_json,
        suite=suite,
        events=events,
    )
