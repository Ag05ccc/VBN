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

import gc
import logging
from dataclasses import dataclass, field, replace
from pathlib import Path
from collections.abc import Callable
from typing import Any

from vns.benchmark.real_dataset_runner import RealBenchmarkOptions, RealDataBenchmarkRunner
from vns.core.geo import bearing_deg
from vns.datatest.config import DataTestConfig
from vns.datatest.reference_db import build_reference_db
from vns.simulation.camera_model import CameraModel

logger = logging.getLogger(__name__)


def _close_runtime_object(obj: Any) -> None:
    close = getattr(obj, "close", None)
    if callable(close):
        close()


def _release_runtime_models(runner: Any) -> None:
    bundle = getattr(runner, "matcher_bundle", None)
    if bundle is not None:
        relocalizer = getattr(bundle, "relocalizer", None)
        if relocalizer is not None:
            _close_runtime_object(getattr(relocalizer, "descriptor_extractor", None))
            _close_runtime_object(getattr(relocalizer, "verifier", None))
            try:
                relocalizer.descriptor_extractor = None
            except Exception:
                pass
            try:
                relocalizer.verifier = None
            except Exception:
                pass
            bundle.relocalizer = None
        for attr in ("extractor", "patch_extractor", "lightglue_matcher", "verifier"):
            _close_runtime_object(getattr(bundle, attr, None))
            try:
                setattr(bundle, attr, None)
            except Exception:
                pass
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        logger.debug("Could not release runtime CUDA cache", exc_info=True)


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
        return dict(use_fusion=True, high_rate=True, high_rate_backend=cfg.high_rate_backend,
                    high_rate_match_interval=cfg.high_rate_match_interval, low_rate_every_n=10 ** 9,
                    low_rate_run_on_loss=False, fusion_gate_k=cfg.fusion_gate_k)
    if mode == "fusion":
        return dict(use_fusion=True, high_rate=True, high_rate_backend=cfg.high_rate_backend,
                    high_rate_match_interval=cfg.high_rate_match_interval,
                    low_rate_every_n=max(1, int(cfg.low_rate_every_n)),
                    low_rate_uncertainty_m=cfg.low_rate_uncertainty_m,
                    low_rate_run_on_loss=cfg.low_rate_run_on_loss,
                    fusion_gate_k=cfg.fusion_gate_k)
    raise ValueError(f"unknown mode {mode!r} (low_rate|high_rate|fusion)")


def run_datatest_pipeline(
    cfg: DataTestConfig,
    mode: str = "fusion",
    *,
    synth_camera: bool = False,
    should_stop: Callable[[], bool] | None = None,
    wait_if_paused: Callable[[], None] | None = None,
    on_event: Callable[[Any], None] | None = None,
) -> DataTestResult:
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

    if should_stop is not None and should_stop():
        raise RuntimeError("DataTest run stopped before reference build")
    refdb = build_reference_db(cfg, seq)
    if should_stop is not None and should_stop():
        raise RuntimeError("DataTest run stopped after reference build")
    poses = frames_to_nav_states(
        seq.frames, default_alt_m=cfg.default_alt_m,
        source=f"datatest:{cfg.dataset}:{seq.sequence_id}",
    )
    # A/B render test: with synth_camera, leave external_frame_source=None so the
    # runner renders each query FROM the reference mosaic (same domain as the
    # index) -- isolates plumbing/geometry/param bugs from the real-camera vs
    # satellite domain gap. Real photos otherwise.
    # timestamps = the SAME t_sec values the trajectory NavStates carry, so the
    # source is pose-keyed (idempotent per pose). The legacy cursor desyncs by
    # one frame per low_rate fix in fusion/high_rate (matcher + coast tracker
    # pull counts differ per step) -- the F1 frame/pose sync bug.
    frame_source = (
        None
        if synth_camera
        else RealImageFrameSource(
            [f.image_path for f in seq.frames],
            timestamps=[s.t_sec for s in poses],
        )
    )
    use_runtime_gate = cfg.use_gate and cfg.matcher == "faiss"
    runtime_top_k = cfg.top_k
    if use_runtime_gate:
        runtime_top_k = min(refdb.n_tiles, max(cfg.top_k, cfg.gate_top_k))

    opts = TestFlightOptions(
        cfg_override=refdb.cfg_dict,
        external_trajectory=tuple(poses),
        external_frame_source=frame_source,
        matcher=cfg.matcher,
        fov_deg=cfg.fov_deg,
        search_radius_m=cfg.search_radius_m,
        max_search_radius_m=cfg.max_search_radius_m,
        top_k=runtime_top_k,
        no_gate=not use_runtime_gate,
        conf_threshold=cfg.gate_conf_threshold,
        gate_max_speed_ms=cfg.gate_max_speed_ms,
        gate_min_radius_m=cfg.gate_min_radius_m,
        gate_margin=cfg.gate_margin,
        gate_conf_ratio=cfg.gate_conf_ratio,
        gate_select=cfg.gate_select,
        lightglue_verify=cfg.lightglue_verify,
        fix_min_margin=cfg.fix_min_margin,
        fix_uncertainty_m=cfg.fix_uncertainty_m,
        fix_reacquire_after=cfg.fix_reacquire_after,
        verify_min_inliers=cfg.verify_min_inliers,
        verify_min_score=cfg.verify_min_score,
        verify_search_radius_m=cfg.verify_search_radius_m,
        verify_max_candidates=cfg.verify_max_candidates,
        verify_fine_zoom=cfg.verify_fine_zoom,
        # Finer reference mosaic the verifier renders from (built by
        # build_reference_db when cfg.verify_fine_zoom is on; None otherwise so the
        # verifier uses the coarse retrieval mosaic).
        verify_mosaic=refdb.verify_mosaic,
        match_gsd=cfg.match_gsd,
        high_rate_gsd_m=cfg.high_rate_gsd_m,
        use_gpu=True,
        include_frames=True,
        include_match_debug=cfg.include_match_debug,
        **_mode_flags(mode, cfg),
    )
    # Hand the runner the grouped RunConfig. TestFlightOptions stays the ergonomic
    # flat builder here (the per-mode _mode_flags dict spans several groups); the
    # grouping happens in one place via to_run_config().
    runner = TestFlightRunner(opts.to_run_config())
    if cfg.query_preprocess and getattr(runner.matcher_bundle, "mode", None) == "faiss":
        from vns.datatest.query_preprocess import QueryImagePreprocessor, QueryPreprocessOptions

        runner.matcher_bundle.query_preprocessor = QueryImagePreprocessor(
            options=QueryPreprocessOptions(
                enabled=True,
                square=cfg.query_square,
                match_gsd=cfg.query_match_gsd,
                north_up=cfg.query_north_up,
                canvas_px=cfg.query_canvas_px,
            ),
            tile_gsd_m=float(runner.mosaic.gsd_m),
            fov_deg=cfg.fov_deg,
        )
    events = []
    event_iter = iter(runner.iter_events())
    while True:
        if wait_if_paused is not None:
            wait_if_paused()
        if should_stop is not None and should_stop():
            break
        try:
            event = next(event_iter)
        except StopIteration:
            break
        if should_stop is not None and should_stop():
            break
        events.append(event)
        if on_event is not None:
            on_event(event)
    metrics = flight_metrics(events, elapsed_s=0.0, false_lock_threshold_m=cfg.false_lock_threshold_m)
    metrics["diagnostics"] = _diagnostics_from_events(events)

    cfg.result_json.parent.mkdir(parents=True, exist_ok=True)
    _write_replay_json(cfg, seq, refdb, metrics, events, mode=mode)
    logger.info("DataTest pipeline mode=%s: CEP50=%s held=%s", mode,
                metrics.get("cep50_m"), metrics.get("held_rate"))
    result = DataTestResult(
        dataset=cfg.dataset, sequence_id=seq.sequence_id, n_tiles=refdb.n_tiles,
        n_frames=len(seq.frames), evaluated_frames=metrics.get("evaluated_frames"),
        cep50_m=metrics.get("cep50_m"), cep90_m=metrics.get("cep90_m"),
        held_rate=metrics.get("held_rate"), passed=True, bbox=refdb.bbox,
        result_json=cfg.result_json, suite=None, events=events,
    )
    _release_runtime_models(runner)
    del runner
    return result


def _diagnostics_from_events(events: list) -> dict:
    retrieval = []
    query_pre = 0
    held = 0
    accepted = 0
    for ev in events:
        status = str(getattr(ev, "status", ""))
        if status == "accepted":
            accepted += 1
        if status.startswith("held"):
            held += 1
        debug = getattr(ev, "matcher_debug", None) or {}
        if not isinstance(debug, dict):
            continue
        if debug.get("query_preprocess"):
            query_pre += 1
        diag = debug.get("retrieval")
        if isinstance(diag, dict):
            retrieval.append(diag)

    def finite(values):
        vals = [float(v) for v in values if v is not None]
        return vals

    def mean(values):
        vals = finite(values)
        return None if not vals else sum(vals) / len(vals)

    def pct(num: int, den: int) -> float | None:
        return None if den <= 0 else num / den

    n = len(retrieval)
    nearest_in = sum(1 for d in retrieval if d.get("gt_nearest_in_topk"))
    nearest_top1 = sum(1 for d in retrieval if d.get("gt_nearest_top1"))
    topk_geo_500 = sum(1 for d in retrieval if (d.get("topk_best_error_m") is not None and float(d["topk_best_error_m"]) <= 500.0))
    topk_geo_1000 = sum(1 for d in retrieval if (d.get("topk_best_error_m") is not None and float(d["topk_best_error_m"]) <= 1000.0))
    return {
        "frames": len(events),
        "accepted": accepted,
        "held": held,
        "retrieval_frames": n,
        "query_preprocess_frames": query_pre,
        "gt_nearest_in_topk_rate": pct(nearest_in, n),
        "gt_nearest_top1_rate": pct(nearest_top1, n),
        "topk_geo_recall_500m": pct(topk_geo_500, n),
        "topk_geo_recall_1000m": pct(topk_geo_1000, n),
        "mean_top1_error_m": mean(d.get("top1_error_m") for d in retrieval),
        "mean_topk_best_error_m": mean(d.get("topk_best_error_m") for d in retrieval),
        "mean_gt_nearest_error_m": mean(d.get("gt_nearest_error_m") for d in retrieval),
    }


def _candidates(ev) -> list:
    """Top-K FAISS/retrieval candidate centers [[lat,lon],...] for the debug map."""
    out = []
    for c in (getattr(ev, "candidates", None) or [])[:5]:
        if hasattr(c, "to_dict"):
            d = c.to_dict()
            lat = d.get("lat")
            lon = d.get("lon")
        else:
            d = {}
            lat = getattr(c, "lat", None)
            lon = getattr(c, "lon", None)
        if lat is not None and lon is not None:
            if d:
                out.append(d)
            else:
                out.append([float(lat), float(lon)])
    return out


def _event_payload(ev) -> dict:
    """Serialize a runtime event for Atlas DataTest replay.

    Keep the same shape as Atlas Test Flight recordings whenever possible so
    the DataTest tab can reuse the Map/Replay debug renderers.
    """
    if hasattr(ev, "to_dict"):
        return ev.to_dict()

    tp = getattr(ev, "true_position", None)
    ep = getattr(ev, "estimated_position", None)
    return {
        "frame_index": int(getattr(ev, "frame_index", 0)),
        "total_frames": int(getattr(ev, "total_frames", 0)),
        "t_sec": float(getattr(ev, "t_sec", getattr(ev, "frame_index", 0))),
        "matcher": str(getattr(ev, "matcher", "")),
        "status": str(getattr(ev, "status", "")),
        "true_position": (
            None if tp is None else {
                "lat": float(tp.lat),
                "lon": float(tp.lon),
                "alt_m": getattr(tp, "alt_m", None),
                "heading_deg": getattr(tp, "heading_deg", None),
            }
        ),
        "estimated_position": (
            None if ep is None else {
                "lat": float(ep.lat),
                "lon": float(ep.lon),
                "alt_m": getattr(ep, "alt_m", None),
                "heading_deg": getattr(ep, "heading_deg", None),
            }
        ),
        "footprint": getattr(ev, "footprint", []) or [],
        "estimated_footprint": getattr(ev, "estimated_footprint", None),
        "error_m": getattr(ev, "error_m", None),
        "candidates": _candidates(ev),
        "matcher_debug": getattr(ev, "matcher_debug", None),
        "zoom": getattr(ev, "zoom", None),
        "uncertainty_m": getattr(ev, "uncertainty_m", None),
        "low_rate_ran": getattr(ev, "low_rate_ran", True),
        "schedule_reason": getattr(ev, "schedule_reason", None),
    }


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
    from vns.runtime.footprint import camera_footprint_polygon

    for i, ev in enumerate(events):
        event_data = _event_payload(ev)
        tp = event_data.get("true_position")
        ep = event_data.get("estimated_position")
        img = str(frames[i].image_path) if i < len(frames) else None
        frame = frames[i] if i < len(frames) else None
        alt_m = (
            getattr(frame, "alt_m", None)
            if frame is not None and getattr(frame, "alt_m", None) is not None
            else cfg.default_alt_m
        )
        heading_deg = (
            getattr(frame, "heading_deg", None)
            if frame is not None and getattr(frame, "heading_deg", None) is not None
            else (tp or {}).get("heading_deg") or 0.0
        )
        if tp is not None and not event_data.get("footprint"):
            event_data["footprint"] = camera_footprint_polygon(
                lat=float(tp["lat"]),
                lon=float(tp["lon"]),
                alt_m=float(alt_m),
                fov_deg=cfg.fov_deg,
                heading_deg=float(heading_deg),
            )
        if ep is not None and not event_data.get("estimated_footprint"):
            event_data["estimated_footprint"] = camera_footprint_polygon(
                lat=float(ep["lat"]),
                lon=float(ep["lon"]),
                alt_m=float(alt_m),
                fov_deg=cfg.fov_deg,
                heading_deg=float(heading_deg),
            )
        pts.append({
            "i": i,
            "frame_index": int(event_data.get("frame_index", i)),
            "t_sec": float(event_data.get("t_sec", i)),
            "gt": ([float(tp["lat"]), float(tp["lon"])] if tp is not None else None),
            "est": ([float(ep["lat"]), float(ep["lon"])] if ep is not None else None),
            "err": (
                None if event_data.get("error_m") is None
                else float(event_data["error_m"])
            ),
            "status": str(event_data.get("status", "")),
            "cand": event_data.get("candidates", []),
            "image": img,
            "event": event_data,
        })
    payload = {
        "dataset": cfg.dataset,
        "sequence_id": seq.sequence_id,
        "run": cfg.result_dir.name,
        "reference_run": cfg.work_dir.name,
        "reference_source": cfg.reference_source,
        "tile_source": cfg.tile_source,
        "mode": mode,
        "matcher": cfg.matcher,
        "backbone": cfg.backbone,
        "descriptor": cfg.descriptor,
        "zoom": cfg.zoom,
        "gated": bool(cfg.use_gate),
        "gate_select": cfg.gate_select,
        "lightglue_verify": bool(cfg.lightglue_verify),
        "match_gsd": bool(cfg.match_gsd),
        "query_preprocess": bool(cfg.query_preprocess),
        "query_square": bool(cfg.query_square),
        "query_match_gsd": bool(cfg.query_match_gsd),
        "query_north_up": bool(cfg.query_north_up),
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
        "diagnostics": per_seq.get("diagnostics") or {},
        "points": pts,
    }
    out = cfg.replay_json
    out.write_text(json.dumps(payload), encoding="utf-8")
    # Small sidecar with everything except the per-frame points: run listings
    # (Atlas /api/datatest/runs) read THIS instead of json.loads-ing the full
    # replay, which grows to 100s of MB with per-frame debug images.
    summary = {k: v for k, v in payload.items() if k != "points"}
    (out.parent / "datatest_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return out


def run_datatest(
    cfg: DataTestConfig,
    *,
    should_stop: Callable[[], bool] | None = None,
    wait_if_paused: Callable[[], None] | None = None,
) -> DataTestResult:
    """Run one real-flight DataTest and return a CEP summary."""
    if wait_if_paused is not None:
        wait_if_paused()
    if should_stop is not None and should_stop():
        raise RuntimeError("DataTest run stopped before start")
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
    if wait_if_paused is not None:
        wait_if_paused()
    if should_stop is not None and should_stop():
        raise RuntimeError("DataTest run stopped")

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
