"""Real-data benchmark runner -- a SIBLING of ``TestFlightRunner``.

This is the Track-B counterpart to ``vns.runtime.test_flight.TestFlightRunner``.
It is a *separate* runner (it does NOT import or modify the ``test_flight``
god-object): instead of synthesising camera frames by cropping the satellite
mosaic at simulated poses, it feeds **real captured frames** (with their
recorded ground-truth pose) through the SAME proven matcher dispatch and the
SAME metric/result stack:

    DatasetSequence (GT frames + ref map)
        -> RecordedPoseSource  (NavigationState built DIRECTLY from GT)
        -> RealImageFrameSource (the captured frame per pose, in lockstep)
        -> match_frame(frame_source=...)  /  match_real_frame(...)
        -> error_m via geo.haversine_m
        -> summarize_errors / flight_metrics
        -> BenchmarkCaseResult per sequence
        -> BenchmarkSuiteResult (+ cross-sequence rollup in .metadata)

This produces the first NON-SYNTHETIC CEP for the system.

Reference-DB strategy (real run)
--------------------------------
The reference database the matcher localizes against is built ONCE per dataset
from the dataset's shipped satellite map (UAV-VisLoc ``satelliteNN.tif`` /
AerialVL ``small_map`` GeoTIFF) via the EXISTING
``vns.pipeline.dataset_preparation`` pipeline (extract_tile_features ->
build_faiss_index) driven by a per-dataset config (mirror
``configs/real_data_template.yaml``). The matcher bundle is then assembled by
``vns.pipeline.matcher_factory.build_matcher_bundle`` exactly as the synthetic
path does -- this runner is source-agnostic about which matcher it drives.

GSD-band caveat (the real-run tuning step, NOT a code blocker)
--------------------------------------------------------------
Per project memory, FAISS/LightGlue localization only works when the QUERY GSD
lands in the matcher's working band (e.g. z15 sweet spot ~2400 ft). Real
captures have their own native GSD (UAV-VisLoc drone frames, AerialVL frames),
which will generally NOT match the reference map's GSD out of the box. Landing
the query GSD in-band -- by choosing the reference zoom, resampling the query,
or using ``match_gsd`` crop-rescaling -- is the first tuning step of the real
run. The code here is GSD-agnostic; it will faithfully report whatever CEP the
chosen GSD produces (including a degenerate all-held / large-error result if the
band is wrong), which is exactly the diagnostic you want.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from vns.benchmark.flight_compare import flight_metrics
from vns.benchmark.results import BenchmarkCaseResult, BenchmarkSuiteResult
from vns.core.geo import haversine_m
from vns.datasets.base import DatasetSequence, frames_to_nav_states
from vns.pipeline.frame_matcher import (
    FrameMatchOptions,
    FrameMatchState,
    _dispatch_matcher,
)
from vns.pipeline.matcher_factory import MatcherBundle
from vns.runtime.events import PositionEstimate, RuntimeCandidate, TestFlightEvent
from vns.simulation.frame_source import RealImageFrameSource

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RealBenchmarkOptions:
    """Scenario knobs for a real-data benchmark run.

    The matcher itself (template / faiss / patch / lightglue) is decided by the
    ``MatcherBundle.mode`` that is built for the run; these are the per-frame
    matching/eval parameters shared across all modes.
    """

    matcher: str = "faiss"
    fov_deg: float = 60.0
    default_alt_m: float = 500.0
    search_radius_m: float = 2000.0
    max_search_radius_m: float | None = None
    top_k: int = 10
    false_lock_threshold_m: float = 200.0
    # Pass/fail gates for each sequence's graded case.
    max_cep90_m: float | None = None  # None -> sanity-only (finite CEP) grading.
    max_held_rate: float = 0.95


@dataclass
class _SequenceRunResult:
    sequence_id: str
    events: list[TestFlightEvent]
    elapsed_s: float


class RealDataBenchmarkRunner:
    """Drive the proven matcher over real captured sequences.

    Parameters
    ----------
    sequences : the dataset sequences to benchmark (from a ``DatasetAdapter``).
    mosaic    : the georeferenced reference map the matcher localizes against
                (a ``TileMosaic`` built from the dataset's shipped satellite map).
                A single mosaic is assumed for the whole benchmark; per-sequence
                maps are a future extension (rebuild + re-run per sequence).
    matcher_bundle : a source-agnostic ``MatcherBundle`` from
                ``build_matcher_bundle`` (or a lightweight template bundle for
                tests / smoke runs).
    camera    : optional ``CameraModel``; only used by matcher modes that
                re-render from the mosaic (e.g. ``template`` raw-crop path is NOT
                used here -- real frames are passed straight through). May be
                ``None`` for the real-frame path.
    gate      : optional spatial gate (forwarded to the matcher dispatch).
    options   : :class:`RealBenchmarkOptions`.
    """

    def __init__(
        self,
        sequences: Sequence[DatasetSequence],
        *,
        mosaic: Any,
        matcher_bundle: MatcherBundle,
        camera: Any = None,
        gate: Any = None,
        options: RealBenchmarkOptions | None = None,
    ) -> None:
        self.sequences = list(sequences)
        self.mosaic = mosaic
        self.matcher_bundle = matcher_bundle
        self.camera = camera
        self.gate = gate
        self.options = options or RealBenchmarkOptions()
        # Per-sequence raw events, populated by run(); lets callers (e.g. the
        # DataTest map renderer) visualize GT-vs-estimate per frame after a run.
        self.events_by_sequence: dict[str, list[TestFlightEvent]] = {}

    # -- public API ------------------------------------------------------

    def run(self) -> BenchmarkSuiteResult:
        """Run every sequence and produce a graded ``BenchmarkSuiteResult``."""
        cases: list[BenchmarkCaseResult] = []
        per_sequence: dict[str, Any] = {}
        all_errors: list[float] = []
        total_frames = 0

        for seq in self.sequences:
            run_result = self._run_sequence(seq)
            self.events_by_sequence[seq.sequence_id] = run_result.events
            metrics = flight_metrics(
                run_result.events,
                elapsed_s=run_result.elapsed_s,
                false_lock_threshold_m=self.options.false_lock_threshold_m,
            )
            case = self._build_case(seq, metrics)
            cases.append(case)
            per_sequence[seq.sequence_id] = {
                "passed": case.passed,
                "n_frames": len(seq.frames),
                "cep50_m": metrics.get("cep50_m"),
                "cep90_m": metrics.get("cep90_m"),
                "max_error_m": metrics.get("max_error_m"),
                "evaluated_frames": metrics.get("evaluated_frames"),
                "held_rate": metrics.get("held_rate"),
                "false_lock_rate": metrics.get("false_lock_rate"),
            }
            total_frames += len(seq.frames)
            all_errors.extend(
                float(e.error_m)
                for e in run_result.events
                if e.error_m is not None and e.estimated_position is not None
            )

        rollup = self._cross_sequence_rollup(all_errors, total_frames, per_sequence)
        suite = BenchmarkSuiteResult.create(
            name="real_data_benchmark",
            cases=cases,
            metadata={
                "datasets": sorted({s.dataset_name for s in self.sequences}),
                "matcher": self.matcher_bundle.mode,
                "camera_realism": "real_capture",  # the whole point of Track-B.
                "n_sequences": len(self.sequences),
                "scenario": {
                    "fov_deg": self.options.fov_deg,
                    "default_alt_m": self.options.default_alt_m,
                    "search_radius_m": self.options.search_radius_m,
                    "top_k": self.options.top_k,
                    "false_lock_threshold_m": self.options.false_lock_threshold_m,
                },
                "per_sequence": per_sequence,
                "rollup": rollup,
                "gsd_band_caveat": (
                    "Real query GSD must land in the matcher's working band; "
                    "out-of-band GSD degrades CEP. See module docstring."
                ),
            },
        )
        return suite

    # -- per-sequence ----------------------------------------------------

    def _run_sequence(self, seq: DatasetSequence) -> _SequenceRunResult:
        poses = frames_to_nav_states(
            seq.frames,
            default_alt_m=self.options.default_alt_m,
            source=f"dataset:{seq.dataset_name}:{seq.sequence_id}",
        )
        frame_source = RealImageFrameSource([f.image_path for f in seq.frames])
        frame_source.reset()

        frame_options = FrameMatchOptions(
            fov_deg=self.options.fov_deg,
            search_radius_m=self.options.search_radius_m,
            max_search_radius_m=self.options.max_search_radius_m,
            top_k=self.options.top_k,
        )
        match_state = FrameMatchState(
            last_good_lat=poses[0].lat if poses else 0.0,
            last_good_lon=poses[0].lon if poses else 0.0,
            last_good_t_sec=poses[0].t_sec if poses else 0.0,
        )

        events: list[TestFlightEvent] = []
        start = time.perf_counter()
        n = len(poses)
        for i, pose in enumerate(poses):
            prev = poses[i - 1] if i > 0 else None
            frame = frame_source.get_frame(pose)
            if frame is None:
                events.append(self._skipped_event(pose, i, n))
                continue
            result = self._match_real_frame(
                frame=frame,
                frame_index=i,
                state=pose,
                previous_state=prev,
                match_state=match_state,
                options=frame_options,
            )
            events.append(self._event_from_result(result, pose, i, n))
        elapsed = time.perf_counter() - start
        return _SequenceRunResult(sequence_id=seq.sequence_id, events=events, elapsed_s=elapsed)

    def _match_real_frame(
        self,
        *,
        frame: Any,
        frame_index: int,
        state: Any,
        previous_state: Any | None,
        match_state: FrameMatchState,
        options: FrameMatchOptions,
    ):
        """Dispatch a PRE-LOADED real frame to the configured matcher.

        For ``faiss`` / ``patch`` / ``lightglue`` the existing ``_dispatch_matcher``
        consumes the frame directly, so we reuse it verbatim (frozen seam). The
        ``template`` matcher's runtime path re-renders a raw crop from the mosaic
        (not what we want for a real frame), so for that mode we call the template
        matcher's ``match()`` on the real frame directly -- the same matcher
        object, just fed the real capture.
        """
        bundle = self.matcher_bundle
        if bundle.mode == "template":
            return self._match_real_template(frame, state, options)
        return _dispatch_matcher(
            frame=frame,
            frame_index=frame_index,
            state=state,
            previous_state=previous_state,
            camera=self.camera,
            mosaic=self.mosaic,
            matchers=bundle,
            gate=self.gate,
            options=options,
            match_state=match_state,
        )

    def _match_real_template(self, frame: Any, state: Any, options: FrameMatchOptions):
        """Template matching on a real frame (resized to the expected footprint).

        Reuses the proven ``TemplateMatcher`` and wraps its dict result in the
        same ``MatchResult`` shape the rest of the stack consumes.
        """
        from vns.matching.results import MatchResult

        matcher = self.matcher_bundle.template_matcher
        ref_lat = self.gate.position[0] if (self.gate and self.gate.position) else state.lat
        ref_lon = self.gate.position[1] if (self.gate and self.gate.position) else state.lon
        result = matcher.match(
            frame,
            alt_m=state.alt_m,
            fov_deg=options.fov_deg,
            ref_lat=ref_lat,
            ref_lon=ref_lon,
            raw=False,
        )
        gate_radius = options.search_radius_m if options.search_radius_m > 0 else None
        if result is None:
            return MatchResult.held("held_no_match", gate_radius_m=gate_radius)
        return MatchResult.accepted(result, gate_radius_m=gate_radius)

    # -- event construction ---------------------------------------------

    def _event_from_result(
        self, result: Any, pose: Any, frame_index: int, total_frames: int
    ) -> TestFlightEvent:
        true_pos = PositionEstimate(
            lat=float(pose.lat), lon=float(pose.lon), alt_m=float(pose.alt_m),
            heading_deg=float(pose.heading_deg),
        )
        best = result.best
        est_pos = None
        error_m = None
        uncertainty_m = None
        if best is not None:
            est_pos = PositionEstimate(lat=float(best["lat_center"]), lon=float(best["lon_center"]))
            error_m = haversine_m(
                float(pose.lat), float(pose.lon),
                float(best["lat_center"]), float(best["lon_center"]),
            )
            if best.get("uncertainty_m") is not None:
                uncertainty_m = float(best["uncertainty_m"])
        candidates = [RuntimeCandidate.from_match(m) for m in result.candidates]
        return TestFlightEvent(
            frame_index=frame_index,
            total_frames=total_frames,
            t_sec=float(pose.t_sec),
            matcher=self.matcher_bundle.mode,
            status=result.status,
            true_position=true_pos,
            estimated_position=est_pos,
            footprint=[],
            error_m=error_m,
            gate_radius_m=result.gate_radius_m,
            candidates=candidates,
            matcher_debug=result.debug,
            uncertainty_m=uncertainty_m,
        )

    def _skipped_event(self, pose: Any, frame_index: int, total_frames: int) -> TestFlightEvent:
        return TestFlightEvent(
            frame_index=frame_index,
            total_frames=total_frames,
            t_sec=float(pose.t_sec),
            matcher=self.matcher_bundle.mode,
            status="skipped_frame",
            true_position=PositionEstimate(lat=float(pose.lat), lon=float(pose.lon)),
            estimated_position=None,
            footprint=[],
            error_m=None,
        )

    # -- grading ---------------------------------------------------------

    def _build_case(self, seq: DatasetSequence, metrics: dict[str, Any]) -> BenchmarkCaseResult:
        cep90 = metrics.get("cep90_m")
        held_rate = metrics.get("held_rate")
        opt = self.options

        checks = {
            "has_evaluated_frames": bool(int(metrics.get("evaluated_frames", 0)) > 0),
            "produced_finite_cep": bool(cep90 is not None and np.isfinite(cep90)),
            "held_rate_within_cap": bool(held_rate is None or held_rate <= opt.max_held_rate),
        }
        if opt.max_cep90_m is not None:
            checks["cep90_within_floor"] = bool(cep90 is not None and cep90 <= opt.max_cep90_m)
        passed = all(checks.values())

        return BenchmarkCaseResult(
            name=f"real::{seq.dataset_name}::{seq.sequence_id}",
            tier="benchmark-real",
            description=(
                f"Real captured frames from {seq.dataset_name} sequence "
                f"{seq.sequence_id} localized against its shipped reference map."
            ),
            passed=passed,
            metrics=metrics,
            thresholds={
                "max_cep90_m": opt.max_cep90_m,
                "max_held_rate": opt.max_held_rate,
            },
            details={
                "checks": checks,
                "dataset": seq.dataset_name,
                "sequence": seq.sequence_id,
                "satellite_map": str(seq.satellite_map_path) if seq.satellite_map_path else None,
                "n_frames": len(seq.frames),
            },
            records=[],
        )

    def _cross_sequence_rollup(
        self, errors: list[float], total_frames: int, per_sequence: dict[str, Any]
    ) -> dict[str, Any]:
        """Pooled CEP across every accepted frame of every sequence."""
        arr = np.asarray(errors, dtype=np.float64)
        n_passed = sum(1 for v in per_sequence.values() if v.get("passed"))
        if arr.size == 0:
            return {
                "total_frames": total_frames,
                "pooled_accepted_frames": 0,
                "pooled_cep50_m": None,
                "pooled_cep90_m": None,
                "pooled_mean_error_m": None,
                "pooled_max_error_m": None,
                "sequences_passed": n_passed,
                "sequences_total": len(per_sequence),
            }
        return {
            "total_frames": total_frames,
            "pooled_accepted_frames": int(arr.size),
            "pooled_cep50_m": float(np.percentile(arr, 50)),
            "pooled_cep90_m": float(np.percentile(arr, 90)),
            "pooled_mean_error_m": float(arr.mean()),
            "pooled_max_error_m": float(arr.max()),
            "sequences_passed": n_passed,
            "sequences_total": len(per_sequence),
        }
