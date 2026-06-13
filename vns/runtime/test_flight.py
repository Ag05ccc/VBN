"""Headless test-flight runner for VBN."""

from __future__ import annotations

import copy
import json
import logging
import math
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterable

if TYPE_CHECKING:
    from vns.runtime.run_config import RunConfig

import numpy as np

from vns.core.config import load_config, resolve_config_path
from vns.core.geo import route_length_m
from vns.evaluation.metrics import summarize_errors
from vns.pipeline.frame_matcher import (
    FrameMatchOptions,
    FrameMatchOutput,
    FrameMatchState,
    match_frame,
)
from vns.pipeline.matcher_factory import MatcherFactoryOptions, build_matcher_bundle
from vns.pipeline.simulation_factory import (
    RouteOptions,
    SimulationBundle,
    SimulationOptions,
    build_waypoints,
    build_runner,
    build_simulation_bundle,
)
from vns.runtime.events import (
    PositionEstimate,
    RuntimeCandidate,
    TestFlightEvent,
    encode_frame_b64,
)
from vns.runtime.event_serialization import (
    # Atlas/base64 event-serialization helpers were extracted to their own module
    # (pure transforms of matcher output + mosaic crops). Re-imported under their
    # original private names so every internal call site and the external test
    # import (test_flight._lightglue_match_viz_b64) keep working unchanged.
    finite_float as _finite_float,
    lightglue_match_viz_b64 as _lightglue_match_viz_b64,
    matcher_debug as _matcher_debug,
    matcher_debug_from_output as _matcher_debug_from_output,
    mosaic_crop_b64 as _mosaic_crop_b64,
    mosaic_crop_bounds as _mosaic_crop_bounds,
    optional_int as _optional_int,
    points as _points,
    search_area_bounds as _search_area_bounds,
    tuple2 as _tuple2,
)
from vns.runtime.footprint import camera_footprint_polygon
from vns.simulation.camera_model import CameraModel
from vns.simulation.mosaic import TileMosaic
from vns.tiles.database import TileDatabase

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TestFlightOptions:
    """Thin flat-kwarg compatibility shim over :class:`~vns.runtime.run_config.RunConfig`.

    Historically this was the 63-field god-config the whole runtime read directly.
    The runtime now consumes the grouped :class:`RunConfig`; this class survives only
    as the ergonomic flat-keyword entry point (and the back-compat ``runner.options``
    view). Its job is to map flat kwargs to a ``RunConfig`` via :meth:`to_run_config`;
    :meth:`from_run_config` is the inverse. Prefer constructing a ``RunConfig`` (with
    its per-module sub-configs) in new code; reach for these flat kwargs only when a
    call site is more readable as a flat dict (e.g. dynamic per-mode flag sets).

    The flat field set is kept in lock-step with ``RunConfig`` by the round-trip
    identity test in ``tests/test_run_config.py``.
    """

    config: str | Path = "atlas_local"
    tile_zoom: int | None = None
    matcher: str = "template"
    route: str = "rectangle"
    legs: int = 5
    route_margin: float = 0.15
    duration_s: float = 45.0
    dt: float = 0.1
    record_hz: float = 1.0
    alt_ft: float = 500.0
    fov_deg: float = 60.0
    search_radius_m: float = 800.0
    max_search_radius_m: float | None = None
    min_score: float = 0.3
    # FAISS confidence gate: max L2 distance on normalised embeddings.
    # Correct matches at matched GSD sit ~0.2-0.6, so 0.25 was too strict.
    conf_threshold: float = 0.7
    no_attitude_warp: bool = True
    no_gate: bool = True
    gate_max_speed_ms: float = 80.0
    gate_min_radius_m: float = 300.0
    gate_margin: float = 1.5
    gate_conf_ratio: float = 0.95
    gate_select: str = "rank"
    tile_aligned: bool = False
    top_k: int | None = None
    # FAISS + LightGlue geometric verification / sub-tile refinement.
    lightglue_verify: bool = False
    verify_min_inliers: int = 10
    verify_min_score: float = 0.02
    verify_search_radius_m: float = 300.0
    verify_max_candidates: int = 5
    # Fine-zoom verify gate (additive, default OFF). Render verify crops from a
    # finer mosaic (supplied via the DataTest seam ``verify_mosaic``) so LightGlue
    # has enough texture to confirm/reject cross-domain candidates.
    verify_fine_zoom: bool = False
    # Resample the map crop to the camera GSD before LightGlue matching (opt-in).
    match_gsd: bool = False
    # Route low-rate fixes through SimpleFusionEstimator (predict on sim motion,
    # correct with uncertainty-gated low-rate). Default OFF -> byte-identical to the
    # raw matcher output; ON -> reported estimate is the fused state (A/B).
    use_fusion: bool = False
    fusion_gate_k: float = 3.0
    # Fix gating (F2 finding: ungated fusion accepts 34-45% false fixes on
    # unseen geography). Both default OFF -> behavior byte-identical.
    # fix_min_margin: hold a low-rate fix whose FAISS top2-top1 distance margin
    # (ambiguity) is below this threshold (margin = d[1]-d[0], bigger = more
    # confident; ~0.05 accepts the confident quartile on unseen parts).
    fix_min_margin: float | None = None
    # fix_uncertainty_m: fallback measurement uncertainty when the matcher
    # provides none -- REQUIRED for the innovation gate in
    # SimpleFusionEstimator.correct() to engage on real-data replays (its
    # sigma is otherwise None and the gate is inert).
    fix_uncertainty_m: float | None = None
    # fix_reacquire_after: break the innovation-gate deadlock -- after N
    # consecutive rejected fixes accept the next one unconditionally (F1c:
    # the gate alone drove P09 682m -> 1792m by rejecting recovery fixes).
    fix_reacquire_after: int | None = None
    # Low-rate scheduler (requires use_fusion to coast between fixes). every_n=1
    # reproduces every-frame; >1 runs the expensive relocalizer ~1/N frames and
    # coasts on dead-reckoning in between, plus start/loss/uncertainty triggers.
    low_rate_every_n: int = 1
    low_rate_uncertainty_m: float | None = None
    low_rate_run_on_loss: bool = True
    use_gpu: bool = True
    include_frames: bool = False
    include_match_debug: bool = False
    show_lightglue_window: bool = False
    lightglue_window_every_n: int = 1
    lightglue_window_wait_ms: int = 50
    frame_format: str = "JPEG"
    mosaic_cache_dir: Path = Path("data")
    route_waypoints: tuple[tuple[float, float], ...] | None = None
    route_bounds_margin_deg: float = 0.01
    route_until_complete: bool = False
    duration_margin: float = 1.3
    # --- Track-A runtime wiring (ALL default-OFF -> default run is byte-identical
    # to the frozen golden oracle; each flag gates a previously-unwired module) ---
    # M6: route per-pose frame production through MapSynthFrameSource and apply
    # opt-in sensor realism (Gaussian noise + motion blur). OFF -> frame_source is
    # NOT passed to match_frame, so the exact old camera.render path runs.
    camera_realism: bool = False
    realism_seed: int | None = 0
    gaussian_sigma: float | None = 5.0
    motion_blur: bool = True
    # M4-send: marshal each event's estimate to a MAVLink GPS_INPUT and hand it to
    # an AutopilotAdapter. The adapter is built but NEVER connect()ed here, so
    # send() is a safe no-op (returns None) until a live link is wired in phase 2.
    autopilot_inject: bool = False
    autopilot_device: str = "udp:127.0.0.1:14550"
    # M2: drive fusion.predict() in the coast branch from a real frame-to-frame
    # VisualFrameTracker measurement instead of the perfect-GT dead-reckon delta.
    # Only exercised with high_rate ON + use_fusion + low_rate_every_n>1 (the coast
    # branch only runs when the low-rate scheduler skips a frame).
    high_rate: bool = False
    high_rate_gsd_m: float | None = None
    # Which high-rate frame-to-frame backend to build when high_rate is ON:
    #   "patch"     -> DINOv3 patch-grid correlation (default, current behavior)
    #   "lightglue" -> SuperPoint+LightGlue keypoint matching (sub-pixel)
    # Default "patch" keeps the high_rate path byte-identical to the prior build.
    high_rate_backend: str = "patch"
    # For the "lightglue" backend: match frames this many apart (in-between
    # frames coast on a constant-velocity extrapolation). 1 = every pair.
    high_rate_match_interval: int = 5
    # --- DataTest real-data seam (ALL default -> synthetic path byte-identical) ---
    # When set, iter_events replays THIS trajectory (the dataset's GT track, as
    # NavigationState objects) instead of synthesizing a route, and
    # external_frame_source serves the query frames (real drone photos) for both
    # the low-rate matcher and the high-rate coast tracker. cfg_override lets the
    # runner consume a pre-built config dict (the DataTest reference-DB config)
    # instead of loading a named profile from disk. Empty/None -> unchanged.
    external_trajectory: tuple = ()
    external_frame_source: Any = None
    cfg_override: Any = None
    # Fine-zoom verify: a pre-built finer reference mosaic the verifier renders
    # from. Default None -> coarse-mosaic verify (byte-identical default path).
    verify_mosaic: Any = None

    def to_run_config(self) -> "RunConfig":
        """Group these flat options into the structured :class:`RunConfig`.

        Inverse of :meth:`RunConfig.from_options`; the round-trip is identity
        (see ``tests/test_run_config.py``).
        """
        from vns.runtime.run_config import RunConfig

        return RunConfig.from_options(self)

    @classmethod
    def from_run_config(cls, run_config: "RunConfig") -> "TestFlightOptions":
        """Flatten a grouped :class:`RunConfig` back to the flat shim.

        Inverse of :meth:`to_run_config`; lets a grouped config be rendered as the
        flat keyword view (e.g. for back-compat ``runner.options``).
        """
        return cls(**run_config.to_flat())


@dataclass(frozen=True)
class TestFlightRunResult:
    events: list[TestFlightEvent]
    metrics: dict[str, Any]
    elapsed_s: float
    config_path: str
    matcher: str

    @property
    def passed(self) -> bool:
        return self.metrics["valid_frames"] > 0

    def to_dict(self, *, include_frames: bool = False) -> dict[str, Any]:
        return {
            "config_path": self.config_path,
            "matcher": self.matcher,
            "elapsed_s": self.elapsed_s,
            "passed": self.passed,
            "metrics": self.metrics,
            "events": [
                _event_dict(event, include_frames=include_frames)
                for event in self.events
            ],
        }

    def save_json(self, path: Path | str, *, include_frames: bool = False) -> Path:
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(self.to_dict(include_frames=include_frames), indent=2) + "\n",
            encoding="utf-8",
        )
        return output_path

    def save_jsonl(self, path: Path | str, *, include_frames: bool = False) -> Path:
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as f:
            for event in self.events:
                f.write(json.dumps(_event_dict(event, include_frames=include_frames)) + "\n")
        return output_path


TestFlightOptions.__test__ = False
TestFlightRunResult.__test__ = False


class TestFlightRunner:
    """Step-by-step VBN runner that does not depend on Atlas or a GUI."""

    def __init__(self, options: "TestFlightOptions | RunConfig") -> None:
        from vns.runtime.run_config import RunConfig as _RunConfig

        # Accept either the flat public input (TestFlightOptions) or a grouped
        # RunConfig (the migration target). Normalize to a RunConfig for the class
        # body, and keep self.options as the flat view for back-compat (tests that
        # read/assign runner.options, the run_config property fallback).
        if isinstance(options, _RunConfig):
            self._run_config = options
            self.options = TestFlightOptions.from_run_config(options)
        else:
            self.options = options
            self._run_config = options.to_run_config()

        rc = self._run_config
        sim = rc.sim
        low = rc.low_rate
        if rc.datatest.cfg_override is not None:
            # DataTest path: consume a pre-built reference-DB config dict directly.
            self.config_path = "datatest"
            self.cfg = rc.datatest.cfg_override
        else:
            self.config_path = resolve_config_path(sim.config)
            self.cfg = _apply_tile_zoom_override(load_config(self.config_path), sim.tile_zoom)
        self.db = TileDatabase(self.cfg["database"]["path"])
        self.mosaic = self._load_mosaic()
        self.camera = CameraModel(
            fov_deg=sim.fov_deg,
            output_size=224,
            apply_attitude_warp=not sim.no_attitude_warp,
        )
        self.sim_options = SimulationOptions(
            use_jsbsim=False,
            dt=sim.dt,
            record_hz=sim.record_hz,
            duration_s=sim.duration_s,
            alt_ft=sim.alt_ft,
            duration_margin=sim.duration_margin,
        )
        # DataTest replays an external GT trajectory, so the synthetic route
        # bundle is unused there (skip building it).
        self.sim_bundle = (
            None if rc.datatest.external_trajectory else self._build_simulation_bundle()
        )
        self.matcher_bundle = build_matcher_bundle(
            self.cfg,
            self.mosaic,
            self.db,
            MatcherFactoryOptions(
                template=low.matcher == "template",
                patch=low.matcher == "patch",
                lightglue=low.matcher == "lightglue",
                search_radius_m=low.search_radius_m,
                min_score=low.min_score,
                region_tag=str(self.cfg.get("area_of_interest", {}).get("name", "default")),
                zoom_tag=int(self.cfg["tiles"]["zoom"]),
                use_gpu=sim.use_gpu,
                lightglue_verify=low.lightglue_verify,
                verify_min_inliers=low.verify_min_inliers,
                verify_min_score=low.verify_min_score,
                verify_search_radius_m=low.verify_search_radius_m,
                verify_max_candidates=low.verify_max_candidates,
                verify_fov_deg=sim.fov_deg,
                verify_fine_zoom=low.verify_fine_zoom,
                match_gsd=low.match_gsd,
            ),
            verify_mosaic=rc.datatest.verify_mosaic,
        )
        self.gate = self._build_gate()
        # --- Track-A wiring: build the (default-OFF) collaborators. None of these
        # change the default path; they are only consulted when their flag is ON. ---
        self.frame_source = self._build_frame_source()  # M6 (passed only when camera_realism)
        self.autopilot = self._build_autopilot()        # M4-send (built, never connected)
        self.high_rate = self._build_high_rate()        # M2 (None unless high_rate ON)
        # M2: the most recent frame rendered for a high-rate coast pose. Stays None
        # when high_rate is OFF (coast renders nothing) so coast camera_frame_b64
        # remains None on the golden-identity path.
        self._last_coast_frame: Any = None
        # Task 3c: the NavigationPipeline that owns the fusion state machine, built
        # in iter_events only when fusion is active (None on the default path).
        self._pipeline: Any = None

    @property
    def run_config(self) -> "RunConfig":
        """Grouped view of the options. Returns the cached config built in
        ``__init__``; falls back to deriving from ``self.options`` for tests that
        construct a runner via ``object.__new__`` and assign ``.options`` directly."""
        cached = getattr(self, "_run_config", None)
        if cached is not None:
            return cached
        return self.options.to_run_config()

    def _build_frame_source(self) -> Any:
        """M6: a MapSynthFrameSource over the SAME mosaic+camera. With realism OFF
        its synthesis is None, so get_frame() is byte-identical to camera.render();
        the runtime still passes frame_source=None in that case for full identity."""
        from vns.simulation.frame_source import MapSynthFrameSource

        synthesis = None
        if self.run_config.high_rate.camera_realism:
            synthesis = self._build_synthesis_factory()
        return MapSynthFrameSource(self.mosaic, self.camera, synthesis=synthesis)

    def _build_synthesis_factory(self) -> Any:
        """Return a per-pose synthesis factory (velocity-aware motion blur) built
        from the camera_realism options. ``MapSynthFrameSource`` calls it as
        ``pose -> CameraSynthesis`` so blur tracks each pose's instantaneous
        velocity; Gaussian noise is decorrelated by the shared seed."""
        from vns.simulation.camera_synthesis import make_synthesis_for_state

        opts = self.options
        gsd_m = float(opts.high_rate_gsd_m) if opts.high_rate_gsd_m else float(self.mosaic.gsd_m)
        dt = float(opts.dt) if opts.motion_blur else None

        def factory(pose: Any) -> Any:
            return make_synthesis_for_state(
                pose,
                gsd_m=gsd_m,
                dt=dt,
                gaussian_sigma=opts.gaussian_sigma,
                motion_blur=opts.motion_blur,
                seed=opts.realism_seed,
            )

        return factory

    def _high_rate_gsd_m(self) -> float:
        if self.run_config.high_rate.high_rate_gsd_m:
            return float(self.run_config.high_rate.high_rate_gsd_m)
        fs = self.run_config.datatest.external_frame_source
        paths = getattr(fs, "paths", None)
        if paths:
            try:
                from PIL import Image

                with Image.open(paths[0]) as img:
                    width_px = max(1, int(img.size[0]))
                alt_m = float(self.run_config.sim.alt_ft) * 0.3048
                if self.run_config.datatest.external_trajectory:
                    alt_m = float(getattr(self.run_config.datatest.external_trajectory[0], "alt_m", alt_m))
                return 2.0 * alt_m * math.tan(math.radians(float(self.run_config.sim.fov_deg)) / 2.0) / width_px
            except Exception as exc:  # pragma: no cover - fallback is intentionally conservative.
                logger.warning("Could not derive high-rate GSD from external frame: %s", exc)
        return float(self.mosaic.gsd_m)

    def _build_autopilot(self) -> Any:
        """M4-send: build (but do NOT connect) the AutopilotAdapter. send() while
        disconnected is a safe no-op, so a per-frame inject hook is cheap even with
        no live link. Only built when autopilot_inject is ON."""
        if not self.run_config.atlas.autopilot_inject:
            return None
        from vns.communication.autopilot_adapter import AutopilotAdapter, ConnectionConfig

        return AutopilotAdapter(
            ConnectionConfig(device=self.run_config.atlas.autopilot_device, raise_if_disconnected=False)
        )

    def _build_high_rate(self) -> Any:
        """M2: build the frame-to-frame high-rate tracker. Two backends:

        * ``"patch"`` (default) -> :class:`VisualFrameTracker` (DINOv3 patch-grid
          correlation). Reuses an existing bundle patch extractor when present
          (patch/faiss modes); otherwise the tracker's lazy default backbone.
        * ``"lightglue"`` -> :class:`LightGlueFrameTracker` (SuperPoint+LightGlue
          keypoint matching, sub-pixel). Reuses the bundle's already-loaded
          SuperPoint/LightGlue models when a LightGlue matcher is present;
          otherwise builds them lazily on first use.

        Only built when high_rate is ON; default backend keeps prior behavior."""
        if not self.run_config.high_rate.high_rate:
            return None
        gsd_m = self._high_rate_gsd_m()

        if self.run_config.high_rate.high_rate_backend == "lightglue":
            return self._build_high_rate_lightglue(gsd_m)
        return self._build_high_rate_patch(gsd_m)

    def _build_high_rate_lightglue(self, gsd_m: float) -> Any:
        """Build the LightGlue frame-to-frame tracker, reusing the bundle's
        SuperPoint/LightGlue models when an already-loaded matcher is present."""
        from vns.localization.high_rate.lightglue_frame_tracker import LightGlueFrameTracker

        matcher = getattr(self.matcher_bundle, "lightglue_matcher", None)
        superpoint = getattr(matcher, "superpoint", None)
        lightglue = getattr(matcher, "lightglue", None)
        return LightGlueFrameTracker(
            match_interval=int(self.run_config.high_rate.high_rate_match_interval),
            gsd_m=gsd_m,
            superpoint=superpoint,
            lightglue=lightglue,
            device="cuda" if self.run_config.sim.use_gpu else "cpu",
        )

    def _build_high_rate_patch(self, gsd_m: float) -> Any:
        from vns.localization.high_rate.visual_frame_tracker import (
            _DEFAULT_EXTRACTOR,
            VisualFrameTracker,
        )

        def _as_patch_extractor(cand: Any) -> Any:
            # high_rate needs patch TOKENS (.extract_patches). The dinov3_vlad
            # low-rate path's bundle extractor is a DINOv3VladExtractor (global
            # VLAD descriptor, no extract_patches) that wraps a real patch
            # extractor on .patch_extractor — unwrap to that (and reuse its
            # already-loaded model).
            if cand is None:
                return None
            if hasattr(cand, "extract_patches"):
                return cand
            inner = getattr(cand, "patch_extractor", None)
            if inner is not None and hasattr(inner, "extract_patches"):
                return inner
            return None

        extractor = (
            _as_patch_extractor(self.matcher_bundle.patch_extractor)
            or _as_patch_extractor(self.matcher_bundle.extractor)
            or _DEFAULT_EXTRACTOR
        )
        return VisualFrameTracker(extractor, gsd_m=gsd_m)

    def iter_events(self) -> Iterable[TestFlightEvent]:
        """Yield one runtime event per simulated camera frame."""
        if self.run_config.datatest.external_trajectory:
            # DataTest: replay the dataset's GT track (NavigationState list).
            trajectory = list(self.run_config.datatest.external_trajectory)
            ms_lat = trajectory[0].lat if trajectory else 0.0
            ms_lon = trajectory[0].lon if trajectory else 0.0
            fs = self.run_config.datatest.external_frame_source
            if fs is not None and hasattr(fs, "reset"):
                fs.reset()  # cursor-based real-frame source -> start at frame 0
        else:
            trajectory = self.sim_bundle.runner.run_route(
                self.sim_bundle.waypoints,
                max_duration_s=self.sim_bundle.duration_s,
                record_every_n=self.sim_bundle.record_every_n,
            )
            ms_lat = self.sim_bundle.waypoints[0][0]
            ms_lon = self.sim_bundle.waypoints[0][1]
        match_state = FrameMatchState(
            last_good_lat=ms_lat,
            last_good_lon=ms_lon,
            last_good_t_sec=trajectory[0].t_sec if trajectory else 0.0,
        )
        frame_options = FrameMatchOptions(
            fov_deg=self.run_config.sim.fov_deg,
            search_radius_m=self.run_config.low_rate.search_radius_m,
            max_search_radius_m=self.run_config.low_rate.max_search_radius_m,
            max_speed_ms=80.0,
            tile_aligned=self.run_config.sim.tile_aligned,
            show_lightglue_viz=self.run_config.atlas.show_lightglue_window,
            show_lightglue_viz_every_n=self.run_config.atlas.lightglue_window_every_n,
            show_lightglue_viz_wait_ms=self.run_config.atlas.lightglue_window_wait_ms,
            top_k=self._top_k(),
        )

        fusion = self._make_fusion(trajectory[0]) if (self.run_config.fusion.use_fusion and trajectory) else None
        # Task 3c: when fusion is active, route the predict/correct bookkeeping
        # through the NavigationPipeline composition root. The runtime still drives
        # the absolute fix via the procedural match_frame (so it can build the Atlas
        # debug payload the LowRateRelocalizerProtocol does not carry) and hands the
        # pre-computed measurements to pipeline.step_with_measurements. The
        # fusion-OFF default path never builds a pipeline, so it stays byte-identical
        # to the frozen golden oracle.
        # Scheduler needs fusion to coast between fixes; without it, run every frame.
        # The pipeline owns the scheduler instance (composition root); iter_events
        # reads it back so the schedule decision flows through the same object.
        scheduler = (
            self._make_scheduler()
            if (fusion is not None and self.run_config.scheduler.low_rate_every_n > 1)
            else None
        )
        self._pipeline = (
            self._make_pipeline(fusion, scheduler) if fusion is not None else None
        )
        if self._pipeline is not None:
            scheduler = self._pipeline.scheduler if scheduler is not None else None
        # M2: seed the high-rate tracker once fusion exists. See
        # _dead_reckon_high_rate for why the tracker is driven with the NEGATED
        # heading (CameraModel.render rotates the crop by -heading, so the
        # image->NED rotation must undo it with -heading).
        if self.high_rate is not None and fusion is not None:
            self.high_rate.reset(replace(fusion.state, heading_deg=self._tracker_heading(fusion.state.heading_deg)))
        last_status: str | None = None

        for i, state in enumerate(trajectory):
            prev = trajectory[i - 1] if i > 0 else None
            run_low_rate, reason = True, "every_frame"
            if scheduler is not None:
                run_low_rate, reason = scheduler.should_run(i, state.t_sec, fusion.state, last_status)

            if run_low_rate:
                output = match_frame(
                    state=state,
                    frame_index=i,
                    previous_state=prev,
                    camera=self.camera,
                    mosaic=self.mosaic,
                    matchers=self.matcher_bundle,
                    gate=self.gate,
                    options=frame_options,
                    match_state=match_state,
                    # M6: route frame production through the realism source ONLY when
                    # camera_realism is ON. OFF -> None -> the frozen camera.render path.
                    # DataTest: external_frame_source (real photos) takes precedence.
                    frame_source=self._active_frame_source(),
                )
                event = self._event_from_output(
                    output, state=state, frame_index=i, total_frames=len(trajectory)
                )
                if fusion is not None:
                    event = self._apply_fusion(fusion, event, state, prev)
                if scheduler is not None:
                    event = replace(event, schedule_reason=reason)
                    scheduler.mark_ran(i, state.t_sec)
            else:
                # Skip the expensive matcher; coast on dead-reckoning.
                self._dead_reckon(fusion, state, prev)
                event = self._coast_event(fusion, state, i, len(trajectory), reason)

            last_status = event.status
            # M4-send: marshal the reported estimate to a GPS_INPUT and hand it to
            # the adapter. Disconnected -> safe no-op (returns None). Gated on flag.
            if self.autopilot is not None:
                self._inject_autopilot(event, fusion)
            yield event

    def _inject_autopilot(self, event: TestFlightEvent, fusion: Any) -> None:
        """M4-send: build a gps_injection AutopilotCommand from this event's estimate
        and send it. The adapter is never connect()ed here, so send() is a no-op that
        returns None (sent_count stays 0). Frames with no estimate are skipped."""
        if event.estimated_position is None:
            return
        from vns.communication.messages import AutopilotCommand, LocalizerEstimate

        estimate = LocalizerEstimate(
            t_sec=float(event.t_sec),
            lat=float(event.estimated_position.lat),
            lon=float(event.estimated_position.lon),
            error_m=event.error_m,
            confidence=event.uncertainty_m,
            status=event.status,
        )
        command = AutopilotCommand.gps_injection(estimate)
        self.autopilot.send(command, fused_state=fusion.state if fusion is not None else None)

    def _dead_reckon(self, fusion: Any, state: Any, prev_state: Any) -> None:
        """High-rate predict between low-rate fixes (applies the measurement).

        Thin wrapper kept for any direct caller: produce this frame's predict
        measurement and apply it via the pipeline (so fusion bookkeeping always
        flows through the composition root); fall back to a direct fusion.predict
        when no pipeline is present.
        """
        measurement = self._high_rate_measurement(fusion, state, prev_state)
        if measurement is None:
            return
        pipeline = getattr(self, "_pipeline", None)
        if pipeline is not None:
            pipeline.step_with_measurements(
                timestamp_s=float(state.t_sec), high_rate=measurement, ran_low_rate=False
            )
        elif fusion is not None:
            fusion.predict(measurement)

    def _high_rate_measurement(
        self, fusion: Any, state: Any, prev_state: Any
    ) -> Any:
        """Produce this frame's high-rate predict measurement WITHOUT applying it.

        Default (high_rate OFF): a perfect dead-reckon from the true GT positions
        (None on the very first frame, which has no previous pose).
        M2 (high_rate ON): render this pose's frame (the coast branch renders
        nothing otherwise) and return the frame-to-frame VisualFrameTracker
        measurement instead of the GT delta. The fusion.predict is applied by the
        caller via the pipeline.
        """
        if self.high_rate is not None:
            return self._high_rate_measurement_tracked(fusion, state)
        if prev_state is None:
            return None
        from vns.core.geo import EARTH_RADIUS_M
        from vns.localization.fusion.measurements import HighRateMeasurement

        dlat = math.radians(float(state.lat) - float(prev_state.lat))
        dlon = math.radians(float(state.lon) - float(prev_state.lon))
        return HighRateMeasurement(
            timestamp_s=float(state.t_sec),
            delta_north_m=dlat * EARTH_RADIUS_M,
            delta_east_m=dlon * EARTH_RADIUS_M * math.cos(math.radians(float(state.lat))),
            confidence=1.0,
            status="accepted",
        )

    def _high_rate_measurement_tracked(self, fusion: Any, state: Any) -> Any:
        """M2: render the frame for this pose (reusing the M6 source / camera) and
        return the VisualFrameTracker's frame-to-frame measurement (not applied here).

        The tracker advances its own frame history on every call, so the first
        coast frame after a fix returns 'initializing' (a held predict) and
        subsequent frames return a real relative-motion measurement."""
        frame = self._render_for_pose(state)
        # M2: stash the rendered coast frame so _coast_event can surface it on the
        # Atlas camera panel (which would otherwise go blank while high_rate coasts).
        self._last_coast_frame = frame
        # CameraModel.render rotates the north-up mosaic crop by -heading, so a
        # world (N/E) displacement appears in the rendered frame rotated by
        # -heading. The tracker's image->NED rotation must therefore UNDO it with
        # -heading. Passing the compass heading double-rotates (east read as west);
        # passing 0 leaves the -heading render rotation uncorrected (east read as
        # south). -heading reduces to identity for a due-north leg. Verified on
        # sweep-1 (error stays bounded instead of diverging 4m -> 300m+).
        prior = (
            replace(fusion.state, heading_deg=self._tracker_heading(fusion.state.heading_deg))
            if fusion is not None
            else None
        )
        return self.high_rate.update(frame, timestamp_s=float(state.t_sec), prior_state=prior)

    @staticmethod
    def _tracker_heading(heading_deg: float | None) -> float:
        """Heading to feed the high-rate tracker so its image->NED rotation undoes
        CameraModel.render's -heading crop rotation. Frames are the north-up world
        rotated by -heading, so the tracker must rotate displacements by -heading
        (reduces to 0 for a due-north leg). ``None`` -> 0 (identity)."""
        return -float(heading_deg) if heading_deg is not None else 0.0

    def _active_frame_source(self) -> Any:
        """Frame source for the low-rate match_frame call: the DataTest real-frame
        source when set, else the M6 realism source only when camera_realism is ON
        (else None -> the frozen camera.render path, byte-identical to the golden)."""
        if self.run_config.datatest.external_frame_source is not None:
            return self.run_config.datatest.external_frame_source
        return self.frame_source if self.run_config.high_rate.camera_realism else None

    @staticmethod
    def _fix_margin(event: TestFlightEvent) -> float | None:
        """FAISS retrieval ambiguity of a low-rate fix: distance gap between the
        top-2 candidates (d[1]-d[0], distances ascending = lower is better).
        ``None`` when fewer than 2 candidates carry distances (then the margin
        gate cannot judge and stays out of the way)."""
        cands = event.candidates or []
        dists = []
        for c in cands[:2]:
            d = c.get("distance") if isinstance(c, dict) else getattr(c, "distance", None)
            if d is None:
                return None
            dists.append(float(d))
        if len(dists) < 2:
            return None
        return dists[1] - dists[0]

    @staticmethod
    def _as_nav_state(state: Any) -> Any:
        from vns.communication.messages import NavigationState

        return state if isinstance(state, NavigationState) else NavigationState.from_sim_state(state)

    def _render_for_pose(self, state: Any) -> Any:
        """Render one frame for a pose, via the M6 frame source when realism is ON
        (so coast frames get the same realism as low-rate frames) or the plain
        camera render otherwise."""
        if self.run_config.datatest.external_frame_source is not None:
            # DataTest: serve the real captured frame for this coast pose.
            return self.run_config.datatest.external_frame_source.get_frame(self._as_nav_state(state))
        if self.run_config.high_rate.camera_realism and self.frame_source is not None:
            from vns.communication.messages import NavigationState

            return self.frame_source.get_frame(NavigationState.from_sim_state(state))
        return self.camera.render(
            self.mosaic,
            state.lat,
            state.lon,
            state.alt_m,
            state.heading_deg,
            state.pitch_deg,
            state.roll_deg,
        )

    def _make_scheduler(self) -> Any:
        from vns.localization.scheduler import LowRateScheduleOptions, LowRateScheduler

        return LowRateScheduler(
            LowRateScheduleOptions(
                every_n_frames=self.run_config.scheduler.low_rate_every_n,
                uncertainty_trigger_m=self.run_config.scheduler.low_rate_uncertainty_m,
                run_on_loss=self.run_config.scheduler.low_rate_run_on_loss,
                run_at_start=True,
            )
        )

    def _coast_event(
        self, fusion: Any, state: Any, frame_index: int, total_frames: int, reason: str
    ) -> TestFlightEvent:
        """Synthesize the one event for a frame where the expensive relocalizer was
        SKIPPED — the fused state coasts on dead-reckoning."""
        from vns.core.geo import haversine_m

        # M2: when high_rate is ON, the coast branch renders a frame for the
        # VisualFrameTracker. Surface it on the camera panel so it does not go
        # blank while coasting. When high_rate is OFF nothing was rendered
        # (_last_coast_frame stays None) -> camera_frame_b64 stays None (golden).
        frame_b64 = None
        frame_format = None
        if self.run_config.atlas.include_frames and self._last_coast_frame is not None:
            frame_format = self.run_config.atlas.frame_format
            frame_b64 = encode_frame_b64(self._last_coast_frame, image_format=frame_format)
        # Consume the stash so a stale coast frame can never leak forward.
        self._last_coast_frame = None

        fused = fusion.state
        est = None
        err = None
        est_footprint = None
        if fused.has_position:
            est = PositionEstimate(lat=float(fused.lat), lon=float(fused.lon))
            err = haversine_m(float(state.lat), float(state.lon), float(fused.lat), float(fused.lon))
            est_footprint = camera_footprint_polygon(
                lat=float(fused.lat),
                lon=float(fused.lon),
                alt_m=float(state.alt_m),
                fov_deg=self.run_config.sim.fov_deg,
                heading_deg=float(state.heading_deg),
            )
        return TestFlightEvent(
            frame_index=frame_index,
            total_frames=total_frames,
            t_sec=float(state.t_sec),
            matcher=self.matcher_bundle.mode,
            status="coast_predicted",
            true_position=PositionEstimate(
                lat=float(state.lat),
                lon=float(state.lon),
                alt_m=float(state.alt_m),
                heading_deg=float(state.heading_deg),
            ),
            estimated_position=est,
            footprint=camera_footprint_polygon(
                lat=float(state.lat),
                lon=float(state.lon),
                alt_m=float(state.alt_m),
                fov_deg=self.run_config.sim.fov_deg,
                heading_deg=float(state.heading_deg),
            ),
            estimated_footprint=est_footprint,
            error_m=err,
            candidates=[],
            camera_frame_b64=frame_b64,
            camera_frame_format=frame_format,
            zoom=int(self.mosaic.zoom) if getattr(self.mosaic, "zoom", None) is not None else None,
            uncertainty_m=fused.uncertainty_m,
            low_rate_ran=False,
            schedule_reason=reason,
        )

    def _make_pipeline(self, fusion: Any, scheduler: Any = None) -> Any:
        """Build the NavigationPipeline that owns the fusion state machine.

        Driven via ``step_with_measurements`` (the runtime computes the
        measurements itself so it can also produce the Atlas debug payload), so the
        high-rate/low-rate modules are NOT injected here — the pipeline only needs
        the fusion estimator, the innovation-gate strictness, and (when coasting)
        the low-rate scheduler instance, which it then owns as the composition root."""
        from vns.pipeline.navigation_pipeline import NavigationPipeline

        return NavigationPipeline(
            fusion=fusion,
            scheduler=scheduler,
            gate_k=self.run_config.fusion.fusion_gate_k,
        )

    def _make_fusion(self, first_state: Any) -> Any:
        """Seed one SimpleFusionEstimator from the first true state (sim convenience)."""
        from vns.localization.fusion.measurements import FusedNavigationState
        from vns.localization.fusion.simple_fusion import SimpleFusionEstimator

        return SimpleFusionEstimator(
            reacquire_after=self.run_config.fusion.fix_reacquire_after,
            initial_state=FusedNavigationState(
                timestamp_s=float(first_state.t_sec),
                lat=float(first_state.lat),
                lon=float(first_state.lon),
                alt_m=float(first_state.alt_m),
                heading_deg=float(first_state.heading_deg),
                status="seeded",
                source="seed",
            )
        )

    def _apply_fusion(
        self, fusion: Any, event: TestFlightEvent, state: Any, prev_state: Any
    ) -> TestFlightEvent:
        """Fuse the raw frame fix into the running state and override the reported
        estimate (lat/lon/error/uncertainty/status). Candidates, footprint and
        matcher_debug stay RAW so Atlas overlays are unchanged."""
        from dataclasses import replace as _replace

        from vns.core.geo import haversine_m
        from vns.localization.fusion.measurements import (
            AbsolutePositionCandidate,
            LowRateMeasurement,
        )

        # High-rate predict measurement for this frame (same side effects as the
        # coast path: renders + advances the tracker when high_rate is ON). Read
        # the pre-predict fusion state inside the producer.
        high_rate_meas = self._high_rate_measurement(fusion, state, prev_state)

        # Low-rate: the verified fix (accepted) or a held measurement.
        margin = self._fix_margin(event)
        if (
            event.estimated_position is not None
            and self.run_config.fusion.fix_min_margin is not None
            and margin is not None
            and margin < self.run_config.fusion.fix_min_margin
        ):
            # Margin gate: the top-2 retrieval candidates are too close -- an
            # ambiguous fix is worse than coasting (F2: 34-45% false-locks).
            low_rate = LowRateMeasurement(
                timestamp_s=float(state.t_sec), status="held_low_margin"
            )
        elif event.estimated_position is not None:
            uncertainty = (
                event.uncertainty_m
                if event.uncertainty_m
                else self.run_config.fusion.fix_uncertainty_m
            )
            candidate = AbsolutePositionCandidate(
                lat=float(event.estimated_position.lat),
                lon=float(event.estimated_position.lon),
                uncertainty_m=uncertainty,
                confidence=1.0,
            )
            low_rate = LowRateMeasurement(
                timestamp_s=float(state.t_sec),
                candidates=(candidate,),
                uncertainty_m=uncertainty,
                status="accepted",
            )
        else:
            low_rate = LowRateMeasurement(
                timestamp_s=float(state.t_sec), status=event.status or "held"
            )
        # Route predict + correct through the NavigationPipeline composition root
        # (which owns gate_k). Falls back to direct fusion calls if no pipeline was
        # built (defensive; iter_events always builds one when fusion is active).
        pipeline = getattr(self, "_pipeline", None)
        if pipeline is not None:
            pipeline.step_with_measurements(
                timestamp_s=float(state.t_sec),
                high_rate=high_rate_meas,
                low_rate=low_rate,
                ran_low_rate=True,
            )
        else:
            if high_rate_meas is not None:
                fusion.predict(high_rate_meas)
            fusion.correct(low_rate, gate_k=self.run_config.fusion.fusion_gate_k)

        fused = fusion.state
        if not fused.has_position:
            return event
        error_m = haversine_m(
            float(event.true_position.lat), float(event.true_position.lon), fused.lat, fused.lon
        )
        return _replace(
            event,
            estimated_position=PositionEstimate(lat=float(fused.lat), lon=float(fused.lon)),
            error_m=error_m,
            uncertainty_m=fused.uncertainty_m,
            status=fused.status,
        )

    def run(self) -> TestFlightRunResult:
        started = time.perf_counter()
        events = list(self.iter_events())
        elapsed_s = time.perf_counter() - started
        errors = [event.error_m for event in events if event.error_m is not None]
        skipped = sum(1 for event in events if event.status.startswith("skipped"))
        held = sum(1 for event in events if event.estimated_position is None and not event.status.startswith("skipped"))
        summary = summarize_errors(
            errors,
            total_frames=len(events),
            skipped_frames=skipped,
            held_frames=held,
            elapsed_s=elapsed_s,
        )
        return TestFlightRunResult(
            events=events,
            metrics=_summary_dict(summary),
            elapsed_s=elapsed_s,
            config_path=str(self.config_path),
            matcher=self.matcher_bundle.mode,
        )

    def _load_mosaic(self) -> TileMosaic:
        aoi = self.cfg["area_of_interest"]
        zoom = int(self.cfg["tiles"]["zoom"])
        bounds = self._mosaic_bounds()
        region_tag = str(aoi.get("name", "runtime"))
        bounds_tag = _bounds_tag(bounds)
        cache_path = self.run_config.sim.mosaic_cache_dir / f"runtime_mosaic_{region_tag}_z{zoom}_{bounds_tag}.npy"

        if cache_path.exists():
            data = np.load(str(cache_path), allow_pickle=True).item()
            return TileMosaic(
                data["image"],
                zoom,
                data["tx_min"],
                data["ty_min"],
                data["gsd_m"],
            )

        mosaic = TileMosaic.build(self.db, zoom=zoom, bounds=bounds)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(
            str(cache_path),
            {
                "image": mosaic.image,
                "tx_min": mosaic.tx_min,
                "ty_min": mosaic.ty_min,
                "gsd_m": mosaic.gsd_m,
            },
        )
        return mosaic

    def _build_simulation_bundle(self) -> SimulationBundle:
        if self.run_config.sim.route_waypoints is None:
            if self.run_config.sim.route_until_complete:
                waypoints = build_waypoints(
                    self.cfg["area_of_interest"],
                    RouteOptions(
                        route=self.run_config.sim.route,
                        legs=self.run_config.sim.legs,
                        margin=self.run_config.sim.route_margin,
                    ),
                )
                route_len = route_length_m(waypoints)
                runner = build_runner(self.sim_options)
                record_every_n = max(1, int(1.0 / (self.sim_options.dt * self.sim_options.record_hz)))
                return SimulationBundle(
                    waypoints=waypoints,
                    runner=runner,
                    record_every_n=record_every_n,
                    duration_s=self._route_duration_s(route_len),
                    route_length_m=route_len,
                )
            return build_simulation_bundle(
                self.cfg["area_of_interest"],
                RouteOptions(
                    route=self.run_config.sim.route,
                    legs=self.run_config.sim.legs,
                    margin=self.run_config.sim.route_margin,
                ),
                self.sim_options,
            )

        waypoints = list(self.run_config.sim.route_waypoints)
        if len(waypoints) < 2:
            raise ValueError("route_waypoints must contain at least two points")

        runner = build_runner(self.sim_options)
        record_every_n = max(1, int(1.0 / (self.sim_options.dt * self.sim_options.record_hz)))
        return SimulationBundle(
            waypoints=waypoints,
            runner=runner,
            record_every_n=record_every_n,
            duration_s=self._route_duration_s(route_length_m(waypoints)),
            route_length_m=route_length_m(waypoints),
        )

    def _route_duration_s(self, route_len_m: float) -> float:
        if not self.run_config.sim.route_until_complete:
            return self.sim_options.duration_s
        route_time_s = route_len_m / self.sim_options.cruise_ms * self.run_config.sim.duration_margin
        return max(1.0, route_time_s + 5.0)

    def _top_k(self) -> int:
        if self.run_config.low_rate.top_k is not None:
            return max(1, int(self.run_config.low_rate.top_k))
        return max(1, int(self.cfg.get("matching", {}).get("top_k", 5)))

    def _mosaic_bounds(self) -> tuple[float, float, float, float]:
        if self.run_config.sim.route_waypoints:
            lats = [point[0] for point in self.run_config.sim.route_waypoints]
            lons = [point[1] for point in self.run_config.sim.route_waypoints]
            margin = self.run_config.sim.route_bounds_margin_deg
            return (
                min(lats) - margin,
                max(lats) + margin,
                min(lons) - margin,
                max(lons) + margin,
            )

        aoi = self.cfg["area_of_interest"]
        return (aoi["lat_min"], aoi["lat_max"], aoi["lon_min"], aoi["lon_max"])

    def _build_gate(self) -> Any | None:
        if self.run_config.fusion.no_gate or self.matcher_bundle.mode in {"template", "lightglue"}:
            return None

        from vns.matching.spatial_gate import SpatialGate

        gate = SpatialGate(
            max_speed_ms=self.run_config.fusion.gate_max_speed_ms,
            margin=self.run_config.fusion.gate_margin,
            min_gate_radius_m=self.run_config.fusion.gate_min_radius_m,
            conf_threshold=self.run_config.low_rate.conf_threshold,
            conf_ratio=self.run_config.fusion.gate_conf_ratio,
            select=self.run_config.fusion.gate_select,
        )
        if self.run_config.datatest.external_trajectory:
            first = self.run_config.datatest.external_trajectory[0]
            gate.init(float(first.lat), float(first.lon), t_sec=float(getattr(first, "t_sec", 0.0)))
        else:
            gate.init(self.sim_bundle.waypoints[0][0], self.sim_bundle.waypoints[0][1], t_sec=0.0)
        return gate

    def _event_from_output(
        self,
        output: FrameMatchOutput,
        *,
        state: Any,
        frame_index: int,
        total_frames: int,
    ) -> TestFlightEvent:
        candidates = [RuntimeCandidate.from_match(match) for match in output.matches]
        estimated = None
        estimated_footprint = None
        if output.best is not None:
            estimated = PositionEstimate(
                lat=float(output.best["lat_center"]),
                lon=float(output.best["lon_center"]),
            )
            estimated_footprint = camera_footprint_polygon(
                lat=float(output.best["lat_center"]),
                lon=float(output.best["lon_center"]),
                alt_m=float(state.alt_m),
                fov_deg=self.run_config.sim.fov_deg,
                heading_deg=float(state.heading_deg),
            )
        frame_b64 = None
        frame_format = None
        if self.run_config.atlas.include_frames and output.frame is not None:
            frame_format = self.run_config.atlas.frame_format
            frame_b64 = encode_frame_b64(output.frame, image_format=frame_format)

        matcher_debug = None
        if self.run_config.atlas.include_match_debug:
            match = output.best or (output.matches[0] if output.matches else None)
            matcher_debug = _matcher_debug(match)
            if matcher_debug is None and output.debug is not None:
                matcher_debug = _matcher_debug_from_output(output.debug)
            # Surface the verifier's per-candidate accept/reject table whether the
            # frame was accepted (winner debug above) or held (no winner), so the
            # GUI can render the LightGlue accept-vs-reject comparison.
            if output.debug is not None and output.debug.get("type") == "faiss_verify":
                if matcher_debug is None:
                    matcher_debug = {"type": "faiss_verify"}
                matcher_debug["verify"] = output.debug.get("verification") or {}
            if matcher_debug is not None and match is not None:
                crop_b64 = _mosaic_crop_b64(
                    self.mosaic.image,
                    match.get("mosaic_crop_origin"),
                    match.get("mosaic_crop_size"),
                    image_format=self.run_config.atlas.frame_format,
                )
                if crop_b64 is not None:
                    matcher_debug["mosaic_crop_b64"] = crop_b64
                    matcher_debug["mosaic_crop_format"] = self.run_config.atlas.frame_format
                crop_bounds = _mosaic_crop_bounds(
                    self.mosaic,
                    match.get("mosaic_crop_origin"),
                    match.get("mosaic_crop_size"),
                )
                if crop_bounds is not None:
                    matcher_debug["mosaic_crop_bounds"] = crop_bounds
                match_viz_b64 = _lightglue_match_viz_b64(
                    output.frame,
                    self.mosaic.image,
                    match,
                    image_format=self.run_config.atlas.frame_format,
                )
                if match_viz_b64 is not None:
                    matcher_debug["match_viz_b64"] = match_viz_b64
                    matcher_debug["match_viz_format"] = self.run_config.atlas.frame_format
            if matcher_debug is not None and "mosaic_crop_bounds" not in matcher_debug:
                search_bounds = _search_area_bounds(matcher_debug)
                if search_bounds is not None:
                    matcher_debug["mosaic_crop_bounds"] = search_bounds

        return TestFlightEvent(
            frame_index=frame_index,
            total_frames=total_frames,
            t_sec=float(state.t_sec),
            matcher=self.matcher_bundle.mode,
            status=output.status,
            true_position=PositionEstimate(
                lat=float(state.lat),
                lon=float(state.lon),
                alt_m=float(state.alt_m),
                heading_deg=float(state.heading_deg),
            ),
            estimated_position=estimated,
            footprint=camera_footprint_polygon(
                lat=float(state.lat),
                lon=float(state.lon),
                alt_m=float(state.alt_m),
                fov_deg=self.run_config.sim.fov_deg,
                heading_deg=float(state.heading_deg),
            ),
            estimated_footprint=estimated_footprint,
            error_m=output.error_m,
            gate_radius_m=output.gate_radius_m,
            candidates=candidates,
            camera_frame_b64=frame_b64,
            camera_frame_format=frame_format,
            matcher_debug=matcher_debug,
            zoom=int(self.mosaic.zoom) if getattr(self.mosaic, "zoom", None) is not None else None,
            uncertainty_m=(output.best.get("uncertainty_m") if isinstance(output.best, dict) else None),
        )


def _summary_dict(summary: Any) -> dict[str, Any]:
    def finite(value: float | None) -> float | None:
        if value is None or not np.isfinite(value):
            return None
        return float(value)

    return {
        "total_frames": summary.total_frames,
        "valid_frames": summary.valid_frames,
        "skipped_frames": summary.skipped_frames,
        "held_frames": summary.held_frames,
        "mean_error_m": finite(summary.mean_error_m),
        "cep50_m": finite(summary.cep50_m),
        "cep90_m": finite(summary.cep90_m),
        "cep95_m": finite(summary.cep95_m),
        "max_error_m": finite(summary.max_error_m),
        "under_100m_pct": summary.under_100m_pct,
        "under_300m_pct": summary.under_300m_pct,
        "fps": finite(summary.fps),
    }


def _apply_tile_zoom_override(cfg: dict[str, Any], tile_zoom: int | None) -> dict[str, Any]:
    if tile_zoom is None:
        return cfg

    zoom = int(tile_zoom)
    updated = copy.deepcopy(cfg)
    updated.setdefault("tiles", {})["zoom"] = zoom

    matching = updated.setdefault("matching", {})

    # Prefer the config's own (region-specific) index when the selected zoom
    # matches the config's zoom. Otherwise selecting e.g. z15 for a z14 region
    # would silently load the cross-region global data/faiss_z{zoom}.index and
    # match in the wrong place (e.g. Cappadocia instead of Eskişehir).
    config_zoom = int(cfg.get("tiles", {}).get("zoom", -1))
    cfg_index = cfg.get("matching", {}).get("index_path")
    cfg_meta = cfg.get("matching", {}).get("metadata_path")
    if (zoom == config_zoom and cfg_index and cfg_meta
            and Path(cfg_index).exists() and Path(cfg_meta).exists()):
        return updated  # keep the dedicated index

    index_candidate = Path("data") / f"faiss_z{zoom}.index"
    metadata_candidate = Path("data") / f"faiss_z{zoom}_metadata.npy"
    if index_candidate.exists() and metadata_candidate.exists():
        matching["index_path"] = str(index_candidate)
        matching["metadata_path"] = str(metadata_candidate)

    return updated


def _bounds_tag(bounds: tuple[Any, Any, Any, Any]) -> str:
    return "_".join(f"{float(value):.5f}".replace("-", "m").replace(".", "p") for value in bounds)


def _event_dict(event: TestFlightEvent, *, include_frames: bool) -> dict[str, Any]:
    data = event.to_dict()
    if not include_frames:
        data.pop("camera_frame_b64", None)
        data.pop("camera_frame_format", None)
        debug = data.get("matcher_debug")
        if isinstance(debug, dict) and "mosaic_crop_b64" in debug:
            # Copy before stripping: to_dict() returns matcher_debug by reference.
            data["matcher_debug"] = {
                k: v for k, v in debug.items()
                if k not in (
                    "mosaic_crop_b64",
                    "mosaic_crop_format",
                    "match_viz_b64",
                    "match_viz_format",
                )
            }
    return data


TestFlightRunner.__test__ = False
