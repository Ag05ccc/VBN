"""Grouped, per-module run configuration for the test-flight runtime.

This is the structured replacement for the flat 63-field ``TestFlightOptions``
god-config. Each module of the runtime gets its own small dataclass, and a single
:class:`RunConfig` composes them. The grouping mirrors the architecture's three
core modules plus the surrounding concerns:

- :class:`SimConfig`         — route/camera/simulation (what flies and is rendered).
- :class:`LowRateConfig`     — the absolute relocalizer / matcher-factory surface.
- :class:`HighRateConfig`    — the frame-to-frame tracker + camera realism (M2/M6).
- :class:`FusionConfig`      — the state estimator, fix gates and the spatial gate.
- :class:`SchedulerConfig`   — *when* the expensive low-rate fix runs.
- :class:`AtlasConfig`       — viz/output: frame & debug emission + autopilot egress.
- :class:`DataTestSeamConfig`— the additive default-OFF DataTest real-data seam.

Every field defaults to today's ``TestFlightOptions`` default so a default
``RunConfig()`` is byte-identical to a default ``TestFlightOptions``. The mapping
between the two is exercised by a round-trip identity test, so this grouping can
be adopted incrementally without changing any behavior.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class SimConfig:
    """Route / camera / simulation: what the synthetic flight does and renders."""

    config: str | Path = "atlas_local"
    tile_zoom: int | None = None
    route: str = "rectangle"
    legs: int = 5
    route_margin: float = 0.15
    duration_s: float = 45.0
    dt: float = 0.1
    record_hz: float = 1.0
    alt_ft: float = 500.0
    fov_deg: float = 60.0
    no_attitude_warp: bool = True
    tile_aligned: bool = False
    use_gpu: bool = True
    mosaic_cache_dir: Path = Path("data")
    route_waypoints: tuple[tuple[float, float], ...] | None = None
    route_bounds_margin_deg: float = 0.01
    route_until_complete: bool = False
    duration_margin: float = 1.3


@dataclass(frozen=True)
class LowRateConfig:
    """Absolute relocalizer / ``MatcherFactoryOptions`` surface."""

    matcher: str = "template"
    search_radius_m: float = 800.0
    max_search_radius_m: float | None = None
    min_score: float = 0.3
    # FAISS confidence gate: max L2 distance on normalised embeddings.
    conf_threshold: float = 0.7
    top_k: int | None = None
    # FAISS + LightGlue geometric verification / sub-tile refinement.
    lightglue_verify: bool = False
    verify_min_inliers: int = 10
    verify_min_score: float = 0.02
    verify_search_radius_m: float = 300.0
    verify_max_candidates: int = 5
    # Fine-zoom verify gate (additive, default OFF). When True AND a finer verify
    # mosaic is supplied via the DataTest seam, the LightGlue verifier renders
    # candidates from that finer reference instead of the coarse retrieval mosaic.
    verify_fine_zoom: bool = False
    # Resample the map crop to the camera GSD before LightGlue matching (opt-in).
    match_gsd: bool = False


@dataclass(frozen=True)
class HighRateConfig:
    """Frame-to-frame tracker (M2) + opt-in camera realism (M6)."""

    high_rate: bool = False
    high_rate_gsd_m: float | None = None
    high_rate_backend: str = "patch"
    high_rate_match_interval: int = 5
    # M6 camera realism (Gaussian noise + motion blur), default OFF.
    camera_realism: bool = False
    realism_seed: int | None = 0
    gaussian_sigma: float | None = 5.0
    motion_blur: bool = True


@dataclass(frozen=True)
class FusionConfig:
    """State estimator, fix gates, and the spatial gate."""

    use_fusion: bool = False
    fusion_gate_k: float = 3.0
    fix_min_margin: float | None = None
    fix_uncertainty_m: float | None = None
    fix_reacquire_after: int | None = None
    # Spatial gate (only built when not no_gate and matcher is faiss/patch).
    no_gate: bool = True
    gate_max_speed_ms: float = 80.0
    gate_min_radius_m: float = 300.0
    gate_margin: float = 1.5
    gate_conf_ratio: float = 0.95
    gate_select: str = "rank"


@dataclass(frozen=True)
class SchedulerConfig:
    """When the expensive low-rate fix runs (vs. coasting on dead-reckoning)."""

    low_rate_every_n: int = 1
    low_rate_uncertainty_m: float | None = None
    low_rate_run_on_loss: bool = True


@dataclass(frozen=True)
class AtlasConfig:
    """Viz / output: frame & match-debug emission and autopilot egress."""

    include_frames: bool = False
    include_match_debug: bool = False
    show_lightglue_window: bool = False
    lightglue_window_every_n: int = 1
    lightglue_window_wait_ms: int = 50
    frame_format: str = "JPEG"
    # M4-send: marshal each estimate to a MAVLink GPS_INPUT (adapter never
    # connected here -> send() is a safe no-op until a live link is wired in).
    autopilot_inject: bool = False
    autopilot_device: str = "udp:127.0.0.1:14550"


@dataclass(frozen=True)
class DataTestSeamConfig:
    """The additive default-OFF DataTest real-data seam.

    When set, the runtime replays an external GT trajectory and serves real
    drone frames from ``external_frame_source``; ``cfg_override`` supplies a
    pre-built config dict instead of loading a named profile. All empty/None ->
    the synthetic path is byte-identical.
    """

    external_trajectory: tuple = ()
    external_frame_source: Any = None
    cfg_override: Any = None
    # Optional finer reference mosaic for the fine-zoom verify gate. When set (and
    # low_rate.verify_fine_zoom is on), the LightGlue verifier renders candidates
    # from this finer mosaic; None -> the verifier uses the coarse retrieval
    # mosaic, so the default path is byte-identical.
    verify_mosaic: Any = None


@dataclass(frozen=True)
class RunConfig:
    """Composition of the per-module configs for one test-flight run."""

    sim: SimConfig = field(default_factory=SimConfig)
    low_rate: LowRateConfig = field(default_factory=LowRateConfig)
    high_rate: HighRateConfig = field(default_factory=HighRateConfig)
    fusion: FusionConfig = field(default_factory=FusionConfig)
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)
    atlas: AtlasConfig = field(default_factory=AtlasConfig)
    datatest: DataTestSeamConfig = field(default_factory=DataTestSeamConfig)

    @classmethod
    def from_options(cls, options: Any) -> "RunConfig":
        """Build a :class:`RunConfig` from a flat ``TestFlightOptions``.

        Each flat field is routed to its group by name; missing attributes fall
        back to each group's default, so a partial/legacy options object still
        produces a valid config.
        """

        def group(group_cls: type) -> Any:
            kwargs = {
                f.name: getattr(options, f.name)
                for f in fields(group_cls)
                if hasattr(options, f.name)
            }
            return group_cls(**kwargs)

        return cls(
            sim=group(SimConfig),
            low_rate=group(LowRateConfig),
            high_rate=group(HighRateConfig),
            fusion=group(FusionConfig),
            scheduler=group(SchedulerConfig),
            atlas=group(AtlasConfig),
            datatest=group(DataTestSeamConfig),
        )

    def to_flat(self) -> dict[str, Any]:
        """Flatten back to the ``{field: value}`` dict the flat config uses.

        The inverse of :meth:`from_options`: every grouped field is emitted under
        its original flat name, so ``TestFlightOptions(**run_config.to_flat())``
        reproduces the source options exactly.
        """
        flat: dict[str, Any] = {}
        for group in (
            self.sim,
            self.low_rate,
            self.high_rate,
            self.fusion,
            self.scheduler,
            self.atlas,
            self.datatest,
        ):
            for f in fields(group):
                flat[f.name] = getattr(group, f.name)
        return flat


__all__ = [
    "AtlasConfig",
    "DataTestSeamConfig",
    "FusionConfig",
    "HighRateConfig",
    "LowRateConfig",
    "RunConfig",
    "SchedulerConfig",
    "SimConfig",
]
