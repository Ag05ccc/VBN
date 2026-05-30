"""Sensor-availability-adaptive high-rate backends with graceful degradation.

The high-rate layer is *rate-first*: the autopilot expects a relative-motion
measurement every cycle no matter which sensors are live. This module selects a
backend from the modalities actually present:

* ``VisualOnlyBackend``    — frame-to-frame visual tracker only (camera).
* ``INSOnlyBackend``       — dead-reckon from an INS/IMU-derived velocity &
  heading when no camera frame is available (the fallback path).
* ``MultiModalBackend``    — visual base augmented by INS; INS fills in / takes
  over for any frame the visual tracker cannot resolve.

``build_sensor_backend(available_modalities)`` is a pure factory mapping the set
of live modalities to the right backend. All backends satisfy
:class:`HighRateTrackerProtocol`. The INS path here consumes a small
UAVState-like object (``velocity_north_ms`` / ``velocity_east_ms`` /
``velocity_down_ms`` / ``heading_deg``) supplied via ``ins_provider`` — real
autopilot wiring is a Phase-2 deferral, so tests mock it.
"""

from __future__ import annotations

from typing import Any, Callable, Protocol

from vns.localization.fusion.measurements import (
    Covariance,
    FusedNavigationState,
    HighRateMeasurement,
    LocalizerDebugInfo,
)
from vns.localization.high_rate.motion_model import (
    DEFAULT_BASE_SEARCH_RADIUS_M,
    attitude_search_radius_m,
    propagate_constant_velocity,
)

VISUAL = "visual"
INS = "ins"
IMU = "imu"  # treated as an INS-class modality for backend selection

# Confidence assigned to a pure INS dead-reckoning step (lower than a good
# visual lock; tune later). Kept > 0 so the measurement can be ``accepted``.
INS_CONFIDENCE = 0.4
INS_POSITION_SIGMA_M = 5.0
INS_HEADING_SIGMA_DEG = 2.0


# UAVState-like duck type the INS path reads. Real wiring deferred (Phase 2).
class _INSStateLike(Protocol):
    velocity_north_ms: float | None
    velocity_east_ms: float | None
    velocity_down_ms: float | None
    heading_deg: float | None


INSProvider = Callable[[float], "_INSStateLike | None"]


def _ins_covariance() -> Covariance:
    pos_var = INS_POSITION_SIGMA_M ** 2
    head_var = INS_HEADING_SIGMA_DEG ** 2
    return (
        (pos_var, 0.0, 0.0),
        (0.0, pos_var, 0.0),
        (0.0, 0.0, head_var),
    )


class VisualOnlyBackend:
    """High-rate backend that delegates entirely to a visual frame tracker."""

    name = "visual_only"

    def __init__(self, visual_tracker: Any) -> None:
        self._tracker = visual_tracker

    def reset(self, state: FusedNavigationState | None = None) -> None:
        self._tracker.reset(state)

    def update(
        self,
        frame: Any,
        *,
        timestamp_s: float,
        prior_state: FusedNavigationState | None = None,
    ) -> HighRateMeasurement:
        if frame is None:
            # No camera frame and no other modality -> nothing to report.
            return HighRateMeasurement(
                timestamp_s=timestamp_s,
                covariance=_ins_covariance(),
                status="unavailable",
                debug=LocalizerDebugInfo(
                    backend=self.name, details={"reason": "no_frame_no_fallback"}
                ),
            )
        return self._tracker.update(
            frame, timestamp_s=timestamp_s, prior_state=prior_state
        )


class INSOnlyBackend:
    """Dead-reckoning fallback: constant-velocity propagation from INS/IMU.

    Reads a UAVState-like object from ``ins_provider(timestamp_s)`` (mocked in
    tests) and propagates ``dpos = vel * dt`` in NED. Used when no camera frame
    is available, or as the sole modality when no camera is present at all.
    """

    name = "ins_only"

    def __init__(
        self,
        ins_provider: INSProvider,
        *,
        confidence: float = INS_CONFIDENCE,
    ) -> None:
        self._ins_provider = ins_provider
        self._confidence = float(confidence)
        self._prev_ts: float | None = None

    def reset(self, state: FusedNavigationState | None = None) -> None:
        self._prev_ts = None

    def update(
        self,
        frame: Any,
        *,
        timestamp_s: float,
        prior_state: FusedNavigationState | None = None,
    ) -> HighRateMeasurement:
        ins = self._ins_provider(timestamp_s)
        prev_ts = self._prev_ts
        self._prev_ts = timestamp_s

        if ins is None:
            return HighRateMeasurement(
                timestamp_s=timestamp_s,
                covariance=_ins_covariance(),
                status="unavailable",
                debug=LocalizerDebugInfo(
                    backend=self.name, details={"reason": "no_ins_sample"}
                ),
            )

        dt = max(0.0, timestamp_s - prev_ts) if prev_ts is not None else 0.0
        vn = float(ins.velocity_north_ms or 0.0)
        ve = float(ins.velocity_east_ms or 0.0)
        vd = float(getattr(ins, "velocity_down_ms", 0.0) or 0.0)
        delta = propagate_constant_velocity(vn, ve, dt, velocity_down_ms=vd)

        return HighRateMeasurement(
            timestamp_s=timestamp_s,
            delta_north_m=delta.delta_north_m,
            delta_east_m=delta.delta_east_m,
            delta_down_m=delta.delta_down_m,
            delta_heading_deg=0.0,
            velocity_north_ms=vn,
            velocity_east_ms=ve,
            velocity_down_ms=vd,
            confidence=self._confidence,
            covariance=_ins_covariance(),
            status="accepted",
            debug=LocalizerDebugInfo(
                backend=self.name, details={"dt_s": float(dt), "modality": INS}
            ),
        )


class MultiModalBackend:
    """Visual base augmented by an INS dead-reckoning fallback.

    Each cycle it tries the visual tracker first; if that yields an accepted
    measurement it is returned (optionally tagged as visual). Otherwise — no
    frame, or a low-confidence visual result — it falls back to the INS backend
    so the autopilot always gets a measurement (graceful degradation).
    """

    name = "multi_modal"

    def __init__(
        self,
        visual_tracker: Any,
        ins_backend: INSOnlyBackend,
    ) -> None:
        self._visual = visual_tracker
        self._ins = ins_backend

    def reset(self, state: FusedNavigationState | None = None) -> None:
        self._visual.reset(state)
        self._ins.reset(state)

    def update(
        self,
        frame: Any,
        *,
        timestamp_s: float,
        prior_state: FusedNavigationState | None = None,
    ) -> HighRateMeasurement:
        visual: HighRateMeasurement | None = None
        if frame is not None:
            visual = self._visual.update(
                frame, timestamp_s=timestamp_s, prior_state=prior_state
            )
            if visual.accepted:
                return visual

        # Visual unavailable / not accepted -> dead-reckon on INS.
        ins = self._ins.update(
            frame, timestamp_s=timestamp_s, prior_state=prior_state
        )
        if ins.accepted:
            return ins
        # Neither modality produced an accepted fix; surface the visual attempt
        # if we had one, else the (unavailable) INS result.
        return visual if visual is not None else ins


class SensorManager:
    """Owns the active high-rate backend and exposes the tracker protocol.

    Re-dispatches to :func:`build_sensor_backend` so the live modality set can
    change at runtime (e.g. camera drops out -> fall back to INS-only) without
    the caller needing to know which concrete backend is active.
    """

    name = "sensor_manager"

    def __init__(
        self,
        available_modalities: set[str],
        *,
        visual_tracker: Any | None = None,
        ins_provider: INSProvider | None = None,
        base_search_radius_m: float = DEFAULT_BASE_SEARCH_RADIUS_M,
    ) -> None:
        self._visual_tracker = visual_tracker
        self._ins_provider = ins_provider
        self._base_search_radius_m = float(base_search_radius_m)
        self._seed: FusedNavigationState | None = None
        self.backend = build_sensor_backend(
            available_modalities,
            visual_tracker=visual_tracker,
            ins_provider=ins_provider,
        )
        self.available_modalities = set(available_modalities)

    def set_available_modalities(self, available_modalities: set[str]) -> None:
        """Swap the active backend to match the currently-live sensors."""
        self.available_modalities = set(available_modalities)
        self.backend = build_sensor_backend(
            available_modalities,
            visual_tracker=self._visual_tracker,
            ins_provider=self._ins_provider,
        )
        self.backend.reset(self._seed)

    def search_radius_m(self, *, pitch_deg: float = 0.0, roll_deg: float = 0.0) -> float:
        """Attitude-warped visual search radius (delegates to the motion model)."""
        return attitude_search_radius_m(
            self._base_search_radius_m, pitch_deg=pitch_deg, roll_deg=roll_deg
        )

    def reset(self, state: FusedNavigationState | None = None) -> None:
        self._seed = state
        self.backend.reset(state)

    def update(
        self,
        frame: Any,
        *,
        timestamp_s: float,
        prior_state: FusedNavigationState | None = None,
    ) -> HighRateMeasurement:
        return self.backend.update(
            frame, timestamp_s=timestamp_s, prior_state=prior_state
        )


def build_sensor_backend(
    available_modalities: set[str],
    *,
    visual_tracker: Any | None = None,
    ins_provider: INSProvider | None = None,
):
    """Factory: map the live modality set to a high-rate backend.

    Selection (graceful degradation):
      * visual + (ins|imu) present, both wired -> :class:`MultiModalBackend`
      * visual only (camera wired)             -> :class:`VisualOnlyBackend`
      * ins|imu only (provider wired)          -> :class:`INSOnlyBackend`

    Falls back to a lower-capability backend if a higher one's dependency is
    missing, and raises only when nothing usable is available.
    """
    mods = {m.lower() for m in available_modalities}
    has_visual = VISUAL in mods and visual_tracker is not None
    has_ins = (INS in mods or IMU in mods) and ins_provider is not None

    if has_visual and has_ins:
        return MultiModalBackend(visual_tracker, INSOnlyBackend(ins_provider))
    if has_visual:
        return VisualOnlyBackend(visual_tracker)
    if has_ins:
        return INSOnlyBackend(ins_provider)

    raise ValueError(
        "No usable high-rate modality: need a visual tracker for 'visual' or an "
        f"ins_provider for 'ins'/'imu'. Got modalities={sorted(mods)}, "
        f"visual_tracker={'set' if visual_tracker else 'None'}, "
        f"ins_provider={'set' if ins_provider else 'None'}."
    )
