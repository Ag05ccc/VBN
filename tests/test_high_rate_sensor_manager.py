"""Unit tests for the high-rate SensorManager + motion model (synthetic only).

Covers backend selection (visual-only / ins-only / multi-modal), graceful
degradation when the camera frame is missing, and the constant-velocity /
attitude-warp / covariance-decay motion model. INS is mocked via a tiny
UAVState-like object (real wiring deferred to Phase 2).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest

from vns.localization.fusion.measurements import FusedNavigationState, HighRateMeasurement
from vns.localization.high_rate.motion_model import (
    DEFAULT_BASE_SEARCH_RADIUS_M,
    attitude_search_radius_m,
    decay_covariance,
    propagate_constant_velocity,
)
from vns.localization.high_rate.sensor_manager import (
    INSOnlyBackend,
    MultiModalBackend,
    SensorManager,
    VisualOnlyBackend,
    build_sensor_backend,
)


# --------------------------------------------------------------------------
# Mocks
# --------------------------------------------------------------------------


@dataclass
class FakeUAVState:
    velocity_north_ms: float | None = 0.0
    velocity_east_ms: float | None = 0.0
    velocity_down_ms: float | None = 0.0
    heading_deg: float | None = 0.0


class FakeVisualTracker:
    """Returns an accepted measurement only when handed a real array frame."""

    name = "fake_visual"

    def __init__(self) -> None:
        self.reset_calls = 0
        self.update_calls = 0

    def reset(self, state=None) -> None:
        self.reset_calls += 1

    def update(self, frame, *, timestamp_s, prior_state=None) -> HighRateMeasurement:
        self.update_calls += 1
        if frame is None:
            return HighRateMeasurement(timestamp_s=timestamp_s, status="unavailable")
        return HighRateMeasurement(
            timestamp_s=timestamp_s,
            delta_north_m=1.0,
            confidence=0.9,
            status="accepted",
        )


def _ins_provider(state: FakeUAVState | None):
    return lambda ts: state


# --------------------------------------------------------------------------
# Factory / backend selection
# --------------------------------------------------------------------------


def test_factory_selects_visual_only() -> None:
    backend = build_sensor_backend({"visual"}, visual_tracker=FakeVisualTracker())
    assert isinstance(backend, VisualOnlyBackend)
    assert backend.name == "visual_only"


def test_factory_selects_ins_only() -> None:
    backend = build_sensor_backend({"ins"}, ins_provider=_ins_provider(FakeUAVState()))
    assert isinstance(backend, INSOnlyBackend)
    assert backend.name == "ins_only"


def test_factory_imu_modality_maps_to_ins_backend() -> None:
    backend = build_sensor_backend({"imu"}, ins_provider=_ins_provider(FakeUAVState()))
    assert isinstance(backend, INSOnlyBackend)


def test_factory_selects_multi_modal() -> None:
    backend = build_sensor_backend(
        {"visual", "ins"},
        visual_tracker=FakeVisualTracker(),
        ins_provider=_ins_provider(FakeUAVState()),
    )
    assert isinstance(backend, MultiModalBackend)
    assert backend.name == "multi_modal"


def test_factory_degrades_to_visual_when_ins_provider_missing() -> None:
    # 'ins' requested but no provider wired -> fall back to visual-only.
    backend = build_sensor_backend(
        {"visual", "ins"}, visual_tracker=FakeVisualTracker()
    )
    assert isinstance(backend, VisualOnlyBackend)


def test_factory_degrades_to_ins_when_visual_tracker_missing() -> None:
    backend = build_sensor_backend(
        {"visual", "ins"}, ins_provider=_ins_provider(FakeUAVState())
    )
    assert isinstance(backend, INSOnlyBackend)


def test_factory_raises_when_no_usable_modality() -> None:
    with pytest.raises(ValueError):
        build_sensor_backend({"visual"})  # no tracker wired
    with pytest.raises(ValueError):
        build_sensor_backend(set())


# --------------------------------------------------------------------------
# Backend behaviour
# --------------------------------------------------------------------------


def test_visual_only_passes_through_frame() -> None:
    tracker = FakeVisualTracker()
    backend = VisualOnlyBackend(tracker)
    m = backend.update(np.zeros((4, 4, 8)), timestamp_s=1.0)
    assert m.accepted
    assert tracker.update_calls == 1


def test_visual_only_unavailable_without_frame() -> None:
    backend = VisualOnlyBackend(FakeVisualTracker())
    m = backend.update(None, timestamp_s=1.0)
    assert m.status == "unavailable"
    assert not m.accepted


def test_ins_only_constant_velocity_dead_reckoning() -> None:
    state = FakeUAVState(velocity_north_ms=10.0, velocity_east_ms=4.0)
    backend = INSOnlyBackend(_ins_provider(state))
    backend.update(None, timestamp_s=0.0)  # seed prev_ts
    m = backend.update(None, timestamp_s=0.1)  # dt = 0.1
    assert m.accepted
    assert m.delta_north_m == pytest.approx(1.0)  # 10 * 0.1
    assert m.delta_east_m == pytest.approx(0.4)
    assert m.velocity_north_ms == pytest.approx(10.0)
    assert m.covariance is not None
    assert len(m.covariance) == 3


def test_ins_only_unavailable_when_no_sample() -> None:
    backend = INSOnlyBackend(_ins_provider(None))
    m = backend.update(None, timestamp_s=1.0)
    assert m.status == "unavailable"
    assert not m.accepted


def test_multimodal_prefers_visual_when_frame_present() -> None:
    visual = FakeVisualTracker()
    ins = INSOnlyBackend(_ins_provider(FakeUAVState(velocity_north_ms=99.0)))
    backend = MultiModalBackend(visual, ins)
    backend.update(np.zeros((4, 4, 8)), timestamp_s=0.0)
    m = backend.update(np.zeros((4, 4, 8)), timestamp_s=0.1)
    assert m.accepted
    assert m.delta_north_m == pytest.approx(1.0)  # from visual, not the 99 m/s INS


def test_multimodal_degrades_to_ins_without_frame() -> None:
    visual = FakeVisualTracker()
    ins = INSOnlyBackend(_ins_provider(FakeUAVState(velocity_north_ms=20.0)))
    backend = MultiModalBackend(visual, ins)
    backend.update(None, timestamp_s=0.0)  # no frame -> INS seeds prev_ts
    m = backend.update(None, timestamp_s=0.1)  # graceful degradation to INS
    assert m.accepted
    assert m.delta_north_m == pytest.approx(2.0)  # 20 * 0.1, INS path


# --------------------------------------------------------------------------
# SensorManager wrapper
# --------------------------------------------------------------------------


def test_sensor_manager_dispatches_and_can_switch_modalities() -> None:
    tracker = FakeVisualTracker()
    state = FakeUAVState(velocity_north_ms=20.0)
    mgr = SensorManager(
        {"visual", "ins"},
        visual_tracker=tracker,
        ins_provider=_ins_provider(state),
    )
    assert isinstance(mgr.backend, MultiModalBackend)
    m = mgr.update(np.zeros((4, 4, 8)), timestamp_s=0.1)
    assert m.accepted

    # Camera drops out -> reconfigure to INS-only (graceful degradation).
    mgr.set_available_modalities({"ins"})
    assert isinstance(mgr.backend, INSOnlyBackend)
    mgr.update(None, timestamp_s=0.2)
    m2 = mgr.update(None, timestamp_s=0.3)
    assert m2.accepted
    assert m2.delta_north_m == pytest.approx(2.0)  # 20 * 0.1


def test_sensor_manager_reset_propagates_seed() -> None:
    tracker = FakeVisualTracker()
    mgr = SensorManager({"visual"}, visual_tracker=tracker)
    mgr.reset(FusedNavigationState(timestamp_s=0.0, heading_deg=10.0))
    assert tracker.reset_calls >= 1


def test_sensor_manager_search_radius_warps_with_attitude() -> None:
    mgr = SensorManager({"visual"}, visual_tracker=FakeVisualTracker())
    flat = mgr.search_radius_m(pitch_deg=0.0)
    pitched = mgr.search_radius_m(pitch_deg=30.0)
    assert flat == pytest.approx(DEFAULT_BASE_SEARCH_RADIUS_M)
    assert pitched > flat


# --------------------------------------------------------------------------
# Motion model
# --------------------------------------------------------------------------


def test_motion_model_constant_velocity() -> None:
    d = propagate_constant_velocity(10.0, 0.0, 0.1)
    assert d.delta_north_m == pytest.approx(1.0)
    assert d.delta_east_m == pytest.approx(0.0)
    assert d.dt_s == pytest.approx(0.1)


def test_motion_model_constant_velocity_all_axes() -> None:
    d = propagate_constant_velocity(5.0, -3.0, 2.0, velocity_down_ms=1.0)
    assert d.delta_north_m == pytest.approx(10.0)
    assert d.delta_east_m == pytest.approx(-6.0)
    assert d.delta_down_m == pytest.approx(2.0)


def test_motion_model_clamps_negative_dt() -> None:
    d = propagate_constant_velocity(10.0, 10.0, -1.0)
    assert d.delta_north_m == 0.0
    assert d.delta_east_m == 0.0


def test_attitude_warp_expands_search_radius_with_pitch() -> None:
    base = 100.0
    r0 = attitude_search_radius_m(base, pitch_deg=0.0)
    r30 = attitude_search_radius_m(base, pitch_deg=30.0)
    r60 = attitude_search_radius_m(base, pitch_deg=60.0)
    assert r0 == pytest.approx(base)
    assert r30 > r0
    assert r60 > r30
    # 30 deg secant ~ 1.1547.
    assert r30 == pytest.approx(base / np.cos(np.radians(30.0)), rel=1e-6)


def test_attitude_warp_is_clamped() -> None:
    huge = attitude_search_radius_m(100.0, pitch_deg=89.999)
    assert huge <= 100.0 * 6.0 + 1e-6  # MAX_ATTITUDE_SCALE


def test_covariance_decays_with_age() -> None:
    cov = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    fresh = decay_covariance(cov, age_s=0.0)
    aged = decay_covariance(cov, age_s=4.0)  # 1 + 0.5*4 = 3x
    assert fresh[0][0] == pytest.approx(1.0)
    assert aged[0][0] == pytest.approx(3.0)
    assert aged[1][1] == pytest.approx(3.0)
    # Monotonic growth.
    older = decay_covariance(cov, age_s=10.0)
    assert older[0][0] > aged[0][0]


def test_covariance_decay_is_clamped() -> None:
    cov = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    capped = decay_covariance(cov, age_s=1_000_000.0)
    assert capped[0][0] <= 25.0 + 1e-6  # MAX_COVARIANCE_AGE_SCALE
