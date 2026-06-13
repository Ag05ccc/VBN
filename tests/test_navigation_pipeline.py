"""Tests for the NavigationPipeline composition root.

These exercise the predict/correct loop with fake modules so the pipeline can be
validated without loading any model, proving the three-module architecture
assembles and runs as designed.
"""

from __future__ import annotations

from typing import Any

from vns.localization.fusion.measurements import (
    AbsolutePositionCandidate,
    FusedNavigationState,
    HighRateMeasurement,
    LowRateMeasurement,
)
from vns.localization.fusion.simple_fusion import SimpleFusionEstimator
from vns.localization.scheduler import LowRateScheduler, LowRateScheduleOptions
from vns.pipeline.navigation_pipeline import NavigationPipeline, PipelineStepResult


class FakeHighRate:
    name = "fake_high_rate"

    def __init__(self) -> None:
        self.calls = 0
        self.reset_calls = 0

    def reset(self, state: FusedNavigationState | None = None) -> None:
        self.reset_calls += 1

    def update(self, frame: Any, *, timestamp_s: float, prior_state=None) -> HighRateMeasurement:
        self.calls += 1
        # Move 100 m north each frame.
        return HighRateMeasurement(
            timestamp_s=timestamp_s,
            delta_north_m=100.0,
            confidence=0.9,
            status="accepted",
        )


class FakeLowRate:
    name = "fake_low_rate"

    def __init__(self, lat: float = 39.5, lon: float = 31.0) -> None:
        self.calls = 0
        self.reset_calls = 0
        self.lat = lat
        self.lon = lon

    def reset(self) -> None:
        self.reset_calls += 1

    def localize(self, frame: Any, *, timestamp_s: float, prior_state=None) -> LowRateMeasurement:
        self.calls += 1
        return LowRateMeasurement(
            timestamp_s=timestamp_s,
            candidates=(
                AbsolutePositionCandidate(lat=self.lat, lon=self.lon, confidence=1.0),
            ),
            confidence=1.0,
            status="accepted",
        )


def _seeded_fusion(lat: float = 39.5, lon: float = 31.0) -> SimpleFusionEstimator:
    return SimpleFusionEstimator(
        FusedNavigationState(timestamp_s=0.0, lat=lat, lon=lon, heading_deg=0.0, status="seeded")
    )


def test_pipeline_runs_predict_then_correct_every_frame() -> None:
    high = FakeHighRate()
    low = FakeLowRate(lat=40.0, lon=31.0)
    fusion = _seeded_fusion()
    pipe = NavigationPipeline(fusion=fusion, high_rate=high, low_rate=low)

    r0 = pipe.step("frame0", timestamp_s=0.0)
    assert isinstance(r0, PipelineStepResult)
    # High-rate ran (predict) and low-rate ran (correct), default scheduler = every frame.
    assert high.calls == 1
    assert low.calls == 1
    assert r0.ran_low_rate is True
    # Low-rate correction owns the final state.
    assert r0.state.status == "corrected"
    assert abs(r0.state.lat - 40.0) < 1e-9


def test_pipeline_high_rate_only_coasts_without_low_rate() -> None:
    high = FakeHighRate()
    fusion = _seeded_fusion(lat=39.5, lon=31.0)
    pipe = NavigationPipeline(fusion=fusion, high_rate=high, low_rate=None)

    r0 = pipe.step("f", timestamp_s=0.0)
    r1 = pipe.step("f", timestamp_s=1.0)
    assert high.calls == 2
    assert r1.ran_low_rate is False
    # Two +100 m north predictions moved the state north of the seed.
    assert r1.state.lat > 39.5
    assert r1.state.status == "predicted"


def test_pipeline_scheduler_gates_low_rate_cadence() -> None:
    high = FakeHighRate()
    low = FakeLowRate()
    fusion = _seeded_fusion()
    scheduler = LowRateScheduler(LowRateScheduleOptions(every_n_frames=3, run_at_start=True))
    pipe = NavigationPipeline(fusion=fusion, high_rate=high, low_rate=low, scheduler=scheduler)

    ran = [pipe.step("f", timestamp_s=float(i), frame_index=i).ran_low_rate for i in range(6)]
    # Frame 0 = start, then every 3rd frame (3) -> low-rate runs on 0 and 3.
    assert ran == [True, False, False, True, False, False]
    assert low.calls == 2
    # High-rate still ran every frame.
    assert high.calls == 6


def test_pipeline_low_rate_only_is_valid_composition() -> None:
    low = FakeLowRate(lat=38.0, lon=30.0)
    fusion = _seeded_fusion()
    pipe = NavigationPipeline(fusion=fusion, high_rate=None, low_rate=low)

    r0 = pipe.step("f", timestamp_s=0.0)
    assert r0.high_rate is None
    assert r0.ran_low_rate is True
    assert abs(r0.state.lat - 38.0) < 1e-9


def test_pipeline_reset_resets_all_modules() -> None:
    high = FakeHighRate()
    low = FakeLowRate()
    fusion = _seeded_fusion()
    pipe = NavigationPipeline(fusion=fusion, high_rate=high, low_rate=low)
    pipe.step("f", timestamp_s=0.0)

    pipe.reset(FusedNavigationState(timestamp_s=0.0, lat=39.5, lon=31.0, status="seeded"))
    assert high.reset_calls == 1
    assert low.reset_calls == 1
    # Frame counter restarted -> next step is treated as the bootstrap frame.
    r = pipe.step("f", timestamp_s=0.0)
    assert r.frame_index == 0
    assert r.ran_low_rate is True


def test_step_with_measurements_predicts_then_corrects() -> None:
    fusion = _seeded_fusion(lat=39.5, lon=31.0)
    pipe = NavigationPipeline(fusion=fusion, high_rate=None, low_rate=None)

    hr = HighRateMeasurement(timestamp_s=1.0, delta_north_m=100.0, confidence=0.9, status="accepted")
    lr = LowRateMeasurement(
        timestamp_s=1.0,
        candidates=(AbsolutePositionCandidate(lat=40.0, lon=31.0, confidence=1.0),),
        status="accepted",
    )
    r = pipe.step_with_measurements(
        timestamp_s=1.0, high_rate=hr, low_rate=lr, ran_low_rate=True, schedule_reason="every_frame"
    )
    # Correct (absolute fix) owns the final state.
    assert r.state.status == "corrected"
    assert abs(r.state.lat - 40.0) < 1e-9
    assert r.ran_low_rate is True
    assert r.schedule_reason == "every_frame"
    assert r.high_rate is hr and r.low_rate is lr


def test_step_with_measurements_coast_predicts_only() -> None:
    fusion = _seeded_fusion(lat=39.5, lon=31.0)
    pipe = NavigationPipeline(fusion=fusion, high_rate=None, low_rate=None)

    hr = HighRateMeasurement(timestamp_s=1.0, delta_north_m=100.0, confidence=0.9, status="accepted")
    # A low-rate measurement is present but ran_low_rate is False -> NOT applied.
    lr = LowRateMeasurement(
        timestamp_s=1.0,
        candidates=(AbsolutePositionCandidate(lat=45.0, lon=31.0, confidence=1.0),),
        status="accepted",
    )
    r = pipe.step_with_measurements(
        timestamp_s=1.0, high_rate=hr, low_rate=lr, ran_low_rate=False, schedule_reason="coast"
    )
    assert r.state.status == "predicted"  # predict ran, correct did not
    assert r.ran_low_rate is False
    # State moved north from the +100 m predict, NOT snapped to the 45.0 fix.
    assert r.state.lat > 39.5
    assert r.state.lat < 40.0


def test_step_with_measurements_honors_gate_k() -> None:
    fusion = _seeded_fusion(lat=39.5, lon=31.0)
    pipe = NavigationPipeline(fusion=fusion, high_rate=None, low_rate=None, gate_k=3.0)
    # No predict; outlier fix with tight uncertainty -> rejected by the gate.
    lr = LowRateMeasurement(
        timestamp_s=0.0,
        candidates=(AbsolutePositionCandidate(lat=45.0, lon=31.0, uncertainty_m=5.0, confidence=1.0),),
        uncertainty_m=5.0,
        status="accepted",
    )
    r = pipe.step_with_measurements(timestamp_s=0.0, low_rate=lr, ran_low_rate=True)
    assert r.state.status == "rejected_outlier"
    assert abs(r.state.lat - 39.5) < 1e-6


def test_pipeline_gate_k_rejects_outlier_correction() -> None:
    high = FakeHighRate()
    # Low-rate returns a wild outlier far from the seed/prediction.
    low = FakeLowRate(lat=45.0, lon=31.0)
    fusion = _seeded_fusion(lat=39.5, lon=31.0)
    pipe = NavigationPipeline(fusion=fusion, high_rate=None, low_rate=low, gate_k=3.0)

    # No high-rate; seed prior present. Outlier with tight uncertainty -> rejected.
    low_meas_uncertainty = LowRateMeasurement(
        timestamp_s=0.0,
        candidates=(AbsolutePositionCandidate(lat=45.0, lon=31.0, uncertainty_m=5.0, confidence=1.0),),
        uncertainty_m=5.0,
        status="accepted",
    )
    # Drive fusion.correct directly through a low-rate that reports uncertainty.
    low.localize = lambda frame, *, timestamp_s, prior_state=None: low_meas_uncertainty  # type: ignore
    r = pipe.step("f", timestamp_s=0.0)
    assert r.state.status == "rejected_outlier"
    # State held near the seed, did not snap to the 45.0 outlier.
    assert abs(r.state.lat - 39.5) < 1e-6
