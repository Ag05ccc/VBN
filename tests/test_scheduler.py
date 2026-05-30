"""Unit tests for the pure low-rate scheduling policy."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from vns.localization.scheduler import LowRateScheduleOptions, LowRateScheduler

pytestmark = pytest.mark.unit


def _run_indices(scheduler: LowRateScheduler, n: int, **kw) -> list[int]:
    runs = []
    for i in range(n):
        run, _ = scheduler.should_run(i, **kw)
        if run:
            scheduler.mark_ran(i)
            runs.append(i)
    return runs


def test_every_n_1_runs_every_frame():
    s = LowRateScheduler(LowRateScheduleOptions(every_n_frames=1))
    assert _run_indices(s, 5) == [0, 1, 2, 3, 4]


def test_every_n_5_runs_periodically():
    s = LowRateScheduler(LowRateScheduleOptions(every_n_frames=5, run_on_loss=False))
    assert _run_indices(s, 12) == [0, 5, 10]


def test_start_trigger():
    s = LowRateScheduler(LowRateScheduleOptions(every_n_frames=10))
    run, reason = s.should_run(0)
    assert run and reason == "start"


def test_track_lost_trigger_overrides_cadence():
    s = LowRateScheduler(LowRateScheduleOptions(every_n_frames=10, run_on_loss=True))
    s.should_run(0)
    s.mark_ran(0)
    run, reason = s.should_run(1, last_status="held_verifier")
    assert run and reason == "track_lost"


def test_uncertainty_trigger():
    s = LowRateScheduler(
        LowRateScheduleOptions(every_n_frames=10, run_on_loss=False, uncertainty_trigger_m=20.0)
    )
    s.should_run(0)
    s.mark_ran(0)
    run, reason = s.should_run(1, fused_state=SimpleNamespace(uncertainty_m=25.0))
    assert run and reason == "uncertainty"
    # Below threshold and within cadence -> coast.
    run2, reason2 = s.should_run(1, fused_state=SimpleNamespace(uncertainty_m=5.0))
    assert not run2 and reason2 == "coast"


def test_should_run_is_side_effect_free():
    s = LowRateScheduler(LowRateScheduleOptions(every_n_frames=3))
    s.should_run(0)
    s.mark_ran(0)
    # Calling should_run repeatedly must not change state until mark_ran.
    first = s.should_run(5)
    second = s.should_run(5)
    assert first == second
