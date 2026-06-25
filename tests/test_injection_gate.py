"""Tests for the autopilot injection quality gate (Faz 4 / M8).

Covers the pure policy (`evaluate_injection` / `horizontal_uncertainty`) and the
AutopilotAdapter integration: a connected adapter must NOT inject an estimate
that fails the gate (no-send), while still sending eligible committed fixes.
"""

from unittest import mock

import pytest

from vns.communication.autopilot_adapter import AutopilotAdapter
from vns.communication.injection_gate import (
    DEFAULT_MAX_HORIZONTAL_UNCERTAINTY_M,
    InjectionGateConfig,
    evaluate_injection,
    horizontal_uncertainty,
)
from vns.communication.messages import AutopilotCommand, LocalizerEstimate


# -- pure policy: status eligibility -----------------------------------------


@pytest.mark.parametrize("status", ["accepted", "corrected"])
def test_eligible_statuses_pass_with_good_uncertainty(status):
    d = evaluate_injection(status=status, horizontal_uncertainty_m=10.0)
    assert d.eligible
    assert d.reason == "eligible"


@pytest.mark.parametrize(
    "status", ["held", "coast_predicted", "rejected_outlier", "lost", "unknown", None]
)
def test_unsafe_statuses_are_blocked(status):
    d = evaluate_injection(status=status, horizontal_uncertainty_m=1.0)
    assert not d.eligible
    assert d.reason.startswith("status_not_eligible")


# -- pure policy: uncertainty threshold --------------------------------------


def test_uncertainty_above_threshold_blocks():
    d = evaluate_injection(status="accepted", horizontal_uncertainty_m=500.0)
    assert not d.eligible
    assert d.reason.startswith("uncertainty_above_threshold")


def test_uncertainty_at_threshold_passes():
    d = evaluate_injection(
        status="accepted",
        horizontal_uncertainty_m=DEFAULT_MAX_HORIZONTAL_UNCERTAINTY_M,
    )
    assert d.eligible


def test_negative_uncertainty_blocks():
    d = evaluate_injection(status="accepted", horizontal_uncertainty_m=-1.0)
    assert not d.eligible
    assert d.reason == "negative_uncertainty"


def test_missing_uncertainty_fails_closed_by_default():
    d = evaluate_injection(status="accepted", horizontal_uncertainty_m=None)
    assert not d.eligible
    assert d.reason == "no_finite_uncertainty"


def test_nan_uncertainty_fails_closed():
    d = evaluate_injection(status="accepted", horizontal_uncertainty_m=float("nan"))
    assert not d.eligible
    assert d.reason == "no_finite_uncertainty"


def test_missing_uncertainty_allowed_when_not_required():
    cfg = InjectionGateConfig(require_uncertainty=False)
    d = evaluate_injection(status="accepted", horizontal_uncertainty_m=None, config=cfg)
    assert d.eligible


# -- pure policy: config knobs -----------------------------------------------


def test_disabled_gate_passes_everything():
    cfg = InjectionGateConfig(enabled=False)
    d = evaluate_injection(status="held", horizontal_uncertainty_m=9999.0, config=cfg)
    assert d.eligible
    assert d.reason == "gate_disabled"


def test_custom_threshold_and_statuses():
    cfg = InjectionGateConfig(
        max_horizontal_uncertainty_m=5.0, eligible_statuses=frozenset({"accepted"})
    )
    assert evaluate_injection(status="accepted", horizontal_uncertainty_m=4.0, config=cfg).eligible
    assert not evaluate_injection(status="accepted", horizontal_uncertainty_m=6.0, config=cfg).eligible
    assert not evaluate_injection(status="corrected", horizontal_uncertainty_m=1.0, config=cfg).eligible


# -- horizontal_uncertainty resolution ---------------------------------------


def test_horizontal_uncertainty_prefers_error_then_fused():
    assert horizontal_uncertainty(10.0, 99.0) == 10.0  # command error wins
    assert horizontal_uncertainty(None, 8.0) == 8.0     # fall back to fused
    assert horizontal_uncertainty(None, None) is None
    assert horizontal_uncertainty(float("nan"), 7.0) == 7.0  # NaN error -> fused


# -- AutopilotAdapter integration --------------------------------------------


def _make_mock_conn() -> mock.MagicMock:
    conn = mock.MagicMock(name="mavlink_connection")
    conn.mav = mock.MagicMock(name="mav")
    return conn


def _command(status: str = "accepted", error_m: float | None = 10.0) -> AutopilotCommand:
    estimate = LocalizerEstimate(
        t_sec=2.0, lat=41.1, lon=29.2, error_m=error_m, confidence=0.1, status=status,
    )
    return AutopilotCommand.gps_injection(estimate)


def test_adapter_sends_eligible_accepted_fix():
    conn = _make_mock_conn()
    adapter = AutopilotAdapter(connection_factory=lambda cfg: conn).connect()
    packet = adapter.send(_command("accepted", error_m=10.0))
    assert packet is not None
    conn.mav.gps_input_send.assert_called_once()
    assert adapter.sent_count == 1
    assert adapter.blocked_count == 0
    assert adapter.last_decision.eligible


def test_adapter_blocks_held_estimate_no_send():
    conn = _make_mock_conn()
    adapter = AutopilotAdapter(connection_factory=lambda cfg: conn).connect()
    result = adapter.send(_command("held", error_m=10.0))
    assert result is None
    conn.mav.gps_input_send.assert_not_called()
    assert adapter.sent_count == 0
    assert adapter.blocked_count == 1
    assert not adapter.last_decision.eligible
    assert adapter.last_decision.reason.startswith("status_not_eligible")


def test_adapter_blocks_high_uncertainty_accepted_fix():
    conn = _make_mock_conn()
    adapter = AutopilotAdapter(connection_factory=lambda cfg: conn).connect()
    result = adapter.send(_command("accepted", error_m=600.0))
    assert result is None
    conn.mav.gps_input_send.assert_not_called()
    assert adapter.blocked_count == 1


def test_adapter_with_disabled_gate_sends_held():
    conn = _make_mock_conn()
    adapter = AutopilotAdapter(
        connection_factory=lambda cfg: conn,
        gate=InjectionGateConfig(enabled=False),
    ).connect()
    packet = adapter.send(_command("held", error_m=10.0))
    assert packet is not None
    conn.mav.gps_input_send.assert_called_once()
    assert adapter.sent_count == 1


def test_adapter_uses_fused_uncertainty_when_command_error_missing():
    from vns.localization.fusion.measurements import FusedNavigationState

    conn = _make_mock_conn()
    adapter = AutopilotAdapter(connection_factory=lambda cfg: conn).connect()
    fused = FusedNavigationState(
        timestamp_s=2.0, lat=41.1, lon=29.2, uncertainty_m=600.0, status="accepted",
    )
    # error_m None on the command -> gate reads fused uncertainty (600 > 50) -> blocked.
    result = adapter.send(_command("accepted", error_m=None), fused)
    assert result is None
    assert adapter.blocked_count == 1
