"""Tests for AutopilotAdapter using a mocked MAVLink connection.

No real serial/network I/O and no pymavlink installation is required: the
connection is supplied either via ``connection_factory`` or by injecting a fake
``pymavlink`` package into ``sys.modules``.
"""

import sys
from types import ModuleType
from unittest import mock

import pytest

from vns.communication.autopilot_adapter import AutopilotAdapter, ConnectionConfig
from vns.communication.messages import AutopilotCommand, LocalizerEstimate
from vns.localization.fusion.measurements import FusedNavigationState


def _command(status: str = "accepted") -> AutopilotCommand:
    estimate = LocalizerEstimate(
        t_sec=2.0, lat=41.1, lon=29.2, error_m=10.0, confidence=0.1, status=status,
    )
    return AutopilotCommand.gps_injection(estimate)


def _make_mock_conn() -> mock.MagicMock:
    conn = mock.MagicMock(name="mavlink_connection")
    conn.mav = mock.MagicMock(name="mav")
    return conn


# -- lifecycle ---------------------------------------------------------------


def test_connect_uses_connection_factory():
    conn = _make_mock_conn()
    factory = mock.MagicMock(return_value=conn)
    adapter = AutopilotAdapter(connection_factory=factory)

    assert not adapter.is_connected
    adapter.connect()
    assert adapter.is_connected
    factory.assert_called_once_with(adapter.config)


def test_connect_is_idempotent():
    factory = mock.MagicMock(return_value=_make_mock_conn())
    adapter = AutopilotAdapter(connection_factory=factory)
    adapter.connect()
    adapter.connect()
    # Factory invoked only once despite two connect() calls.
    factory.assert_called_once()


def test_disconnect_idempotent_and_closes_connection():
    conn = _make_mock_conn()
    adapter = AutopilotAdapter(connection_factory=lambda cfg: conn)
    adapter.connect()
    adapter.disconnect()
    conn.close.assert_called_once()
    assert not adapter.is_connected
    # Second disconnect is a no-op (does not raise, does not re-close).
    adapter.disconnect()
    conn.close.assert_called_once()


def test_context_manager_connects_and_disconnects():
    conn = _make_mock_conn()
    with AutopilotAdapter(connection_factory=lambda cfg: conn) as adapter:
        assert adapter.is_connected
    assert not adapter.is_connected
    conn.close.assert_called_once()


# -- send --------------------------------------------------------------------


def test_send_invokes_gps_input_send_with_packet():
    conn = _make_mock_conn()
    adapter = AutopilotAdapter(connection_factory=lambda cfg: conn).connect()

    packet = adapter.send(_command())

    assert packet is not None
    conn.mav.gps_input_send.assert_called_once()
    # The packet passed to the link matches the returned packet (kwargs).
    _, kwargs = conn.mav.gps_input_send.call_args
    assert kwargs == packet
    assert kwargs["lat"] == round(41.1 * 1e7)
    assert kwargs["lon"] == round(29.2 * 1e7)
    assert adapter.sent_count == 1


def test_send_with_fused_state_carries_alt_and_velocity():
    conn = _make_mock_conn()
    adapter = AutopilotAdapter(connection_factory=lambda cfg: conn).connect()
    fused = FusedNavigationState(
        timestamp_s=2.0,
        lat=41.1,
        lon=29.2,
        alt_m=200.0,
        velocity_north_ms=5.0,
        velocity_east_ms=1.0,
        velocity_down_ms=0.0,
        heading_deg=45.0,
        status="accepted",
    )

    packet = adapter.send(_command(), fused)

    _, kwargs = conn.mav.gps_input_send.call_args
    assert kwargs["alt"] == 200.0
    assert kwargs["vn"] == 5.0
    assert kwargs["ve"] == 1.0
    assert kwargs["yaw"] == 4500
    assert packet["alt"] == 200.0


def test_send_per_frame_safe_when_disconnected_returns_none():
    # Default config: raise_if_disconnected=False -> safe/cheap per-frame call.
    adapter = AutopilotAdapter()
    assert not adapter.is_connected
    result = adapter.send(_command())
    assert result is None
    assert adapter.sent_count == 0


def test_send_raises_when_disconnected_if_configured():
    cfg = ConnectionConfig(raise_if_disconnected=True)
    adapter = AutopilotAdapter(config=cfg)
    with pytest.raises(RuntimeError):
        adapter.send(_command())


def test_send_rejects_non_gps_injection_command():
    conn = _make_mock_conn()
    adapter = AutopilotAdapter(connection_factory=lambda cfg: conn).connect()
    bad = AutopilotCommand(t_sec=1.0, command_type="something_else", payload={})
    with pytest.raises(ValueError):
        adapter.send(bad)


def test_send_multiple_frames_increments_count():
    conn = _make_mock_conn()
    adapter = AutopilotAdapter(connection_factory=lambda cfg: conn).connect()
    for _ in range(5):
        adapter.send(_command())
    assert adapter.sent_count == 5
    assert conn.mav.gps_input_send.call_count == 5


# -- pymavlink lazy/mock path ------------------------------------------------


def test_connect_uses_pymavlink_mavutil_when_no_factory():
    """connect() with no factory imports pymavlink.mavutil lazily."""
    conn = _make_mock_conn()

    fake_mavutil = ModuleType("pymavlink.mavutil")
    fake_mavutil.mavlink_connection = mock.MagicMock(return_value=conn)
    fake_pymavlink = ModuleType("pymavlink")
    fake_pymavlink.mavutil = fake_mavutil

    with mock.patch.dict(
        sys.modules,
        {"pymavlink": fake_pymavlink, "pymavlink.mavutil": fake_mavutil},
    ):
        cfg = ConnectionConfig(device="udp:127.0.0.1:14550")
        adapter = AutopilotAdapter(config=cfg)
        adapter.connect()
        assert adapter.is_connected
        fake_mavutil.mavlink_connection.assert_called_once()
        _, kwargs = fake_mavutil.mavlink_connection.call_args
        assert kwargs["baud"] == cfg.baud
        # Sending then works through the fake connection.
        adapter.send(_command())
        conn.mav.gps_input_send.assert_called_once()


def test_connect_raises_helpful_error_when_pymavlink_missing():
    """If pymavlink is genuinely absent, connect() raises a clear RuntimeError."""
    # Ensure pymavlink import fails inside connect().
    with mock.patch.dict(sys.modules, {"pymavlink": None}):
        adapter = AutopilotAdapter()
        with pytest.raises(RuntimeError, match="pymavlink"):
            adapter.connect()
