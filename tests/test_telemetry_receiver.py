"""Tests for MAVLinkTelemetryReceiver using FAKE/mocked MAVLink messages.

No real serial/network I/O and no pymavlink installation is required: the
connection is supplied via ``connection_factory`` (a fake connection whose
``recv_match`` yields fake message objects) or by injecting a fake ``pymavlink``
package into ``sys.modules``.
"""

import math
import sys
from types import ModuleType, SimpleNamespace
from unittest import mock

import pytest

from vns.communication.messages import ImuSample, NavigationState
from vns.communication.telemetry_receiver import MAVLinkTelemetryReceiver
from vns.communication.autopilot_adapter import ConnectionConfig


# -- fake message factories --------------------------------------------------


def _attitude(roll=0.0, pitch=0.0, yaw=0.0, time_boot_ms=1000):
    return SimpleNamespace(
        get_type=lambda: "ATTITUDE",
        roll=roll,
        pitch=pitch,
        yaw=yaw,
        rollspeed=0.0,
        pitchspeed=0.0,
        yawspeed=0.0,
        time_boot_ms=time_boot_ms,
    )


def _global_position(lat=41.0, lon=29.0, alt_m=150.0, vn=10.0, ve=3.0, vd=-0.2,
                     hdg_deg=90.0, time_boot_ms=1000):
    hdg = 65535 if hdg_deg is None else int(round(hdg_deg * 100.0))
    return SimpleNamespace(
        get_type=lambda: "GLOBAL_POSITION_INT",
        lat=int(round(lat * 1e7)),
        lon=int(round(lon * 1e7)),
        alt=int(round(alt_m * 1000.0)),  # mm
        relative_alt=0,
        vx=int(round(vn * 100.0)),  # cm/s
        vy=int(round(ve * 100.0)),
        vz=int(round(vd * 100.0)),
        hdg=hdg,
        time_boot_ms=time_boot_ms,
    )


def _raw_imu(xacc=0, yacc=0, zacc=-1000, xgyro=0, ygyro=0, zgyro=0, time_usec=2_000_000):
    # accel in mG, gyro in millirad/s.
    return SimpleNamespace(
        get_type=lambda: "RAW_IMU",
        xacc=xacc, yacc=yacc, zacc=zacc,
        xgyro=xgyro, ygyro=ygyro, zgyro=zgyro,
        time_usec=time_usec,
    )


def _scaled_imu(xacc=0, yacc=0, zacc=1000, xgyro=100, ygyro=0, zgyro=0, time_boot_ms=3000):
    return SimpleNamespace(
        get_type=lambda: "SCALED_IMU",
        xacc=xacc, yacc=yacc, zacc=zacc,
        xgyro=xgyro, ygyro=ygyro, zgyro=zgyro,
        time_boot_ms=time_boot_ms,
    )


class _FakeConn:
    """A fake MAVLink connection: yields queued messages from recv_match."""

    def __init__(self, messages):
        self._queue = list(messages)
        self.closed = False

    def recv_match(self, blocking=False, timeout=None):
        if not self._queue:
            return None
        return self._queue.pop(0)

    def close(self):
        self.closed = True


def _receiver(messages, **kwargs):
    conn = _FakeConn(messages)
    rx = MAVLinkTelemetryReceiver(
        connection_factory=lambda cfg: conn, **kwargs
    ).connect()
    return rx, conn


# -- lifecycle ---------------------------------------------------------------


def test_connect_uses_connection_factory_and_close_idempotent():
    conn = _FakeConn([])
    factory = mock.MagicMock(return_value=conn)
    rx = MAVLinkTelemetryReceiver(connection_factory=factory)
    assert not rx.is_connected
    rx.connect()
    assert rx.is_connected
    factory.assert_called_once_with(rx.config)
    # idempotent connect
    rx.connect()
    factory.assert_called_once()
    rx.close()
    assert conn.closed
    assert not rx.is_connected
    rx.close()  # no-op, no raise


def test_recv_raises_when_disconnected():
    rx = MAVLinkTelemetryReceiver(connection_factory=lambda cfg: _FakeConn([]))
    with pytest.raises(RuntimeError):
        rx.recv()


def test_context_manager_connects_and_closes():
    conn = _FakeConn([])
    with MAVLinkTelemetryReceiver(connection_factory=lambda cfg: conn) as rx:
        assert rx.is_connected
    assert conn.closed


# -- ATTITUDE decoding (radians -> degrees) ----------------------------------


def test_attitude_radians_converted_to_degrees():
    roll = math.radians(10.0)
    pitch = math.radians(-5.0)
    yaw = math.radians(90.0)
    # Need a global position first for a NavigationState to assemble.
    rx, _ = _receiver([_global_position(), _attitude(roll=roll, pitch=pitch, yaw=yaw)])
    msgs = rx.poll()
    assert len(msgs) == 2
    state = msgs[-1]
    assert isinstance(state, NavigationState)
    assert state.roll_deg == pytest.approx(10.0)
    assert state.pitch_deg == pytest.approx(-5.0)
    assert state.heading_deg == pytest.approx(90.0)


def test_attitude_negative_yaw_wrapped_to_0_360():
    rx, _ = _receiver([
        _global_position(),
        _attitude(yaw=math.radians(-90.0)),
    ])
    msgs = rx.poll()
    state = msgs[-1]
    assert state.heading_deg == pytest.approx(270.0)


def test_attitude_without_global_position_yields_nothing():
    rx, _ = _receiver([_attitude(roll=0.1)])
    msgs = rx.poll()
    # No global position cached yet -> no NavigationState can be assembled.
    assert msgs == []


# -- GLOBAL_POSITION_INT decoding (1e7, mm, cm/s, cdeg) ----------------------


def test_global_position_unit_conversions():
    rx, _ = _receiver([
        _global_position(lat=41.123456, lon=29.654321, alt_m=200.0,
                         vn=12.5, ve=-3.2, vd=0.5, hdg_deg=123.45),
    ])
    msgs = rx.poll()
    assert len(msgs) == 1
    state = msgs[0]
    assert isinstance(state, NavigationState)
    assert state.lat == pytest.approx(41.123456, abs=1e-6)
    assert state.lon == pytest.approx(29.654321, abs=1e-6)
    assert state.alt_m == pytest.approx(200.0)
    assert state.vel_north_ms == pytest.approx(12.5)
    assert state.vel_east_ms == pytest.approx(-3.2)
    assert state.vel_down_ms == pytest.approx(0.5)
    # No attitude yet -> heading falls back to GPS course heading.
    assert state.heading_deg == pytest.approx(123.45)
    assert state.roll_deg == 0.0
    assert state.pitch_deg == 0.0
    assert state.source == "autopilot"


def test_global_position_unknown_heading_falls_back_to_zero():
    rx, _ = _receiver([_global_position(hdg_deg=None)])
    state = rx.poll()[0]
    # hdg == 65535 -> unknown -> 0.0 with no attitude.
    assert state.heading_deg == 0.0


def test_pose_combines_latest_position_and_attitude():
    # Position then attitude: attitude overrides heading/roll/pitch.
    rx, _ = _receiver([
        _global_position(lat=10.0, lon=20.0, alt_m=300.0, hdg_deg=10.0),
        _attitude(roll=math.radians(3.0), pitch=math.radians(4.0),
                  yaw=math.radians(200.0)),
    ])
    msgs = rx.poll()
    state = msgs[-1]
    assert state.lat == pytest.approx(10.0)
    assert state.alt_m == pytest.approx(300.0)
    assert state.roll_deg == pytest.approx(3.0)
    assert state.pitch_deg == pytest.approx(4.0)
    # attitude yaw wins over GPS course heading
    assert state.heading_deg == pytest.approx(200.0)


# -- IMU decoding (RAW_IMU / SCALED_IMU) -------------------------------------


def test_raw_imu_decoded_to_si_units():
    # zacc = -1000 mG = -1 G = -9.80665 m/s^2 ; xgyro=500 mrad/s = 0.5 rad/s
    rx, _ = _receiver([_raw_imu(xacc=0, yacc=0, zacc=-1000, xgyro=500, time_usec=2_000_000)])
    msgs = rx.poll()
    assert len(msgs) == 1
    sample = msgs[0]
    assert isinstance(sample, ImuSample)
    assert sample.accel_z == pytest.approx(-9.80665, abs=1e-5)
    assert sample.accel_x == pytest.approx(0.0)
    assert sample.gyro_x == pytest.approx(0.5)
    assert sample.t_sec == pytest.approx(2.0)
    assert sample.source == "autopilot"


def test_scaled_imu_decoded_to_si_units():
    rx, _ = _receiver([_scaled_imu(zacc=1000, xgyro=100, time_boot_ms=3000)])
    sample = rx.poll()[0]
    assert isinstance(sample, ImuSample)
    assert sample.accel_z == pytest.approx(9.80665, abs=1e-5)
    assert sample.gyro_x == pytest.approx(0.1)
    assert sample.t_sec == pytest.approx(3.0)  # time_boot_ms / 1000


# -- mixed stream + irrelevant messages --------------------------------------


def test_poll_skips_irrelevant_messages():
    heartbeat = SimpleNamespace(get_type=lambda: "HEARTBEAT")
    rx, _ = _receiver([heartbeat, _raw_imu(), heartbeat])
    msgs = rx.poll()
    # Only the IMU sample survives.
    assert len(msgs) == 1
    assert isinstance(msgs[0], ImuSample)


def test_poll_stops_at_none_and_respects_limit():
    msgs_in = [_global_position(), _raw_imu(), _scaled_imu(), _attitude()]
    rx, _ = _receiver(msgs_in)
    out = rx.poll(limit=2)
    assert len(out) == 2  # only drained 2


def test_recv_returns_single_decoded_message_then_none():
    rx, _ = _receiver([_global_position()])
    first = rx.recv()
    assert isinstance(first, NavigationState)
    assert rx.recv() is None  # queue drained


def test_received_count_tracks_decoded_messages():
    rx, _ = _receiver([_global_position(), _attitude(), _raw_imu()])
    rx.poll()
    assert rx.received_count == 3


def test_message_type_fallback_to_underscore_type():
    # A message exposing _type instead of get_type() is still decoded.
    msg = SimpleNamespace(
        _type="GLOBAL_POSITION_INT",
        lat=int(round(41.0 * 1e7)), lon=int(round(29.0 * 1e7)),
        alt=150000, vx=0, vy=0, vz=0, hdg=9000, time_boot_ms=0,
    )
    rx, _ = _receiver([msg])
    state = rx.poll()[0]
    assert isinstance(state, NavigationState)
    assert state.lat == pytest.approx(41.0)


# -- pymavlink lazy/mock path ------------------------------------------------


def test_connect_uses_pymavlink_mavutil_when_no_factory():
    conn = _FakeConn([_global_position()])
    fake_mavutil = ModuleType("pymavlink.mavutil")
    fake_mavutil.mavlink_connection = mock.MagicMock(return_value=conn)
    fake_pymavlink = ModuleType("pymavlink")
    fake_pymavlink.mavutil = fake_mavutil

    with mock.patch.dict(
        sys.modules,
        {"pymavlink": fake_pymavlink, "pymavlink.mavutil": fake_mavutil},
    ):
        cfg = ConnectionConfig(device="udp:127.0.0.1:14550")
        rx = MAVLinkTelemetryReceiver(config=cfg).connect()
        assert rx.is_connected
        fake_mavutil.mavlink_connection.assert_called_once()
        _, kwargs = fake_mavutil.mavlink_connection.call_args
        assert kwargs["baud"] == cfg.baud
        assert isinstance(rx.poll()[0], NavigationState)


def test_connect_raises_helpful_error_when_pymavlink_missing():
    with mock.patch.dict(sys.modules, {"pymavlink": None}):
        rx = MAVLinkTelemetryReceiver()
        with pytest.raises(RuntimeError, match="pymavlink"):
            rx.connect()
