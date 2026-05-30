"""Telemetry receiver: ingest autopilot telemetry from MAVLink.

This is the isolated RECEIVE layer for milestone M4 and the mirror image of
:mod:`vns.communication.autopilot_adapter` (the SEND layer). Where the adapter
*injects* VNS fixes into the autopilot as ``GPS_INPUT``, this module *reads*
the autopilot's own telemetry stream and decodes it into the canonical VNS
boundary objects:

* :class:`~vns.communication.messages.NavigationState` -- the 6-DOF pose,
  assembled from the latest ``GLOBAL_POSITION_INT`` (position/velocity/heading)
  and ``ATTITUDE`` (roll/pitch/yaw) messages.
* :class:`~vns.communication.messages.ImuSample` -- a single inertial sample
  decoded from ``RAW_IMU`` / ``SCALED_IMU``.

The decoded objects are intended to be handed to a
:class:`~vns.communication.telemetry_router.TelemetryRouter`, which fans them
out to the deferred consumers (M6 realistic-camera pose, M2 high_rate INS, and
fusion). This module does not know about those consumers -- it only produces
boundary objects.

Design notes
------------
* ``pymavlink`` is a *deferred* dependency, imported lazily inside
  :meth:`MAVLinkTelemetryReceiver.connect` exactly like the SEND layer. The
  module imports cleanly without pymavlink, and unit tests mock the connection.
* :class:`ConnectionConfig` is reused verbatim from
  :mod:`vns.communication.autopilot_adapter` so a single config object can drive
  both directions of the link.
* The receiver is *stateful for pose assembly*: a ``NavigationState`` needs both
  attitude and global position. We cache the latest of each and synthesize a
  pose whenever new data arrives, using the freshest available counterpart.
"""

from __future__ import annotations

import math
from typing import Any, Callable

from .autopilot_adapter import ConnectionConfig
from .messages import ImuSample, NavigationState

# MAVLink scales (common message set):
# https://mavlink.io/en/messages/common.html
_DEG_E7 = 1e7  # lat/lon are int32 degrees * 1e7
_MM_PER_M = 1000.0  # alt and velocities (cm/s for GLOBAL_POSITION_INT)
_CM_PER_M = 100.0  # GLOBAL_POSITION_INT alt (mm), vx/vy/vz (cm/s), hdg (cdeg)
_CDEG_PER_DEG = 100.0  # heading hdg is centidegrees
# RAW_IMU accel is in mG (1 G = 9.80665 m/s^2, raw unit = mg = G/1000).
_STANDARD_G = 9.80665
_MILLI_G_TO_MS2 = _STANDARD_G / 1000.0
# RAW_IMU gyro is in millirad/s; SCALED_IMU likewise (mrad/s).
_MILLIRAD_TO_RAD = 1e-3


class MAVLinkTelemetryReceiver:
    """Read autopilot telemetry from a MAVLink link and decode VNS objects.

    The real transport uses ``pymavlink``; tests inject a mock connection via
    the ``connection_factory`` constructor argument (or by patching
    ``pymavlink.mavutil``). A mock connection only needs a ``recv_match`` method
    (and, for cleanup, a ``close`` method).

    Typical use::

        rx = MAVLinkTelemetryReceiver(connection_factory=...).connect()
        for msg in rx.poll(limit=50):
            ...  # msg is a NavigationState or ImuSample
        rx.close()
    """

    def __init__(
        self,
        config: ConnectionConfig | None = None,
        connection_factory: Callable[[ConnectionConfig], Any] | None = None,
        source: str = "autopilot",
    ) -> None:
        self.config = config or ConnectionConfig()
        self._connection_factory = connection_factory
        self._source = source
        self._conn: Any | None = None
        self._received_count = 0
        # Cached latest decoded components for NavigationState assembly.
        self._latest_attitude: dict[str, float] | None = None
        self._latest_global_position: dict[str, Any] | None = None

    # -- lifecycle ---------------------------------------------------------

    @property
    def is_connected(self) -> bool:
        return self._conn is not None

    @property
    def received_count(self) -> int:
        """Number of MAVLink messages successfully decoded into VNS objects."""
        return self._received_count

    def connect(self) -> "MAVLinkTelemetryReceiver":
        """Open the MAVLink connection. Idempotent: a no-op if already open.

        ``pymavlink`` is imported here (lazily) so importing this module does
        not require pymavlink to be installed.
        """
        if self._conn is not None:
            return self

        if self._connection_factory is not None:
            self._conn = self._connection_factory(self.config)
            return self

        try:
            from pymavlink import mavutil  # type: ignore import-not-found
        except ImportError as exc:  # pragma: no cover - exercised via mock path
            raise RuntimeError(
                "pymavlink is required for a live autopilot connection but is "
                "not installed. Install pymavlink or pass a connection_factory "
                "(e.g. in tests)."
            ) from exc

        self._conn = mavutil.mavlink_connection(
            self.config.device,
            baud=self.config.baud,
            source_system=self.config.source_system,
            source_component=self.config.source_component,
        )
        return self

    def close(self) -> None:
        """Close the MAVLink connection. Idempotent: a no-op if already closed."""
        conn = self._conn
        self._conn = None
        if conn is None:
            return
        close = getattr(conn, "close", None)
        if callable(close):
            close()

    # Alias mirroring AutopilotAdapter.disconnect for API symmetry.
    disconnect = close

    def __enter__(self) -> "MAVLinkTelemetryReceiver":
        return self.connect()

    def __exit__(self, *exc: object) -> None:
        self.close()

    # -- receive -----------------------------------------------------------

    def recv(self, *, blocking: bool = False, timeout: float | None = None) -> Any | None:
        """Read and decode the next relevant MAVLink message.

        Returns a :class:`NavigationState`, an :class:`ImuSample`, or ``None``
        when no relevant message is available (or the underlying link yields
        ``None``). Irrelevant message types are silently skipped and ``None`` is
        returned for that call.

        Raises
        ------
        RuntimeError
            If called while disconnected.
        """
        if self._conn is None:
            raise RuntimeError("MAVLinkTelemetryReceiver.recv called while disconnected")

        recv_match = getattr(self._conn, "recv_match", None)
        if not callable(recv_match):
            raise RuntimeError(
                "MAVLink connection has no 'recv_match' method; cannot receive."
            )

        msg = recv_match(blocking=blocking, timeout=timeout)
        if msg is None:
            return None
        return self._decode(msg)

    def poll(
        self,
        *,
        limit: int = 100,
        blocking: bool = False,
        timeout: float | None = None,
    ) -> list[Any]:
        """Drain up to ``limit`` messages, returning the decoded VNS objects.

        Each element is a :class:`NavigationState` or :class:`ImuSample`.
        Stops early when the link returns ``None`` (no more messages buffered).
        """
        out: list[Any] = []
        for _ in range(max(0, limit)):
            if self._conn is None:
                raise RuntimeError(
                    "MAVLinkTelemetryReceiver.poll called while disconnected"
                )
            recv_match = getattr(self._conn, "recv_match", None)
            if not callable(recv_match):
                raise RuntimeError(
                    "MAVLink connection has no 'recv_match' method; cannot receive."
                )
            msg = recv_match(blocking=blocking, timeout=timeout)
            if msg is None:
                break
            decoded = self._decode(msg)
            if decoded is not None:
                out.append(decoded)
        return out

    # -- decoding ----------------------------------------------------------

    def _decode(self, msg: Any) -> Any | None:
        """Dispatch a raw MAVLink message to the matching decoder."""
        msg_type = self._message_type(msg)
        if msg_type == "ATTITUDE":
            return self._decode_attitude(msg)
        if msg_type == "GLOBAL_POSITION_INT":
            return self._decode_global_position(msg)
        if msg_type in ("RAW_IMU", "SCALED_IMU", "SCALED_IMU2", "SCALED_IMU3"):
            return self._decode_imu(msg, scaled=msg_type != "RAW_IMU")
        return None

    @staticmethod
    def _message_type(msg: Any) -> str | None:
        """Best-effort extraction of a MAVLink message type name."""
        get_type = getattr(msg, "get_type", None)
        if callable(get_type):
            return get_type()
        return getattr(msg, "_type", None)

    @staticmethod
    def _time_sec(msg: Any) -> float:
        """Resolve a message timestamp in seconds.

        Prefers ``time_usec`` (us), then ``time_boot_ms`` (ms); falls back to
        0.0 when neither is present.
        """
        time_usec = getattr(msg, "time_usec", None)
        if time_usec is not None:
            return float(time_usec) / 1_000_000.0
        time_boot_ms = getattr(msg, "time_boot_ms", None)
        if time_boot_ms is not None:
            return float(time_boot_ms) / 1000.0
        return 0.0

    def _decode_attitude(self, msg: Any) -> NavigationState | None:
        """Decode ``ATTITUDE`` (radians) and assemble a pose if possible.

        ATTITUDE carries roll/pitch/yaw in radians (and *rates* in rad/s, which
        we cache but ``NavigationState`` does not currently carry). We convert to
        degrees and store as the latest attitude, then synthesize a pose using
        the freshest global position.
        """
        roll = float(getattr(msg, "roll", 0.0))
        pitch = float(getattr(msg, "pitch", 0.0))
        yaw = float(getattr(msg, "yaw", 0.0))
        self._latest_attitude = {
            "t_sec": self._time_sec(msg),
            "roll_deg": math.degrees(roll),
            "pitch_deg": math.degrees(pitch),
            "heading_deg": math.degrees(yaw) % 360.0,
        }
        self._received_count += 1
        return self._assemble_navigation_state()

    def _decode_global_position(self, msg: Any) -> NavigationState | None:
        """Decode ``GLOBAL_POSITION_INT`` and assemble a pose if possible.

        Field scales (GLOBAL_POSITION_INT):
        * ``lat``/``lon``: degrees * 1e7 (int32).
        * ``alt``: mm above MSL (int32) -> metres.
        * ``vx``/``vy``/``vz``: cm/s (int16) -> m/s (north/east/down).
        * ``hdg``: heading in centidegrees (uint16); 65535 == unknown.
        """
        lat = float(getattr(msg, "lat", 0)) / _DEG_E7
        lon = float(getattr(msg, "lon", 0)) / _DEG_E7
        alt_mm = getattr(msg, "alt", 0)
        alt_m = float(alt_mm) / _MM_PER_M
        vx = float(getattr(msg, "vx", 0)) / _CM_PER_M  # north m/s
        vy = float(getattr(msg, "vy", 0)) / _CM_PER_M  # east m/s
        vz = float(getattr(msg, "vz", 0)) / _CM_PER_M  # down m/s
        hdg_raw = getattr(msg, "hdg", 65535)
        heading_deg: float | None
        if hdg_raw is None or int(hdg_raw) == 65535:
            heading_deg = None
        else:
            heading_deg = (float(hdg_raw) / _CDEG_PER_DEG) % 360.0

        self._latest_global_position = {
            "t_sec": self._time_sec(msg),
            "lat": lat,
            "lon": lon,
            "alt_m": alt_m,
            "vel_north_ms": vx,
            "vel_east_ms": vy,
            "vel_down_ms": vz,
            "heading_deg": heading_deg,
        }
        self._received_count += 1
        return self._assemble_navigation_state()

    def _assemble_navigation_state(self) -> NavigationState | None:
        """Build a :class:`NavigationState` from cached position + attitude.

        Requires at least a global position (lat/lon/alt are mandatory for a
        pose). Attitude is layered in when available; otherwise roll/pitch
        default to 0 and heading falls back to the GPS-derived course-over-ground
        heading. Returns ``None`` if no global position has been seen yet.
        """
        gp = self._latest_global_position
        if gp is None:
            return None
        att = self._latest_attitude

        if att is not None:
            roll_deg = att["roll_deg"]
            pitch_deg = att["pitch_deg"]
            heading_deg = att["heading_deg"]
            t_sec = max(gp["t_sec"], att["t_sec"])
        else:
            roll_deg = 0.0
            pitch_deg = 0.0
            heading_deg = gp["heading_deg"] if gp["heading_deg"] is not None else 0.0
            t_sec = gp["t_sec"]

        return NavigationState(
            t_sec=t_sec,
            lat=gp["lat"],
            lon=gp["lon"],
            alt_m=gp["alt_m"],
            heading_deg=heading_deg,
            pitch_deg=pitch_deg,
            roll_deg=roll_deg,
            vel_north_ms=gp["vel_north_ms"],
            vel_east_ms=gp["vel_east_ms"],
            vel_down_ms=gp["vel_down_ms"],
            source=self._source,
        )

    def _decode_imu(self, msg: Any, *, scaled: bool) -> ImuSample:
        """Decode ``RAW_IMU`` / ``SCALED_IMU`` into an :class:`ImuSample`.

        Both message families share field names (``xacc/yacc/zacc``,
        ``xgyro/ygyro/zgyro``) and the same raw scaling in the common message
        set: accelerometer in mG, gyroscope in millirad/s. We convert to SI
        (m/s^2 and rad/s).
        """
        ax = float(getattr(msg, "xacc", 0)) * _MILLI_G_TO_MS2
        ay = float(getattr(msg, "yacc", 0)) * _MILLI_G_TO_MS2
        az = float(getattr(msg, "zacc", 0)) * _MILLI_G_TO_MS2
        gx = float(getattr(msg, "xgyro", 0)) * _MILLIRAD_TO_RAD
        gy = float(getattr(msg, "ygyro", 0)) * _MILLIRAD_TO_RAD
        gz = float(getattr(msg, "zgyro", 0)) * _MILLIRAD_TO_RAD
        self._received_count += 1
        return ImuSample(
            t_sec=self._time_sec(msg),
            accel_x=ax,
            accel_y=ay,
            accel_z=az,
            gyro_x=gx,
            gyro_y=gy,
            gyro_z=gz,
            source=self._source,
        )


__all__ = [
    "MAVLinkTelemetryReceiver",
]
