"""Build MAVLink ``GPS_INPUT`` payloads from VNS boundary objects.

This module is deliberately free of any hard dependency on ``pymavlink``: it
produces plain Python dicts whose keys match the MAVLink ``GPS_INPUT`` message
field names. The :mod:`vns.communication.autopilot_adapter` module is then
responsible for marshalling such a dict onto a live MAVLink connection.

Field reference (MAVLink common message set, ``GPS_INPUT`` #232):
    https://mavlink.io/en/messages/common.html#GPS_INPUT

The ``ignore_flags`` field is a bitmask of ``GPS_INPUT_IGNORE_FLAG_*`` values.
A set bit tells the autopilot to ignore the corresponding field in the packet.
We mirror those constant values here so the module imports without pymavlink.
"""

from __future__ import annotations

from typing import Any

from .messages import AutopilotCommand
from ..localization.fusion.measurements import FusedNavigationState

# ---------------------------------------------------------------------------
# GPS_INPUT_IGNORE_FLAGS bitmask (GPS_INPUT_IGNORE_FLAGS enum).
# Values copied from the MAVLink common message set so this module does not
# need pymavlink imported at module load time.
# ---------------------------------------------------------------------------
GPS_INPUT_IGNORE_FLAG_ALT = 1  # bit 0
GPS_INPUT_IGNORE_FLAG_HDOP = 2  # bit 1
GPS_INPUT_IGNORE_FLAG_VDOP = 4  # bit 2
GPS_INPUT_IGNORE_FLAG_VEL_HORIZ = 8  # bit 3
GPS_INPUT_IGNORE_FLAG_VEL_VERT = 16  # bit 4
GPS_INPUT_IGNORE_FLAG_SPEED_ACCURACY = 32  # bit 5
GPS_INPUT_IGNORE_FLAG_HORIZONTAL_ACCURACY = 64  # bit 6
GPS_INPUT_IGNORE_FLAG_VERTICAL_ACCURACY = 128  # bit 7

# 3D fix is the GPS_FIX_TYPE value reported when we have a verified position.
GPS_FIX_TYPE_NO_FIX = 0
GPS_FIX_TYPE_2D_FIX = 2
GPS_FIX_TYPE_3D_FIX = 3

# Default GPS satellite count to advertise to the autopilot. The VNS estimate
# is not a real GNSS fix, so this is a nominal, plausible value.
DEFAULT_SATELLITES_VISIBLE = 10

# Sentinel that callers may use for "unknown / not provided" numeric fields.
_DEFAULT_FLOAT = 0.0

# Status strings (from LocalizerEstimate / AutopilotCommand payload) that
# correspond to a usable position fix.
_FIX_STATUSES = frozenset({"accepted", "held"})


def status_to_fix_type(status: str | None) -> int:
    """Map a VNS status string to a MAVLink ``GPS_FIX_TYPE`` value.

    - ``accepted`` / ``held`` -> 3D fix (usable position).
    - ``lost`` / anything else / ``None`` -> no fix.
    """
    if status in _FIX_STATUSES:
        return GPS_FIX_TYPE_3D_FIX
    return GPS_FIX_TYPE_NO_FIX


def compute_ignore_flags(
    *,
    has_alt: bool,
    has_horizontal_velocity: bool,
    has_vertical_velocity: bool,
    has_horizontal_accuracy: bool,
    has_vertical_accuracy: bool = False,
    has_hdop: bool = True,
    has_vdop: bool = True,
) -> int:
    """Build the ``GPS_INPUT`` ignore bitmask.

    A bit is *set* when the corresponding field is NOT supplied, instructing the
    autopilot to ignore it. By default we mark altitude/velocity/accuracy as
    ignored unless explicitly available; HDOP/VDOP we always report (they are
    derived from the horizontal/vertical uncertainty).
    """
    flags = 0
    if not has_alt:
        flags |= GPS_INPUT_IGNORE_FLAG_ALT
    if not has_hdop:
        flags |= GPS_INPUT_IGNORE_FLAG_HDOP
    if not has_vdop:
        flags |= GPS_INPUT_IGNORE_FLAG_VDOP
    if not has_horizontal_velocity:
        flags |= GPS_INPUT_IGNORE_FLAG_VEL_HORIZ
    if not has_vertical_velocity:
        flags |= GPS_INPUT_IGNORE_FLAG_VEL_VERT
    # Speed accuracy is reported only when we have any velocity.
    if not (has_horizontal_velocity or has_vertical_velocity):
        flags |= GPS_INPUT_IGNORE_FLAG_SPEED_ACCURACY
    if not has_horizontal_accuracy:
        flags |= GPS_INPUT_IGNORE_FLAG_HORIZONTAL_ACCURACY
    if not has_vertical_accuracy:
        flags |= GPS_INPUT_IGNORE_FLAG_VERTICAL_ACCURACY
    return flags


def _accuracy_to_hdop(accuracy_m: float | None) -> float:
    """Convert a horizontal accuracy in metres to a nominal HDOP.

    There is no exact metres->DOP conversion (DOP is unitless geometry). We use
    a simple proportional heuristic so that worse accuracy yields a larger HDOP,
    which is what an autopilot's sanity checks expect. The raw accuracy is also
    carried verbatim in the ``horiz_accuracy`` field.
    """
    if accuracy_m is None or accuracy_m <= 0.0:
        return 1.0
    # ~1 HDOP per 5 m of horizontal error, clamped to a sane band.
    hdop = accuracy_m / 5.0
    return max(0.5, min(hdop, 99.99))


def build_gps_input(
    command: AutopilotCommand,
    fused_state: FusedNavigationState | None = None,
    *,
    gps_id: int = 0,
    time_week: int = 0,
    time_week_ms: int = 0,
    satellites_visible: int = DEFAULT_SATELLITES_VISIBLE,
    yaw_cdeg: int | None = None,
) -> dict[str, Any]:
    """Build a MAVLink ``GPS_INPUT`` packet dict from VNS boundary objects.

    Parameters
    ----------
    command:
        The :class:`AutopilotCommand` (``command_type == "gps_injection"``)
        carrying lat/lon/status/accuracy. This is the authoritative source for
        the horizontal position and the fix status.
    fused_state:
        Optional :class:`FusedNavigationState`. ``AutopilotCommand.payload`` does
        not carry altitude, velocity or heading, so when those are needed they
        are sourced here. When ``None`` (or a field is ``None``) the matching
        ``GPS_INPUT`` ignore bit is set.

    The returned dict's keys exactly match the field names of the MAVLink
    ``GPS_INPUT`` message, so it can be splatted into ``mav.gps_input_send(**d)``.
    """
    payload = command.payload
    lat = float(payload["lat"])
    lon = float(payload["lon"])
    status = payload.get("status")
    # Horizontal accuracy: prefer the command's error_m, fall back to fused
    # uncertainty if available.
    error_m = payload.get("error_m")
    if error_m is None and fused_state is not None:
        error_m = fused_state.uncertainty_m

    # Altitude / velocity / heading come exclusively from the fused state.
    alt_m = fused_state.alt_m if fused_state is not None else None
    vel_n = fused_state.velocity_north_ms if fused_state is not None else None
    vel_e = fused_state.velocity_east_ms if fused_state is not None else None
    vel_d = fused_state.velocity_down_ms if fused_state is not None else None
    heading_deg = fused_state.heading_deg if fused_state is not None else None

    has_alt = alt_m is not None
    has_horiz_vel = vel_n is not None and vel_e is not None
    has_vert_vel = vel_d is not None
    has_horiz_acc = error_m is not None

    ignore_flags = compute_ignore_flags(
        has_alt=has_alt,
        has_horizontal_velocity=has_horiz_vel,
        has_vertical_velocity=has_vert_vel,
        has_horizontal_accuracy=has_horiz_acc,
    )

    # Resolve yaw. MAVLink GPS_INPUT yaw is in centidegrees east of north;
    # 0 means "not available" and 36000 means "north". We map a known 0.0 deg
    # heading to 36000 so it is not confused with "unavailable".
    if yaw_cdeg is None:
        if heading_deg is not None:
            yaw_norm = float(heading_deg) % 360.0
            yaw_cdeg = int(round(yaw_norm * 100.0)) or 36000
        else:
            yaw_cdeg = 0

    horiz_accuracy = float(error_m) if has_horiz_acc else _DEFAULT_FLOAT
    hdop = _accuracy_to_hdop(error_m if has_horiz_acc else None)

    packet: dict[str, Any] = {
        "time_usec": int(round(float(command.t_sec) * 1_000_000)),
        "gps_id": int(gps_id),
        "ignore_flags": int(ignore_flags),
        "time_week_ms": int(time_week_ms),
        "time_week": int(time_week),
        "fix_type": int(status_to_fix_type(status)),
        "lat": int(round(lat * 1e7)),
        "lon": int(round(lon * 1e7)),
        "alt": float(alt_m) if has_alt else _DEFAULT_FLOAT,
        "hdop": float(hdop),
        "vdop": float(hdop),
        "vn": float(vel_n) if has_horiz_vel else _DEFAULT_FLOAT,
        "ve": float(vel_e) if has_horiz_vel else _DEFAULT_FLOAT,
        "vd": float(vel_d) if has_vert_vel else _DEFAULT_FLOAT,
        "speed_accuracy": _DEFAULT_FLOAT,
        "horiz_accuracy": horiz_accuracy,
        "vert_accuracy": _DEFAULT_FLOAT,
        "satellites_visible": int(satellites_visible),
        "yaw": int(yaw_cdeg),
    }
    return packet


__all__ = [
    "GPS_INPUT_IGNORE_FLAG_ALT",
    "GPS_INPUT_IGNORE_FLAG_HDOP",
    "GPS_INPUT_IGNORE_FLAG_VDOP",
    "GPS_INPUT_IGNORE_FLAG_VEL_HORIZ",
    "GPS_INPUT_IGNORE_FLAG_VEL_VERT",
    "GPS_INPUT_IGNORE_FLAG_SPEED_ACCURACY",
    "GPS_INPUT_IGNORE_FLAG_HORIZONTAL_ACCURACY",
    "GPS_INPUT_IGNORE_FLAG_VERTICAL_ACCURACY",
    "GPS_FIX_TYPE_NO_FIX",
    "GPS_FIX_TYPE_2D_FIX",
    "GPS_FIX_TYPE_3D_FIX",
    "DEFAULT_SATELLITES_VISIBLE",
    "status_to_fix_type",
    "compute_ignore_flags",
    "build_gps_input",
]
