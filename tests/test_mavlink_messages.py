"""Tests for the GPS_INPUT message builder (no pymavlink required)."""

from vns.communication.messages import AutopilotCommand, LocalizerEstimate
from vns.localization.fusion.measurements import FusedNavigationState
from vns.communication.mavlink_messages import (
    GPS_INPUT_IGNORE_FLAG_ALT,
    GPS_INPUT_IGNORE_FLAG_HORIZONTAL_ACCURACY,
    GPS_INPUT_IGNORE_FLAG_VEL_HORIZ,
    GPS_INPUT_IGNORE_FLAG_VEL_VERT,
    GPS_FIX_TYPE_3D_FIX,
    GPS_FIX_TYPE_NO_FIX,
    build_gps_input,
    compute_ignore_flags,
    status_to_fix_type,
)


def _command(status: str = "accepted", error_m: float | None = 12.0) -> AutopilotCommand:
    estimate = LocalizerEstimate(
        t_sec=1.5,
        lat=41.1,
        lon=29.2,
        error_m=error_m,
        confidence=0.08,
        status=status,
    )
    return AutopilotCommand.gps_injection(estimate)


# -- status -> fix type ------------------------------------------------------


def test_status_accepted_is_3d_fix():
    assert status_to_fix_type("accepted") == GPS_FIX_TYPE_3D_FIX


def test_status_held_is_3d_fix():
    assert status_to_fix_type("held") == GPS_FIX_TYPE_3D_FIX


def test_status_lost_is_no_fix():
    assert status_to_fix_type("lost") == GPS_FIX_TYPE_NO_FIX


def test_status_none_or_unknown_is_no_fix():
    assert status_to_fix_type(None) == GPS_FIX_TYPE_NO_FIX
    assert status_to_fix_type("unknown") == GPS_FIX_TYPE_NO_FIX


# -- packet shape / values ---------------------------------------------------


def test_build_gps_input_shape_and_scaling():
    packet = build_gps_input(_command())

    # Field names match the MAVLink GPS_INPUT message.
    expected_keys = {
        "time_usec", "gps_id", "ignore_flags", "time_week_ms", "time_week",
        "fix_type", "lat", "lon", "alt", "hdop", "vdop", "vn", "ve", "vd",
        "speed_accuracy", "horiz_accuracy", "vert_accuracy",
        "satellites_visible", "yaw",
    }
    assert set(packet) == expected_keys

    # Lat/lon are encoded as degE7 integers.
    assert packet["lat"] == round(41.1 * 1e7)
    assert packet["lon"] == round(29.2 * 1e7)
    assert isinstance(packet["lat"], int)
    assert isinstance(packet["lon"], int)

    # Time is converted from seconds to microseconds.
    assert packet["time_usec"] == 1_500_000

    # accepted -> 3D fix.
    assert packet["fix_type"] == GPS_FIX_TYPE_3D_FIX

    # error_m supplied -> horizontal accuracy carried, accuracy bit NOT set.
    assert packet["horiz_accuracy"] == 12.0
    assert not (packet["ignore_flags"] & GPS_INPUT_IGNORE_FLAG_HORIZONTAL_ACCURACY)


def test_command_only_sets_alt_and_velocity_ignore_bits():
    # AutopilotCommand alone has no alt/velocity; those bits must be set.
    packet = build_gps_input(_command())
    flags = packet["ignore_flags"]
    assert flags & GPS_INPUT_IGNORE_FLAG_ALT
    assert flags & GPS_INPUT_IGNORE_FLAG_VEL_HORIZ
    assert flags & GPS_INPUT_IGNORE_FLAG_VEL_VERT


def test_none_altitude_sets_alt_ignore_bit():
    fused = FusedNavigationState(
        timestamp_s=1.5,
        lat=41.1,
        lon=29.2,
        alt_m=None,  # explicitly no altitude
        velocity_north_ms=10.0,
        velocity_east_ms=3.0,
        velocity_down_ms=-0.2,
        heading_deg=90.0,
        status="accepted",
    )
    packet = build_gps_input(_command(), fused)
    assert packet["ignore_flags"] & GPS_INPUT_IGNORE_FLAG_ALT
    # Velocity present -> velocity bits cleared.
    assert not (packet["ignore_flags"] & GPS_INPUT_IGNORE_FLAG_VEL_HORIZ)
    assert not (packet["ignore_flags"] & GPS_INPUT_IGNORE_FLAG_VEL_VERT)


def test_fused_state_supplies_alt_velocity_heading():
    fused = FusedNavigationState(
        timestamp_s=1.5,
        lat=41.1,
        lon=29.2,
        alt_m=150.0,
        velocity_north_ms=10.0,
        velocity_east_ms=3.0,
        velocity_down_ms=-0.2,
        heading_deg=90.0,
        uncertainty_m=8.0,
        status="accepted",
    )
    packet = build_gps_input(_command(error_m=None), fused)

    # Altitude sourced from fused state, alt bit cleared.
    assert packet["alt"] == 150.0
    assert not (packet["ignore_flags"] & GPS_INPUT_IGNORE_FLAG_ALT)

    # Velocity sourced from fused state.
    assert packet["vn"] == 10.0
    assert packet["ve"] == 3.0
    assert packet["vd"] == -0.2

    # Heading 90 deg -> 9000 centidegrees.
    assert packet["yaw"] == 9000

    # error_m was None on the command, so accuracy falls back to fused
    # uncertainty -> accuracy bit cleared and value carried.
    assert packet["horiz_accuracy"] == 8.0
    assert not (packet["ignore_flags"] & GPS_INPUT_IGNORE_FLAG_HORIZONTAL_ACCURACY)


def test_zero_heading_maps_to_36000_not_unavailable():
    fused = FusedNavigationState(
        timestamp_s=1.5, lat=41.1, lon=29.2, heading_deg=0.0, status="accepted",
    )
    packet = build_gps_input(_command(), fused)
    # 0 deg north must map to 36000 cdeg, not 0 (which means "unavailable").
    assert packet["yaw"] == 36000


def test_no_fused_state_yaw_unavailable():
    packet = build_gps_input(_command())
    assert packet["yaw"] == 0


# -- compute_ignore_flags direct --------------------------------------------


def test_compute_ignore_flags_all_present_clears_optional_bits():
    flags = compute_ignore_flags(
        has_alt=True,
        has_horizontal_velocity=True,
        has_vertical_velocity=True,
        has_horizontal_accuracy=True,
        has_vertical_accuracy=True,
    )
    assert flags == 0


def test_compute_ignore_flags_speed_accuracy_when_no_velocity():
    flags = compute_ignore_flags(
        has_alt=True,
        has_horizontal_velocity=False,
        has_vertical_velocity=False,
        has_horizontal_accuracy=True,
        has_vertical_accuracy=True,
    )
    # SPEED_ACCURACY (32) is set when there is no velocity at all.
    assert flags & 32
