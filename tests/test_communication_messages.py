from types import SimpleNamespace

from vns.communication.messages import (
    AutopilotCommand,
    CameraFrameRequest,
    LocalizerEstimate,
    NavigationState,
)


def test_navigation_state_from_sim_state():
    state = SimpleNamespace(
        t_sec=1.0,
        lat=41.0,
        lon=29.0,
        alt_m=150.0,
        heading_deg=90.0,
        pitch_deg=2.0,
        roll_deg=-1.0,
        vel_north_ms=10.0,
        vel_east_ms=3.0,
        vel_down_ms=-0.2,
    )

    message = NavigationState.from_sim_state(state)

    assert message.lat == 41.0
    assert message.source == "simulation"
    assert message.as_dict()["heading_deg"] == 90.0


def test_camera_frame_request_is_json_ready_mapping():
    state = NavigationState(t_sec=1, lat=1, lon=2, alt_m=3, heading_deg=4)
    request = CameraFrameRequest(state=state, fov_deg=60.0)

    data = request.as_dict()

    assert data["state"]["lat"] == 1
    assert data["fov_deg"] == 60.0


def test_localizer_estimate_and_gps_injection_command():
    estimate = LocalizerEstimate.from_match_record({
        "t_sec": 1.5,
        "est_lat": 41.1,
        "est_lon": 29.2,
        "error_m": 12.0,
        "distance": 0.08,
        "status": "accepted",
    })

    command = AutopilotCommand.gps_injection(estimate)

    assert estimate.confidence == 0.08
    assert command.command_type == "gps_injection"
    assert command.payload["lat"] == 41.1
    assert command.payload["status"] == "accepted"
