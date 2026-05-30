import base64

import numpy as np

from vns.runtime.events import (
    PositionEstimate,
    RuntimeCandidate,
    TestFlightEvent,
    encode_frame_b64,
)


def test_runtime_event_serializes_without_backend_objects():
    event = TestFlightEvent(
        frame_index=1,
        total_frames=3,
        t_sec=0.5,
        matcher="template",
        status="accepted",
        true_position=PositionEstimate(lat=10.0, lon=20.0, alt_m=100.0, heading_deg=0.0),
        estimated_position=PositionEstimate(lat=10.001, lon=20.001),
        footprint=[{"lat": 10.0, "lon": 20.0}],
        estimated_footprint=[{"lat": 10.001, "lon": 20.001}],
        error_m=3.0,
        candidates=[RuntimeCandidate(lat=10.001, lon=20.001, distance=0.1, score=0.9)],
        matcher_debug={"type": "lightglue", "n_matches": 12},
    )

    data = event.to_dict()

    assert data["true_position"]["lat"] == 10.0
    assert data["estimated_position"]["lon"] == 20.001
    assert data["estimated_footprint"][0]["lat"] == 10.001
    assert data["candidates"][0]["score"] == 0.9
    assert data["matcher_debug"]["n_matches"] == 12


def test_encode_frame_b64_returns_image_bytes():
    frame = np.zeros((8, 8, 3), dtype=np.uint8)

    payload = encode_frame_b64(frame, image_format="PNG")

    assert base64.b64decode(payload).startswith(b"\x89PNG")
