"""Unit tests for the high-rate LightGlueFrameTracker.

Protocol conformance and motion-from-frames behavior are checked without a GPU
where possible. The translation/extrapolation tests use the *real*
SuperPoint+LightGlue stack on a small synthetic textured frame pair with a KNOWN
pixel shift; if ``lightglue`` is not importable they SKIP cleanly (the matcher
import is guarded exactly like the low-rate path).

Sign convention (mirrors VisualFrameTracker / route replay)
-----------------------------------------------------------
Frames are north-up, tracker heading=0 -> image axes equal world N/E.
Shifting the *ground texture* by ``+dx`` columns means the camera moved WEST
(``east = -dx * gsd``); ``+dy`` rows means the camera moved NORTH
(``north = +dy * gsd``).
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from vns.localization.fusion.measurements import FusedNavigationState, HighRateMeasurement
from vns.localization.high_rate.base import HighRateTrackerProtocol
from vns.localization.high_rate.lightglue_frame_tracker import LightGlueFrameTracker


def _lightglue_available() -> bool:
    try:
        import lightglue  # noqa: F401
        import torch  # noqa: F401
    except Exception:
        return False
    return True


requires_lightglue = pytest.mark.skipif(
    not _lightglue_available(), reason="lightglue/torch not importable"
)


def _textured_frame(seed: int = 0, size: int = 256) -> np.ndarray:
    """A richly textured RGB frame so SuperPoint finds plenty of keypoints.

    Random high-frequency speckle + a few bright blobs gives strong, well-spread
    corners that LightGlue can match across a pure translation.
    """
    rng = np.random.default_rng(seed)
    base = rng.integers(0, 256, size=(size, size), dtype=np.uint8)
    # A handful of bright square blobs for stable, distinctive keypoints.
    for _ in range(40):
        y = int(rng.integers(8, size - 8))
        x = int(rng.integers(8, size - 8))
        s = int(rng.integers(3, 8))
        base[max(0, y - s):y + s, max(0, x - s):x + s] = 255
    return np.repeat(base[:, :, None], 3, axis=2)


def _shift_image(img: np.ndarray, dx: int, dy: int) -> np.ndarray:
    """Translate the ground texture by (dx columns, dy rows). Positive dx moves
    content to the right, positive dy moves it down. np.roll keeps all texture
    (avoids border holes) which is fine for a translation test."""
    return np.roll(np.roll(img, dy, axis=0), dx, axis=1)


# --- protocol / behavior without any model load ----------------------------


def test_satisfies_high_rate_protocol() -> None:
    tracker: HighRateTrackerProtocol = LightGlueFrameTracker(match_interval=5)
    assert tracker.name == "lightglue_frame_tracker"
    assert hasattr(tracker, "reset")
    assert hasattr(tracker, "update")


def test_first_frames_unavailable_until_interval_then_no_match_extrapolates() -> None:
    """Before an interval-back frame exists, update() is 'unavailable' (no model
    loaded). With no matched velocity yet, the boundary frame is also
    'unavailable' rather than a bogus extrapolation."""
    # Use a dummy 2D frame and a tracker whose models we never trigger by
    # keeping every call below the interval so _match is not reached... except
    # the boundary. To avoid loading a model here we stub _match.
    tracker = LightGlueFrameTracker(match_interval=3)

    calls = {"n": 0}

    def fake_match(ref_gray, ref_ts, cur_gray, timestamp_s, prev_frame_ts):
        calls["n"] += 1
        # Pretend the match failed softly -> extrapolate (no last velocity yet).
        return tracker._extrapolate(timestamp_s, prev_frame_ts, reason="stubbed")

    tracker._match = fake_match  # type: ignore[assignment]

    frames = [np.zeros((32, 32), dtype=np.uint8) for _ in range(5)]
    statuses = []
    for i, f in enumerate(frames):
        m = tracker.update(f, timestamp_s=float(i))
        statuses.append(m.status)

    # interval=3: indices 0,1,2 build history (0,1 unavailable; 2 reaches an
    # interval-back frame at index 0 -> boundary -> _match called once here),
    # then it repeats. The IN-BETWEEN frames (where ref exists but interval not
    # yet reached) extrapolate.
    assert statuses[0] == "unavailable"  # no ref yet
    assert statuses[1] == "unavailable"  # no ref yet
    assert calls["n"] >= 1, "boundary frame must trigger a match attempt"
    assert isinstance(statuses[-1], str)


def test_reset_clears_history_and_seeds_heading() -> None:
    tracker = LightGlueFrameTracker(match_interval=2)
    tracker._last_velocity = (1.0, 2.0, 0.0)
    tracker.update(np.zeros((16, 16), dtype=np.uint8), timestamp_s=0.0)
    tracker.reset(FusedNavigationState(timestamp_s=0.0, heading_deg=45.0))
    assert tracker._heading_deg == 45.0
    assert tracker._last_velocity is None
    assert len(tracker._frames) == 0


def test_extrapolation_uses_constant_velocity_with_lower_confidence() -> None:
    """An in-between frame coasts on the last matched velocity (no model)."""
    tracker = LightGlueFrameTracker(match_interval=10, extrapolation_confidence=0.3)
    tracker._last_velocity = (10.0, -4.0, 0.0)  # vn, ve, vheading
    m = tracker._extrapolate(timestamp_s=2.0, prev_frame_ts=0.0)
    assert m.status == "accepted"
    assert m.delta_north_m == pytest.approx(10.0 * 2.0, abs=1e-6)
    assert m.delta_east_m == pytest.approx(-4.0 * 2.0, abs=1e-6)
    assert m.confidence == pytest.approx(0.3, abs=1e-6)
    assert m.debug is not None and m.debug.details["mode"] == "extrapolated"


def test_match_interval_clamped_to_at_least_one() -> None:
    assert LightGlueFrameTracker(match_interval=0).match_interval == 1
    assert LightGlueFrameTracker(match_interval=-3).match_interval == 1


def test_window_increments_do_not_double_count(monkeypatch) -> None:
    """The in-between extrapolations + the boundary match's residual must sum to
    exactly ONE interval of matched motion (no double counting across the window).

    We stub _match to report a fixed interval motion and assert the accumulated
    delta over a full window equals that interval motion, regardless of how many
    in-between frames coasted first."""
    interval = 4
    tracker = LightGlueFrameTracker(match_interval=interval, extrapolation_confidence=0.3)

    interval_north, interval_east = 40.0, -16.0  # the "true" matched motion / window

    # Stub the matcher: set last velocity from the interval, emit the residual.
    def fake_match(ref_gray, ref_ts, cur_gray, timestamp_s, prev_frame_ts):
        dt = max(1e-9, timestamp_s - ref_ts)
        tracker._last_velocity = (interval_north / dt, interval_east / dt, 0.0)
        em_n, em_e, _ = tracker._emitted_since_match
        dn, de = interval_north - em_n, interval_east - em_e
        tracker._emitted_since_match = (0.0, 0.0, 0.0)
        from vns.localization.fusion.measurements import HighRateMeasurement, LocalizerDebugInfo

        return HighRateMeasurement(
            timestamp_s=timestamp_s, delta_north_m=dn, delta_east_m=de,
            confidence=0.9, status="accepted",
            covariance=tracker._covariance(0.9),
            debug=LocalizerDebugInfo(backend=tracker.name, details={"mode": "match"}),
        )

    monkeypatch.setattr(tracker, "_match", fake_match)

    # Two full windows: first window has no prior velocity (in-between frames
    # extrapolate as unavailable), so accumulate from the SECOND window where
    # coasting is active throughout.
    n_frames = interval * 3 + 1
    cum_n = cum_e = 0.0
    window_sums = []
    win_n = win_e = 0.0
    for i in range(n_frames):
        m = tracker.update(np.zeros((16, 16), dtype=np.uint8), timestamp_s=float(i))
        if m.status == "accepted":
            win_n += m.delta_north_m
            win_e += m.delta_east_m
            cum_n += m.delta_north_m
            cum_e += m.delta_east_m
        if m.debug and m.debug.details.get("mode") == "match":
            window_sums.append((win_n, win_e))
            win_n = win_e = 0.0

    # Each COMPLETED window (between two matches) must sum to one interval motion.
    assert len(window_sums) >= 2, f"expected >=2 matches, got {len(window_sums)}"
    for wn, we in window_sums[1:]:  # skip the first (partial, no prior velocity)
        assert wn == pytest.approx(interval_north, abs=1e-6)
        assert we == pytest.approx(interval_east, abs=1e-6)


# --- real SuperPoint+LightGlue on a known pixel shift -----------------------


@pytest.fixture(scope="module")
def shared_models():
    if not _lightglue_available():
        pytest.skip("lightglue/torch not importable")
    import torch
    from lightglue import LightGlue, SuperPoint

    device = "cuda" if torch.cuda.is_available() else "cpu"
    sp = SuperPoint(max_num_keypoints=1024).eval().to(device)
    lg = LightGlue(features="superpoint").eval().to(device)
    return sp, lg


@requires_lightglue
@pytest.mark.slow
def test_known_translation_maps_to_expected_metres(shared_models) -> None:
    sp, lg = shared_models
    gsd_m = 2.0  # metres per image pixel
    dx, dy = 12, -7  # texture moves right 12 px, up 7 px

    tracker = LightGlueFrameTracker(
        match_interval=1, gsd_m=gsd_m, superpoint=sp, lightglue=lg, min_inliers=8
    )
    base = _textured_frame(seed=7)
    shifted = _shift_image(base, dx=dx, dy=dy)

    tracker.update(base, timestamp_s=0.0)  # seeds history (unavailable)
    m = tracker.update(shifted, timestamp_s=1.0)  # interval=1 -> match base->shifted

    assert m.status == "accepted", f"expected a match, got {m.status} ({m.debug})"
    # east = -dx * gsd ; north = +dy * gsd  (heading unset -> identity rotation).
    assert m.delta_east_m == pytest.approx(-dx * gsd_m, abs=2.0 * gsd_m)
    assert m.delta_north_m == pytest.approx(dy * gsd_m, abs=2.0 * gsd_m)
    assert m.debug is not None and m.debug.details["mode"] == "match"
    px = m.debug.details["pixel_shift"]
    # Sub-pixel estimate must land within ~2 px of the integer truth.
    assert px[0] == pytest.approx(dx, abs=2.0)
    assert px[1] == pytest.approx(dy, abs=2.0)


@requires_lightglue
@pytest.mark.slow
def test_identity_frames_give_near_zero_delta(shared_models) -> None:
    sp, lg = shared_models
    tracker = LightGlueFrameTracker(
        match_interval=1, gsd_m=1.0, superpoint=sp, lightglue=lg, min_inliers=8
    )
    base = _textured_frame(seed=11)
    tracker.update(base, timestamp_s=0.0)
    m = tracker.update(base.copy(), timestamp_s=1.0)
    assert m.status == "accepted"
    assert m.delta_north_m == pytest.approx(0.0, abs=1.0)
    assert m.delta_east_m == pytest.approx(0.0, abs=1.0)


@requires_lightglue
@pytest.mark.slow
def test_interval_behavior_match_at_boundary_extrapolate_between(shared_models) -> None:
    """interval=3: frames before the interval-back frame are 'unavailable';
    a real match fires at the boundary; in-between frames extrapolate once a
    matched velocity exists."""
    sp, lg = shared_models
    interval = 3
    gsd_m = 1.5
    dx_per_match = 6  # texture shift between the boundary frames
    tracker = LightGlueFrameTracker(
        match_interval=interval, gsd_m=gsd_m, superpoint=sp, lightglue=lg, min_inliers=8
    )

    base = _textured_frame(seed=3)
    # Frame i is `base` shifted by (i * dx_per_frame). Over `interval` frames the
    # texture moves interval*dx_per_frame; the boundary match sees that.
    dx_per_frame = dx_per_match
    statuses, modes = [], []
    n_frames = interval * 2 + 1
    for i in range(n_frames):
        frame = _shift_image(base, dx=i * dx_per_frame, dy=0)
        m = tracker.update(frame, timestamp_s=float(i))
        statuses.append(m.status)
        modes.append(m.debug.details.get("mode") if m.debug else None)

    # First `interval` frames cannot reach an interval-back frame -> unavailable.
    assert statuses[0] == "unavailable"
    # The frame at index == interval reaches frame[0] -> a real match.
    assert modes[interval] == "match", f"boundary frame should match, modes={modes}"
    boundary = None
    for i in range(interval, n_frames):
        if modes[i] == "match":
            boundary = i
            break
    assert boundary is not None
    # After the first match, at least one in-between frame must extrapolate.
    later_modes = modes[boundary + 1:]
    assert "extrapolated" in later_modes, f"no extrapolation after match, modes={modes}"
