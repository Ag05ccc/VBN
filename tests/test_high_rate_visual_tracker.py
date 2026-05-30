"""Unit tests for the high-rate VisualFrameTracker (pure synthetic patch grids).

No live vision / GPU / IMU: every test feeds pre-extracted 16x16x768 patch
grids directly to ``update(frame=grid)``.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from vns.localization.fusion.measurements import FusedNavigationState, HighRateMeasurement
from vns.localization.high_rate.base import HighRateTrackerProtocol
from vns.localization.high_rate.visual_frame_tracker import VisualFrameTracker

GRID = 16
DIM = 768


def _random_grid(seed: int = 0) -> np.ndarray:
    """A 16x16x768 grid of L2-normalized patch vectors (like the extractor)."""
    rng = np.random.default_rng(seed)
    g = rng.standard_normal((GRID, GRID, DIM)).astype(np.float32)
    norms = np.linalg.norm(g, axis=2, keepdims=True)
    norms[norms == 0] = 1.0
    return g / norms


def _shift_grid(base: np.ndarray, drow: int, dcol: int) -> np.ndarray:
    """Produce a grid where shifted[r,c] = base[r-drow, c-dcol] (wrap-free roll).

    Uses np.roll so every patch is preserved (a clean uniform translation).
    """
    return np.roll(np.roll(base, drow, axis=0), dcol, axis=1)


def test_satisfies_high_rate_protocol() -> None:
    tracker: HighRateTrackerProtocol = VisualFrameTracker()
    assert tracker.name == "visual_frame_tracker"
    assert hasattr(tracker, "reset")
    assert hasattr(tracker, "update")


def test_first_frame_is_unavailable_then_initializes_history() -> None:
    tracker = VisualFrameTracker()
    base = _random_grid(1)
    m = tracker.update(base, timestamp_s=0.0)
    assert isinstance(m, HighRateMeasurement)
    assert m.status == "unavailable"
    assert not m.accepted
    assert m.timestamp_s == 0.0


def test_identity_frame_gives_zero_delta() -> None:
    tracker = VisualFrameTracker()
    base = _random_grid(2)
    tracker.update(base, timestamp_s=0.0)
    m = tracker.update(base.copy(), timestamp_s=0.1)

    assert m.accepted
    assert m.status == "accepted"
    assert m.delta_north_m == pytest.approx(0.0, abs=1e-6)
    assert m.delta_east_m == pytest.approx(0.0, abs=1e-6)
    assert m.delta_heading_deg == pytest.approx(0.0, abs=1e-6)
    # Identity -> mean cosine ~1.0 -> high confidence.
    assert m.confidence > 0.9


def test_uniform_column_shift_maps_to_east_delta() -> None:
    # heading defaults to None -> image x-axis is east, y-axis is north.
    tracker = VisualFrameTracker(gsd_m=1.0)  # patch_px defaults to 14
    base = _random_grid(3)
    tracker.update(base, timestamp_s=0.0)

    dcol = 2
    shifted = _shift_grid(base, drow=0, dcol=dcol)
    m = tracker.update(shifted, timestamp_s=0.1)

    assert m.accepted
    metres_per_patch = 14 * 1.0
    # Texture moved +dcol patches right -> camera moved left (west) -> -east.
    assert m.delta_east_m == pytest.approx(-dcol * metres_per_patch, abs=1e-6)
    assert m.delta_north_m == pytest.approx(0.0, abs=1e-6)
    assert m.debug is not None
    assert m.debug.details["patch_shift"] == (0, dcol)


def test_uniform_row_shift_maps_to_north_delta() -> None:
    tracker = VisualFrameTracker(gsd_m=1.0)
    base = _random_grid(4)
    tracker.update(base, timestamp_s=0.0)

    drow = 3
    shifted = _shift_grid(base, drow=drow, dcol=0)
    m = tracker.update(shifted, timestamp_s=0.1)

    assert m.accepted
    metres_per_patch = 14 * 1.0
    # +drow (image +row points "down" in the nadir BEV) -> camera moved toward
    # grid-NORTH on the ground -> +north. (North-sign fix: previously asserted
    # -drow, which encoded the verified North-axis sign inversion.)
    assert m.delta_north_m == pytest.approx(drow * metres_per_patch, abs=1e-6)
    assert m.delta_east_m == pytest.approx(0.0, abs=1e-6)
    assert m.debug.details["patch_shift"] == (drow, 0)


def test_velocity_is_delta_over_dt() -> None:
    tracker = VisualFrameTracker(gsd_m=1.0)
    base = _random_grid(5)
    tracker.update(base, timestamp_s=0.0)
    shifted = _shift_grid(base, drow=0, dcol=1)
    m = tracker.update(shifted, timestamp_s=0.5)  # dt = 0.5 s

    assert m.accepted
    assert m.velocity_east_ms == pytest.approx(m.delta_east_m / 0.5, abs=1e-6)
    assert m.velocity_north_ms == pytest.approx(m.delta_north_m / 0.5, abs=1e-6)


def test_heading_rotates_image_delta_into_ned() -> None:
    # Heading 90 deg: body +x (image east) points to world east-as-south etc.
    tracker = VisualFrameTracker(gsd_m=1.0)
    seed = FusedNavigationState(timestamp_s=0.0, heading_deg=90.0)
    tracker.reset(seed)
    base = _random_grid(6)
    tracker.update(base, timestamp_s=0.0, prior_state=seed)

    # Pure column shift -> pure image-east displacement before rotation.
    shifted = _shift_grid(base, drow=0, dcol=1)
    m = tracker.update(shifted, timestamp_s=0.1, prior_state=seed)

    metres_per_patch = 14 * 1.0
    east_img = -1 * metres_per_patch  # -dcol
    # rotation by +90: north = -east_img, east = +0 (since north_img=0).
    assert m.delta_north_m == pytest.approx(0.0 * math.cos(math.radians(90)) - east_img * math.sin(math.radians(90)), abs=1e-6)
    assert m.delta_east_m == pytest.approx(0.0 * math.sin(math.radians(90)) + east_img * math.cos(math.radians(90)), abs=1e-6)


def test_covariance_is_3x3_and_tightens_with_confidence() -> None:
    tracker = VisualFrameTracker()
    base = _random_grid(7)

    # High-confidence (identity) frame.
    tracker.update(base, timestamp_s=0.0)
    high = tracker.update(base.copy(), timestamp_s=0.1)
    cov_high = high.covariance
    assert cov_high is not None
    assert len(cov_high) == 3 and all(len(r) == 3 for r in cov_high)

    # A noisy unrelated frame -> lower confidence -> looser covariance.
    tracker.reset()
    tracker.update(_random_grid(8), timestamp_s=0.0)
    low = tracker.update(_random_grid(9), timestamp_s=0.1)
    cov_low = low.covariance
    assert cov_low is not None

    # Higher confidence => smaller (tighter) position variance.
    assert high.confidence >= low.confidence
    assert cov_high[0][0] <= cov_low[0][0]
    # Off-diagonals are zero (isotropic position).
    assert cov_high[0][1] == 0.0 and cov_high[1][0] == 0.0


def test_confidence_scoring_bounds() -> None:
    tracker = VisualFrameTracker()
    base = _random_grid(10)
    tracker.update(base, timestamp_s=0.0)
    m = tracker.update(base.copy(), timestamp_s=0.1)
    assert 0.0 <= m.confidence <= 1.0


def test_low_confidence_frame_is_held_not_accepted() -> None:
    # Force a high min_confidence so any real correlation is "held".
    tracker = VisualFrameTracker(min_confidence=1.5)
    base = _random_grid(11)
    tracker.update(base, timestamp_s=0.0)
    m = tracker.update(_random_grid(12), timestamp_s=0.1)
    assert m.status == "held_low_confidence"
    assert not m.accepted
    assert m.confidence == 0.0


def test_reset_clears_history_so_next_frame_initializes() -> None:
    tracker = VisualFrameTracker()
    base = _random_grid(13)
    tracker.update(base, timestamp_s=0.0)
    tracker.update(base.copy(), timestamp_s=0.1)  # would be accepted

    tracker.reset()
    m = tracker.update(base.copy(), timestamp_s=0.2)
    assert m.status == "unavailable"  # history dropped -> re-initializing


def test_reset_seeds_heading_from_state() -> None:
    tracker = VisualFrameTracker()
    tracker.reset(FusedNavigationState(timestamp_s=0.0, heading_deg=45.0))
    assert tracker._heading_deg == 45.0


def test_extractor_is_used_when_frame_is_not_a_grid() -> None:
    class FakeExtractor:
        embed_dim = DIM
        patch_size = 14

        def __init__(self) -> None:
            self.calls = 0
            self._grid = _random_grid(14)

        def extract_patches(self, image):
            self.calls += 1
            return self._grid

    ext = FakeExtractor()
    tracker = VisualFrameTracker(ext)
    # Pass a non-array "image" object; the extractor should be invoked.
    tracker.update(object(), timestamp_s=0.0)
    m = tracker.update(object(), timestamp_s=0.1)
    assert ext.calls == 2
    assert m.accepted  # same grid both times -> identity -> accepted
