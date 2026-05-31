"""Regression guard for the high-rate render/heading frame-convention bug.

The bug (fixed 2026-05-31)
--------------------------
``CameraModel.render`` rotates the north-up mosaic crop by ``-heading`` to
simulate a heading-relative (track-up) camera image. A world displacement
therefore appears in the rendered frame ROTATED by ``-heading``. The high-rate
frame-to-frame tracker's image->NED rotation must UNDO that with ``-heading``.

The runtime (`TestFlightRunner._dead_reckon_high_rate`) originally drove the
tracker with the raw compass heading (``+heading``) — double-rotating the
displacement, so on a due-EAST leg (heading 90) the estimate moved WEST and the
fused track diverged (4 m -> 300 m+). A brief interim drove it with ``0`` (the
mistaken "frames are north-up" assumption), which read EAST motion as SOUTH.
The correct value is ``-heading`` (reduces to identity on a due-north leg).

Why the existing route-replay test missed it
---------------------------------------------
``tests/test_high_rate_route_replay.py`` flies a 45-degree DIAGONAL route and
asserts only a loose signed axis correlation (>= 0.5). A 45-degree rotation of
the true increment still yields ~0.7 correlation, comfortably above 0.5 — so the
convention error was masked. A pure-EAST (90-degree) leg, where the rotation is
a full axis swap, exposes it. This test uses exactly that.

It renders two real frames a few metres apart along a pure-EAST displacement and
drives the patch tracker once per candidate heading. (Both high-rate backends
share the same ``_image_to_ned`` convention, so the patch backend is a faithful
proxy and avoids needing the heavier SuperPoint/LightGlue weights.) Skips
cleanly if the backbone weights cannot load.
"""

from __future__ import annotations

import math

import pytest

from vns.core.geo import EARTH_RADIUS_M
from vns.localization.fusion.measurements import FusedNavigationState
from vns.localization.high_rate.visual_frame_tracker import VisualFrameTracker
from vns.runtime.test_flight import TestFlightRunner
from vns.simulation.camera_model import CameraModel
from vns.simulation.mosaic import TileMosaic
from vns.tiles.database import TileDatabase

from tests.test_high_rate_route_replay import (
    ALT_M,
    FIXTURE_DB,
    FOV_DEG,
    OUTPUT_SIZE,
    ZOOM,
    _build_dinov3,
)

EAST_STEP_M = 50.0  # ~2 patch cells at this altitude -> a clean, unambiguous shift


def test_tracker_heading_helper_negates():
    """The runtime must feed the tracker the NEGATED heading (the load-bearing
    convention). Identity for a due-north leg; None -> 0."""
    assert TestFlightRunner._tracker_heading(90.0) == -90.0
    assert TestFlightRunner._tracker_heading(0.0) == 0.0
    assert TestFlightRunner._tracker_heading(-30.0) == 30.0
    assert TestFlightRunner._tracker_heading(None) == 0.0


@pytest.mark.slow
def test_due_east_leg_tracks_east_not_west_or_south():
    """On a pure-EAST render pair, the tracker driven with -heading must report
    EAST motion; the two buggy conventions (+heading, 0) must NOT."""
    if not FIXTURE_DB.exists():
        pytest.skip(f"golden fixture not reachable at {FIXTURE_DB.resolve()}")
    try:
        extractor = _build_dinov3()
    except Exception as exc:  # noqa: BLE001 - skip on any load failure
        pytest.skip(f"dinov3 backbone unavailable: {type(exc).__name__}: {exc}")

    mosaic = TileMosaic.build(TileDatabase(str(FIXTURE_DB)), zoom=ZOOM)
    cam = CameraModel(fov_deg=FOV_DEG, output_size=OUTPUT_SIZE, apply_attitude_warp=False)
    grid_size = int(getattr(extractor, "grid_size", 16))
    patch_px = int(getattr(extractor, "patch_size", 16))
    gsd_track = (cam.footprint_m(ALT_M) / grid_size) / patch_px

    # Centre of the mosaic, plus a point EAST_STEP_M metres due east (same lat,
    # heading held at 90 -> a pure-east leg).
    lat0, lon0 = mosaic.pixel_to_latlon(mosaic.width / 2.0, mosaic.height / 2.0)
    dlon = math.degrees(EAST_STEP_M / (EARTH_RADIUS_M * math.cos(math.radians(lat0))))
    lon1 = lon0 + dlon
    heading = 90.0

    frame0 = cam.render(mosaic, lat0, lon0, ALT_M, heading)
    frame1 = cam.render(mosaic, lat0, lon1, ALT_M, heading)
    assert frame0 is not None and frame1 is not None, "fixture too small for the east step"
    g0 = extractor.extract_patches(frame0)
    g1 = extractor.extract_patches(frame1)

    def measure(track_heading: float):
        tracker = VisualFrameTracker(extractor, gsd_m=gsd_track, max_shift=6)
        prior = FusedNavigationState(timestamp_s=0.0, heading_deg=track_heading)
        tracker.update(g0, timestamp_s=0.0, prior_state=prior)          # init (no prev)
        return tracker.update(g1, timestamp_s=1.0, prior_state=prior)   # measured

    # Correct convention: the runtime feeds -heading.
    good = measure(TestFlightRunner._tracker_heading(heading))
    assert good.status == "accepted", f"expected a confident match, got {good.status}"
    assert good.delta_east_m > 0.0, (
        f"due-EAST leg must yield EAST motion, got dE={good.delta_east_m:.2f} "
        f"dN={good.delta_north_m:.2f}"
    )
    assert abs(good.delta_east_m) > abs(good.delta_north_m), (
        "east must dominate north on a pure-east leg "
        f"(dE={good.delta_east_m:.2f}, dN={good.delta_north_m:.2f})"
    )

    # Buggy conventions must be visibly wrong (this is what the loose diagonal
    # test let slip through):
    #   +heading -> double-rotated -> WEST (dE < 0)
    #   0        -> render rotation uncorrected -> SOUTH (|dN| dominates)
    plus_h = measure(heading)
    assert plus_h.delta_east_m < 0.0, (
        "regression: +heading should double-rotate east->west "
        f"(dE={plus_h.delta_east_m:.2f})"
    )
    zero_h = measure(0.0)
    assert abs(zero_h.delta_north_m) > abs(zero_h.delta_east_m), (
        "regression: heading=0 should mis-read east as a north/south shift "
        f"(dN={zero_h.delta_north_m:.2f}, dE={zero_h.delta_east_m:.2f})"
    )
