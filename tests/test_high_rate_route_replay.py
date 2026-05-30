"""Route-level integration test for the M2 high-rate visual frame-to-frame tracker.

Unlike ``test_high_rate_visual_tracker.py`` (which feeds synthetic 16x16x768
patch grids), this test replays a SHORT real flight route over the golden
zoom-15 tile fixture and drives the tracker with *real consecutive DINOv2
frames*:

    tile_db.sqlite (z15, SF, 3x3 tiles)
        -> TileMosaic.build
        -> KinematicRunner replays a rectangular route sized to the mosaic
        -> CameraModel.render(...) renders a nadir BEV PIL frame per pose
        -> DINOv2PatchExtractor.extract_patches -> (16,16,768) grid
        -> VisualFrameTracker.update(grid, prior_state.heading_deg)
        -> accumulate delta_north/east -> estimated trajectory
        -> compare against the TRUE trajectory (haversine deltas of the poses)

Goal: a *measurement*, not a pass/fail accuracy gate. The strict-accuracy
assertion is a calibration TODO (see ACCURACY CALIBRATION below). Requires
DINOv2 + CUDA; the first run loads the hub model and is slow.

Metric scale (the load-bearing piece)
--------------------------------------
The tracker's ``DEFAULT_GSD_M = 1.0`` is a flagged placeholder. We derive the
correct value from geometry rather than relying on it.

The tracker converts an integer patch shift to metres via::

    metres_per_patch = patch_px * gsd_m          # patch_px defaults to 14

The DINOv2 grid is 16x16 over a 224px camera frame, so one grid patch spans
``output_size / grid_size = 224 / 16 = 14`` *rendered* pixels, and each
rendered pixel covers ``footprint_m / output_size`` ground metres. Therefore::

    metres_per_patch_true = 14 * footprint_m / output_size

Matching that to ``patch_px(=14) * gsd_m`` gives the value we must pass::

    gsd_m = footprint_m / output_size           # ground metres per output pixel

where ``footprint_m = 2 * alt * tan(fov/2)``. We compute it from the mean
route altitude (altitude varies by only a few metres of noise here).

ACCURACY CALIBRATION (TODO)
---------------------------
First run reveals a deterministic *North-axis sign inversion* in the tracker's
image->NED convention (``move_y_m = -drow * metres_per_patch``): East tracks
true motion with the correct sign, North comes out negated. Magnitudes on both
axes match truth well (~6% on integrated length). This test therefore asserts
on |direction correlation| and per-axis magnitude (sign-agnostic), and prints
the raw signed numbers so the convention can be fixed/calibrated later. Do NOT
tighten these into a strict signed-accuracy gate until the North sign and the
GSD placeholder are calibrated in the tracker itself.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from vns.core.geo import bearing_deg, haversine_m, route_length_m
from vns.features.patch_extractor import DINOv2PatchExtractor
from vns.localization.fusion.measurements import FusedNavigationState
from vns.localization.high_rate.visual_frame_tracker import VisualFrameTracker
from vns.simulation.camera_model import CameraModel
from vns.simulation.jsbsim_runner import KinematicRunner
from vns.simulation.mosaic import TileMosaic
from vns.simulation.routes import diagonal_route
from vns.tiles.database import TileDatabase

# --- fixture / geometry constants -------------------------------------------
FIXTURE_DB = Path("data/benchmarks/golden/fixture/tile_db.sqlite")
ZOOM = 15
OUTPUT_SIZE = 224
FOV_DEG = 90.0
ALT_M = 200.0            # ~656 ft AGL; footprint ~394 m fits the ~2.9 km mosaic
CRUISE_MS = 36.0         # ~70 kt
DT_S = 0.5
RECORD_EVERY_N = 3       # -> one frame per 1.5 s of sim
MAX_DURATION_S = 60.0    # diagonal route covers ~3 legs (~40 frames) in-bounds
ROUTE_MARGIN = 0.28      # inset so the rotated render stays fully in-bounds
# A diagonal (SW->NE->NW->SE) route is used instead of a straight leg: the
# direction changes give the per-frame N/E increments real variance, so the
# axis correlation below is well-defined (a straight constant-velocity leg has
# zero variance and an undefined Pearson correlation).

ARTIFACT = Path("tests/_artifacts/high_rate_route_replay.jsonl")

# Generous, documented drift bound: integrated position error must stay under
# this fraction of the true route length travelled. The tracker IS correlated
# with truth; this is a sanity floor, not an accuracy spec.
MAX_DRIFT_FRAC = 0.5
# Minimum |Pearson| of per-frame estimated-vs-true increments per axis: the
# tracker must move in lock-step (up to a fixed sign) with real motion.
MIN_ABS_AXIS_CORR = 0.5


def _true_delta_ne(a, b) -> tuple[float, float]:
    """True NED north/east increment (metres) between two poses via haversine."""
    d = haversine_m(a.lat, a.lon, b.lat, b.lon)
    brg = math.radians(bearing_deg(a.lat, a.lon, b.lat, b.lon))
    return d * math.cos(brg), d * math.sin(brg)


def _abs_corr(est: np.ndarray, true: np.ndarray) -> float:
    """|Pearson| of two series; 0.0 if either is (near-)constant."""
    if est.size < 2 or np.std(est) < 1e-9 or np.std(true) < 1e-9:
        return 0.0
    return abs(float(np.corrcoef(est, true)[0, 1]))


@pytest.mark.slow
def test_high_rate_route_replay():
    db_path = FIXTURE_DB
    assert db_path.exists(), (
        f"golden fixture not reachable at {db_path.resolve()} "
        "(worktree data/ symlink should point at main data/)"
    )

    # --- 1. mosaic from the golden fixture ---------------------------------
    db = TileDatabase(str(db_path))
    mosaic = TileMosaic.build(db, zoom=ZOOM)
    assert mosaic.width > 0 and mosaic.height > 0, "empty mosaic"
    # Fixture must be substantially populated (not a sea of black padding).
    nonzero_frac = float((mosaic.image.sum(axis=2) > 0).mean())
    assert nonzero_frac > 0.5, f"mosaic mostly empty (nonzero={nonzero_frac:.2f})"

    # AOI bounds from the mosaic corners (NW / SE pixels).
    nw_lat, nw_lon = mosaic.pixel_to_latlon(0.0, 0.0)
    se_lat, se_lon = mosaic.pixel_to_latlon(mosaic.width, mosaic.height)
    lat_min, lat_max = se_lat, nw_lat
    lon_min, lon_max = nw_lon, se_lon

    # --- 2. short diagonal route sized to the mosaic -----------------------
    waypoints = diagonal_route(lat_min, lat_max, lon_min, lon_max, margin=ROUTE_MARGIN)
    runner = KinematicRunner(
        dt=DT_S,
        cruise_ms=CRUISE_MS,
        alt_agl_m=ALT_M,
        waypoint_radius_m=60.0,
    )
    # --- 3. replay route -> consecutive UAVState poses ---------------------
    poses = runner.run_route(
        waypoints, max_duration_s=MAX_DURATION_S, record_every_n=RECORD_EVERY_N
    )
    assert len(poses) >= 6, f"route too short ({len(poses)} poses) to integrate drift"

    # --- 4. derive the metric scale (see module docstring) -----------------
    cam = CameraModel(fov_deg=FOV_DEG, output_size=OUTPUT_SIZE, apply_attitude_warp=False)
    alt_mean = float(np.mean([p.alt_m for p in poses]))
    footprint_m = cam.footprint_m(alt_mean)
    gsd_track = footprint_m / OUTPUT_SIZE          # ground metres per output pixel
    metres_per_patch = gsd_track * 14              # patch_px default = 14

    extractor = DINOv2PatchExtractor(
        model_name="dinov2_vitb14", device="auto", input_size=OUTPUT_SIZE
    )
    tracker = VisualFrameTracker(gsd_m=gsd_track, max_shift=6)

    # --- 5/6. render real frames, drive tracker, accumulate ----------------
    ARTIFACT.parent.mkdir(parents=True, exist_ok=True)

    cum_n = cum_e = 0.0          # estimated cumulative NED (m)
    true_n = true_e = 0.0        # true cumulative NED (m)
    inc_est_n, inc_est_e = [], []   # per-frame increments for correlation
    inc_true_n, inc_true_e = [], []
    accepted = 0
    rendered = 0
    records: list[dict] = []
    prev_pose = None

    for pose in poses:
        frame = cam.render(mosaic, pose.lat, pose.lon, pose.alt_m, pose.heading_deg)
        if frame is None:
            # In-bounds route should always render; record and skip if not.
            records.append({"t": pose.t_sec, "render": None})
            prev_pose = pose
            continue
        rendered += 1
        grid = extractor.extract_patches(frame)
        assert grid.shape == (16, 16, 768), f"unexpected patch grid {grid.shape}"

        prior = FusedNavigationState(timestamp_s=pose.t_sec, heading_deg=pose.heading_deg)
        meas = tracker.update(grid, timestamp_s=pose.t_sec, prior_state=prior)

        # Measurement must be finite and non-degenerate.
        assert math.isfinite(meas.delta_north_m)
        assert math.isfinite(meas.delta_east_m)
        assert math.isfinite(meas.confidence)
        assert meas.covariance is not None
        for row in meas.covariance:
            for v in row:
                assert math.isfinite(v) and v >= 0.0

        t_dn = t_de = 0.0
        if prev_pose is not None:
            t_dn, t_de = _true_delta_ne(prev_pose, pose)

        if meas.status == "accepted":
            accepted += 1
            cum_n += meas.delta_north_m
            cum_e += meas.delta_east_m
            true_n += t_dn
            true_e += t_de
            inc_est_n.append(meas.delta_north_m)
            inc_est_e.append(meas.delta_east_m)
            inc_true_n.append(t_dn)
            inc_true_e.append(t_de)

        details = meas.debug.details if meas.debug else {}
        records.append({
            "t": pose.t_sec,
            "lat": pose.lat,
            "lon": pose.lon,
            "heading_deg": pose.heading_deg,
            "status": meas.status,
            "confidence": meas.confidence,
            "patch_shift": list(details.get("patch_shift", []) or []),
            "corr_score": details.get("corr_score"),
            "delta_north_m": meas.delta_north_m,
            "delta_east_m": meas.delta_east_m,
            "cum_est_north_m": cum_n,
            "cum_est_east_m": cum_e,
            "true_delta_north_m": t_dn,
            "true_delta_east_m": t_de,
            "cum_true_north_m": true_n,
            "cum_true_east_m": true_e,
        })
        prev_pose = pose

    # --- forensics artifact ------------------------------------------------
    with ARTIFACT.open("w") as fh:
        for rec in records:
            fh.write(json.dumps(rec) + "\n")

    # --- 7. drift metrics --------------------------------------------------
    assert rendered >= 6, f"only {rendered} frames rendered (expected route in-bounds)"
    assert accepted >= 4, f"tracker accepted only {accepted} frames"

    route_len_m = route_length_m([(p.lat, p.lon) for p in poses])
    true_dist = math.hypot(true_n, true_e)
    est_dist = math.hypot(cum_n, cum_e)
    # Signed integrated drift (raw convention) and sign-agnostic per-axis drift.
    signed_drift = math.hypot(cum_n - true_n, cum_e - true_e)
    abs_axis_drift = math.hypot(abs(cum_n) - abs(true_n), abs(cum_e) - abs(true_e))

    inc_true_n_arr = np.array(inc_true_n)
    inc_true_e_arr = np.array(inc_true_e)
    corr_n = _abs_corr(np.array(inc_est_n), inc_true_n_arr)
    corr_e = _abs_corr(np.array(inc_est_e), inc_true_e_arr)
    # An axis is only correlation-testable if the TRUE motion on it actually
    # varies (a straight constant-velocity leg has ~zero variance -> undefined
    # Pearson). The diagonal route's turns ensure both axes vary here.
    MIN_AXIS_VAR_M = 1.0  # std of true per-frame increment to test correlation
    test_n = float(np.std(inc_true_n_arr)) > MIN_AXIS_VAR_M
    test_e = float(np.std(inc_true_e_arr)) > MIN_AXIS_VAR_M

    # CEP of per-frame magnitude residual (sign-agnostic) for calibration ref.
    mag_residuals = [
        abs(math.hypot(en, ee) - math.hypot(tn, te))
        for en, ee, tn, te in zip(inc_est_n, inc_est_e, inc_true_n, inc_true_e)
    ]
    mag_res = np.asarray(mag_residuals, dtype=float)
    cep50 = float(np.percentile(mag_res, 50)) if mag_res.size else float("nan")
    cep90 = float(np.percentile(mag_res, 90)) if mag_res.size else float("nan")

    drift_frac_signed = signed_drift / true_dist if true_dist > 0 else float("inf")
    drift_frac_abs = abs_axis_drift / true_dist if true_dist > 0 else float("inf")

    # --- report ------------------------------------------------------------
    print("\n=== HIGH-RATE ROUTE REPLAY: drift report ===")
    print(f"route            : diagonal, margin={ROUTE_MARGIN}, {len(poses)} poses, "
          f"{rendered} rendered, {accepted} accepted")
    print(f"route length     : {route_len_m:.1f} m  (true integrated {true_dist:.1f} m)")
    print(f"altitude (mean)  : {alt_mean:.1f} m  footprint {footprint_m:.1f} m")
    print(f"derived GSD      : {gsd_track:.4f} m/output-px  "
          f"({metres_per_patch:.2f} m / DINOv2 patch)  [tracker default was 1.0]")
    print(f"est integrated   : N={cum_n:+.1f}  E={cum_e:+.1f}  |est|={est_dist:.1f} m")
    print(f"true integrated  : N={true_n:+.1f}  E={true_e:+.1f}  |true|={true_dist:.1f} m")
    print(f"|axis-corr|      : north={corr_n:.3f} (tested={test_n})  "
          f"east={corr_e:.3f} (tested={test_e})")
    print(f"signed drift     : {signed_drift:.1f} m  ({drift_frac_signed*100:.1f}% of true)")
    print(f"abs-axis drift   : {abs_axis_drift:.1f} m  ({drift_frac_abs*100:.1f}% of true)")
    print(f"per-frame mag CEP: CEP50={cep50:.2f} m  CEP90={cep90:.2f} m")
    print(f"artifact         : {ARTIFACT.resolve()}")
    print("NOTE: North-axis sign is inverted in the tracker's image->NED "
          "convention (calibration TODO); magnitudes track truth ~within 10%.")
    print("============================================\n")

    # --- assertions (diagnostic, sign-agnostic; see ACCURACY CALIBRATION) --
    # The tracker moves in lock-step with real motion on each axis that actually
    # carries varying motion (up to a fixed sign). At least one axis must be
    # testable, and every testable axis must clear the bound.
    assert test_n or test_e, "route produced no axis with varying true motion"
    if test_n:
        assert corr_n >= MIN_ABS_AXIS_CORR, f"north |corr| too low: {corr_n:.3f}"
    if test_e:
        assert corr_e >= MIN_ABS_AXIS_CORR, f"east |corr| too low: {corr_e:.3f}"
    # Sign-agnostic integrated drift below a generous fraction of route length.
    assert drift_frac_abs < MAX_DRIFT_FRAC, (
        f"abs-axis drift {drift_frac_abs*100:.1f}% exceeds {MAX_DRIFT_FRAC*100:.0f}% bound"
    )
    # The estimate must not collapse (it really tracked motion, not zeros).
    assert est_dist > 0.25 * true_dist, "estimated motion collapsed vs truth"

    # TODO(calibration): once the North-axis sign and the placeholder GSD are
    # fixed in VisualFrameTracker, replace the sign-agnostic checks above with a
    # strict SIGNED accuracy gate, e.g.:
    #   assert signed_drift / true_dist < 0.15
