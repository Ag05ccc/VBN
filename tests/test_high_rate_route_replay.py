"""Route-level integration test for the M2 high-rate visual frame-to-frame tracker.

Unlike ``test_high_rate_visual_tracker.py`` (which feeds synthetic patch grids),
this test replays a SHORT real flight route over the golden zoom-15 tile fixture
and drives the tracker with *real consecutive frames* — PARAMETRIZED over both
supported backbones (DINOv3 SAT-493M, the project default, and DINOv2):

    tile_db.sqlite (z15, SF, 3x3 tiles)
        -> TileMosaic.build
        -> KinematicRunner replays a rectangular route sized to the mosaic
        -> CameraModel.render(...) renders a nadir BEV PIL frame per pose
        -> <Backbone>PatchExtractor.extract_patches -> (16,16,D) grid
        -> VisualFrameTracker.update(grid, prior_state.heading_deg)
        -> accumulate delta_north/east -> estimated trajectory
        -> compare against the TRUE trajectory (haversine deltas of the poses)

Requires CUDA + the backbone weights. If a backbone's model cannot load (no
network / weights uncached / timm missing), that backbone is SKIPPED with a
clear reason rather than failing the suite.

Metric scale (the load-bearing piece)
--------------------------------------
The tracker converts an integer patch shift to metres via::

    metres_per_patch = patch_px * gsd_m

Both backbones produce a ``grid_size``x``grid_size`` grid spanning the whole
rendered ``OUTPUT_SIZE`` frame, so one grid cell covers
``OUTPUT_SIZE / grid_size`` *rendered* pixels and each rendered pixel covers
``footprint_m / OUTPUT_SIZE`` ground metres. Therefore, independent of the
extractor's internal input_size/patch_size::

    metres_per_patch_true = footprint_m / grid_size

The tracker derives ``patch_px`` from the extractor's ``patch_size`` (14 for
DINOv2, 16 for DINOv3), so we pass the ``gsd_m`` that makes
``patch_px * gsd_m == metres_per_patch_true`` for THAT backbone::

    gsd_m = (footprint_m / grid_size) / patch_px

Heading convention (drive the tracker with -heading)
----------------------------------------------------
``CameraModel.render`` rotates the north-up mosaic crop by ``-heading`` to
simulate a heading-relative (track-up) camera image, so a world displacement
appears in the rendered frame ROTATED by ``-heading``. The tracker's image->NED
rotation must UNDO that with ``-heading`` (it reduces to identity on a due-north
leg). Passing the compass heading double-rotates it (east read as west); passing
0 leaves the render rotation uncorrected (east read as south). This matches the
runtime: ``TestFlightRunner._dead_reckon_high_rate`` feeds
``_tracker_heading(heading) == -heading``. A pure-EAST guard lives in
``tests/test_high_rate_runtime_convention.py``; this diagonal route is only a
loose (>=0.5) signed-correlation check and earlier masked a +heading/0 mix-up.

SIGNED ACCURACY (North-sign fix landed)
---------------------------------------
The tracker's image->NED convention had a verified North-axis sign inversion
(``move_y_m = -drow * metres_per_patch``); East tracked truth with the correct
sign, North came out negated (sign agreement 0% but |corr|~0.90). That is now
fixed (``move_y_m = +drow * metres_per_patch``). With the north-up driving
above, this test asserts SIGNED per-axis correlation (north AND east must be
POSITIVELY, strongly correlated with truth) for each backbone, plus a generous
integrated-drift bound.

The integrated *magnitude* is renderer-limited: ``CameraModel`` emits coarse
integer patch shifts (a diagonal leg can render as a near-axis-aligned shift),
so cumulative magnitude carries a scale bias even though per-frame DIRECTION is
faithful (hence the high signed correlations). The drift bound is sized to that
reality; the signed correlation is the load-bearing accuracy assertion.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from vns.core.geo import bearing_deg, haversine_m, route_length_m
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

ARTIFACT_DIR = Path("tests/_artifacts")

# Generous, documented drift bound: integrated SIGNED position error must stay
# under this fraction of the true integrated distance. The bound is loose
# because cumulative MAGNITUDE is renderer-limited (coarse integer patch
# shifts); the signed correlation below is the real accuracy gate.
MAX_DRIFT_FRAC = 1.0
# Minimum SIGNED Pearson of per-frame estimated-vs-true increments per axis: the
# tracker must move in lock-step AND with the correct sign vs real motion. This
# is the assertion the North-sign fix is verified against.
MIN_SIGNED_AXIS_CORR = 0.5
# Std of true per-frame increment (m) for an axis to be correlation-testable.
MIN_AXIS_VAR_M = 1.0


# --- per-backbone extractor builders (each may raise -> SKIP) ---------------
def _build_dinov2():
    from vns.features.patch_extractor import DINOv2PatchExtractor

    return DINOv2PatchExtractor(
        model_name="dinov2_vitb14", device="auto", input_size=OUTPUT_SIZE
    )


def _build_dinov3():
    from vns.features.dinov3_extractor import DINOv3PatchExtractor

    return DINOv3PatchExtractor(
        model_name="dinov3_vitl16_sat493m", device="auto", input_size=256
    )


BACKBONES = [
    pytest.param(_build_dinov2, "dinov2", id="dinov2"),
    pytest.param(_build_dinov3, "dinov3", id="dinov3"),
]


def _true_delta_ne(a, b) -> tuple[float, float]:
    """True NED north/east increment (metres) between two poses via haversine."""
    d = haversine_m(a.lat, a.lon, b.lat, b.lon)
    brg = math.radians(bearing_deg(a.lat, a.lon, b.lat, b.lon))
    return d * math.cos(brg), d * math.sin(brg)


def _signed_corr(est: np.ndarray, true: np.ndarray) -> float:
    """Signed Pearson of two series; 0.0 if either is (near-)constant."""
    if est.size < 2 or np.std(est) < 1e-9 or np.std(true) < 1e-9:
        return 0.0
    return float(np.corrcoef(est, true)[0, 1])


@pytest.mark.slow
@pytest.mark.parametrize("build_extractor, backbone", BACKBONES)
def test_high_rate_route_replay(build_extractor, backbone):
    db_path = FIXTURE_DB
    assert db_path.exists(), (
        f"golden fixture not reachable at {db_path.resolve()} "
        "(worktree data/ symlink should point at main data/)"
    )

    # --- 0. backbone (SKIP cleanly if the model can't load) ----------------
    try:
        extractor = build_extractor()
    except Exception as exc:  # ImportError, HF/network, missing weights, ...
        pytest.skip(f"{backbone} backbone unavailable: {type(exc).__name__}: {exc}")

    grid_size = int(getattr(extractor, "grid_size", 16))
    # embed_dim is reported for the record; DINOv3PatchExtractor exposes no such
    # attribute, so fall back to reading it off the first extracted grid below.
    embed_dim = int(getattr(extractor, "embed_dim", 0))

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

    # --- 4. derive the metric scale per backbone (see module docstring) ----
    cam = CameraModel(fov_deg=FOV_DEG, output_size=OUTPUT_SIZE, apply_attitude_warp=False)
    alt_mean = float(np.mean([p.alt_m for p in poses]))
    footprint_m = cam.footprint_m(alt_mean)
    # One grid cell spans footprint_m / grid_size on the ground, regardless of
    # the extractor's internal input_size / patch_size.
    metres_per_patch = footprint_m / grid_size
    patch_px = int(getattr(extractor, "patch_size", 14))
    gsd_track = metres_per_patch / patch_px  # so patch_px * gsd == metres_per_patch

    tracker = VisualFrameTracker(extractor, gsd_m=gsd_track, max_shift=6)

    # --- 5/6. render real frames, drive tracker, accumulate ----------------
    artifact = ARTIFACT_DIR / f"high_rate_route_replay_{backbone}.jsonl"
    artifact.parent.mkdir(parents=True, exist_ok=True)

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
            records.append({"t": pose.t_sec, "render": None})
            prev_pose = pose
            continue
        rendered += 1
        grid = extractor.extract_patches(frame)
        assert grid.shape[0] == grid.shape[1] == grid_size, (
            f"unexpected patch grid {grid.shape} (expected {grid_size}x{grid_size})"
        )
        if not embed_dim:
            embed_dim = int(grid.shape[-1])

        # render rotates the north-up crop by -heading, so the tracker must undo
        # it with -heading (NOT the compass heading, which double-rotates; NOT 0,
        # which leaves the render rotation uncorrected). Matches the runtime's
        # TestFlightRunner._tracker_heading. Identity on a due-north leg.
        prior = FusedNavigationState(timestamp_s=pose.t_sec, heading_deg=-pose.heading_deg)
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
    with artifact.open("w") as fh:
        for rec in records:
            fh.write(json.dumps(rec) + "\n")

    # --- 7. drift metrics --------------------------------------------------
    assert rendered >= 6, f"only {rendered} frames rendered (expected route in-bounds)"
    assert accepted >= 4, f"tracker accepted only {accepted} frames"

    route_len_m = route_length_m([(p.lat, p.lon) for p in poses])
    true_dist = math.hypot(true_n, true_e)
    est_dist = math.hypot(cum_n, cum_e)
    # SIGNED integrated drift (now that the North sign is fixed).
    signed_drift = math.hypot(cum_n - true_n, cum_e - true_e)

    inc_true_n_arr = np.array(inc_true_n)
    inc_true_e_arr = np.array(inc_true_e)
    corr_n = _signed_corr(np.array(inc_est_n), inc_true_n_arr)
    corr_e = _signed_corr(np.array(inc_est_e), inc_true_e_arr)
    # An axis is only correlation-testable if the TRUE motion on it actually
    # varies (a straight constant-velocity leg has ~zero variance -> undefined
    # Pearson). The diagonal route's turns ensure both axes vary here.
    test_n = float(np.std(inc_true_n_arr)) > MIN_AXIS_VAR_M
    test_e = float(np.std(inc_true_e_arr)) > MIN_AXIS_VAR_M

    # CEP of per-frame magnitude residual for calibration reference.
    mag_residuals = [
        abs(math.hypot(en, ee) - math.hypot(tn, te))
        for en, ee, tn, te in zip(inc_est_n, inc_est_e, inc_true_n, inc_true_e)
    ]
    mag_res = np.asarray(mag_residuals, dtype=float)
    cep50 = float(np.percentile(mag_res, 50)) if mag_res.size else float("nan")
    cep90 = float(np.percentile(mag_res, 90)) if mag_res.size else float("nan")

    drift_frac_signed = signed_drift / true_dist if true_dist > 0 else float("inf")

    # --- report ------------------------------------------------------------
    print(f"\n=== HIGH-RATE ROUTE REPLAY [{backbone}] drift report ===")
    print(f"backbone         : {backbone}  grid={grid_size}x{grid_size}  dim={embed_dim}  "
          f"patch_px={patch_px}")
    print(f"route            : diagonal, margin={ROUTE_MARGIN}, {len(poses)} poses, "
          f"{rendered} rendered, {accepted} accepted")
    print(f"route length     : {route_len_m:.1f} m  (true integrated {true_dist:.1f} m)")
    print(f"altitude (mean)  : {alt_mean:.1f} m  footprint {footprint_m:.1f} m")
    print(f"derived scale    : {gsd_track:.4f} m/output-px  "
          f"({metres_per_patch:.2f} m / patch)")
    print(f"est integrated   : N={cum_n:+.1f}  E={cum_e:+.1f}  |est|={est_dist:.1f} m")
    print(f"true integrated  : N={true_n:+.1f}  E={true_e:+.1f}  |true|={true_dist:.1f} m")
    print(f"signed axis-corr : north={corr_n:+.3f} (tested={test_n})  "
          f"east={corr_e:+.3f} (tested={test_e})")
    print(f"signed drift     : {signed_drift:.1f} m  ({drift_frac_signed*100:.1f}% of true)")
    print(f"per-frame mag CEP: CEP50={cep50:.2f} m  CEP90={cep90:.2f} m")
    print(f"artifact         : {artifact.resolve()}")
    # Machine-readable marker for the Atlas Test Dashboard value extractor.
    print("VNS_RESULT " + json.dumps({
        "backbone": str(backbone),
        "poses": len(poses),
        "rendered": int(rendered),
        "accepted": int(accepted),
        "route_length_m": round(float(route_len_m), 1),
        "signed_drift_m": round(float(signed_drift), 1),
        "drift_frac_signed": round(float(drift_frac_signed), 4),
        "cep50": round(float(cep50), 2),
        "cep90": round(float(cep90), 2),
    }))
    print("=========================================================\n")

    # --- assertions (SIGNED; North-sign fix landed) ------------------------
    # The tracker moves in lock-step AND with the correct sign vs real motion on
    # each axis that actually carries varying motion. At least one axis must be
    # testable, and every testable axis must clear the POSITIVE-correlation bound.
    assert test_n or test_e, "route produced no axis with varying true motion"
    if test_n:
        assert corr_n >= MIN_SIGNED_AXIS_CORR, (
            f"[{backbone}] north signed corr too low: {corr_n:+.3f} "
            f"(North-sign fix should make this positive)"
        )
    if test_e:
        assert corr_e >= MIN_SIGNED_AXIS_CORR, (
            f"[{backbone}] east signed corr too low: {corr_e:+.3f}"
        )
    # SIGNED integrated drift below a generous fraction of route length.
    assert drift_frac_signed < MAX_DRIFT_FRAC, (
        f"[{backbone}] signed drift {drift_frac_signed*100:.1f}% "
        f"exceeds {MAX_DRIFT_FRAC*100:.0f}% bound"
    )
    # The estimate must not collapse (it really tracked motion, not zeros).
    assert est_dist > 0.25 * true_dist, "estimated motion collapsed vs truth"
