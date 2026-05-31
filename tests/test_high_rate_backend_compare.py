"""High-rate backend SWEEP: DINOv3 patch grid vs LightGlue frame-to-frame.

This is the key deliverable for picking ``high_rate_match_interval``. It replays
ONE short real flight route over the golden zoom-15 tile fixture (apples-to-apples
with ``tests/test_high_rate_route_replay.py`` — same fixture, same
``diagonal_route``, same KinematicRunner / CameraModel), renders each pose's
nadir BEV frame ONCE, then drives every backend config off those identical
frames:

    * patch       : DINOv3 patch-grid correlation, interval = 1 (current default)
    * lightglue@1 : SuperPoint+LightGlue, match every consecutive pair
    * lightglue@5 : SuperPoint+LightGlue, match every 5th frame (coast between)
    * lightglue@10: SuperPoint+LightGlue, match every 10th frame

For each config it reports, against the TRUE pose-derived trajectory:
    * integrated drift (m, and % of route length)
    * per-frame magnitude CEP50 / CEP90 (m)
    * signed per-axis Pearson correlation (north, east)
    * mean wall-clock time per update() call (the speed metric)

and prints a clean comparison TABLE. Models (DINOv3 + SuperPoint/LightGlue) load
ONCE each. SKIPS cleanly if a backbone / lightglue cannot load.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import pytest

from vns.core.geo import bearing_deg, haversine_m, route_length_m
from vns.localization.fusion.measurements import FusedNavigationState
from vns.localization.high_rate.lightglue_frame_tracker import LightGlueFrameTracker
from vns.localization.high_rate.visual_frame_tracker import VisualFrameTracker
from vns.simulation.camera_model import CameraModel
from vns.simulation.jsbsim_runner import KinematicRunner
from vns.simulation.mosaic import TileMosaic
from vns.simulation.routes import diagonal_route
from vns.tiles.database import TileDatabase

# --- fixture / geometry (mirror test_high_rate_route_replay.py) -------------
FIXTURE_DB = Path("data/benchmarks/golden/fixture/tile_db.sqlite")
ZOOM = 15
OUTPUT_SIZE = 224
FOV_DEG = 90.0
ALT_M = 200.0
CRUISE_MS = 36.0
# Dense cadence so an interval of 5-10 frames still overlaps the previous frame
# (footprint ~399 m). At 36 m/s and 0.5 s/frame the per-frame baseline is ~18 m,
# so interval=10 spans ~180 m (<half the footprint) and remains matchable.
# (test_high_rate_route_replay.py uses RECORD_EVERY_N=3 for a coarse-cadence
# single-backend check; the sweep needs fine cadence to be apples-to-apples
# across intervals.)
DT_S = 0.5
RECORD_EVERY_N = 1
MAX_DURATION_S = 60.0
ROUTE_MARGIN = 0.28

ARTIFACT_DIR = Path("tests/_artifacts")
MIN_AXIS_VAR_M = 1.0


def _true_delta_ne(a, b) -> tuple[float, float]:
    d = haversine_m(a.lat, a.lon, b.lat, b.lon)
    brg = math.radians(bearing_deg(a.lat, a.lon, b.lat, b.lon))
    return d * math.cos(brg), d * math.sin(brg)


def _signed_corr(est: np.ndarray, true: np.ndarray) -> float:
    if est.size < 2 or np.std(est) < 1e-9 or np.std(true) < 1e-9:
        return 0.0
    return float(np.corrcoef(est, true)[0, 1])


def _build_dinov3():
    from vns.features.dinov3_extractor import DINOv3PatchExtractor

    return DINOv3PatchExtractor(model_name="dinov3_vitl16_sat493m", device="auto", input_size=256)


def _build_superpoint_lightglue():
    import torch
    from lightglue import LightGlue, SuperPoint

    device = "cuda" if torch.cuda.is_available() else "cpu"
    sp = SuperPoint(max_num_keypoints=1024).eval().to(device)
    lg = LightGlue(features="superpoint").eval().to(device)
    return sp, lg


def _replay(tracker, frames_or_grids, poses, *, heading_zero: bool = True) -> dict:
    """Drive a tracker over a prepared per-pose input stream, accumulate the
    estimated NED trajectory vs truth, and time each update() call.

    ``frames_or_grids`` is a list aligned with ``poses`` of the per-pose tracker
    input (a DINOv3 patch grid for the patch backend, a raw RGB frame for the
    lightglue backend), or ``None`` for a pose that did not render.
    """
    tracker.reset(FusedNavigationState(timestamp_s=poses[0].t_sec, heading_deg=0.0))
    cum_n = cum_e = 0.0
    true_n = true_e = 0.0
    inc_est_n, inc_est_e, inc_true_n, inc_true_e = [], [], [], []
    mag_res: list[float] = []
    update_times_ms: list[float] = []
    accepted = 0
    prev_pose = None

    for inp, pose in zip(frames_or_grids, poses):
        if inp is None:
            prev_pose = pose
            continue
        prior = FusedNavigationState(timestamp_s=pose.t_sec, heading_deg=0.0 if heading_zero else pose.heading_deg)
        t0 = time.perf_counter()
        meas = tracker.update(inp, timestamp_s=pose.t_sec, prior_state=prior)
        update_times_ms.append((time.perf_counter() - t0) * 1e3)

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
            mag_res.append(abs(math.hypot(meas.delta_north_m, meas.delta_east_m) - math.hypot(t_dn, t_de)))
        prev_pose = pose

    signed_drift = math.hypot(cum_n - true_n, cum_e - true_e)
    true_dist = math.hypot(true_n, true_e)
    est_dist = math.hypot(cum_n, cum_e)
    mag = np.asarray(mag_res, dtype=float)
    inc_true_n_arr = np.asarray(inc_true_n)
    inc_true_e_arr = np.asarray(inc_true_e)
    return {
        "accepted": accepted,
        "cum_n": cum_n,
        "cum_e": cum_e,
        "true_n": true_n,
        "true_e": true_e,
        "true_dist": true_dist,
        "est_dist": est_dist,
        "signed_drift_m": signed_drift,
        "drift_frac": signed_drift / true_dist if true_dist > 0 else float("inf"),
        "cep50": float(np.percentile(mag, 50)) if mag.size else float("nan"),
        "cep90": float(np.percentile(mag, 90)) if mag.size else float("nan"),
        "corr_n": _signed_corr(np.asarray(inc_est_n), inc_true_n_arr),
        "corr_e": _signed_corr(np.asarray(inc_est_e), inc_true_e_arr),
        "test_n": float(np.std(inc_true_n_arr)) > MIN_AXIS_VAR_M if inc_true_n_arr.size else False,
        "test_e": float(np.std(inc_true_e_arr)) > MIN_AXIS_VAR_M if inc_true_e_arr.size else False,
        "mean_update_ms": float(np.mean(update_times_ms)) if update_times_ms else float("nan"),
    }


@pytest.mark.slow
def test_high_rate_backend_interval_sweep() -> None:
    assert FIXTURE_DB.exists(), (
        f"golden fixture not reachable at {FIXTURE_DB.resolve()} "
        "(worktree data/ symlink should point at main data/)"
    )

    # --- load both stacks once (SKIP if unavailable) -----------------------
    try:
        extractor = _build_dinov3()
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"DINOv3 backbone unavailable: {type(exc).__name__}: {exc}")
    try:
        superpoint, lightglue = _build_superpoint_lightglue()
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"SuperPoint/LightGlue unavailable: {type(exc).__name__}: {exc}")

    grid_size = int(getattr(extractor, "grid_size", 16))
    patch_px = int(getattr(extractor, "patch_size", 16))

    # --- mosaic + route (identical to route replay) ------------------------
    db = TileDatabase(str(FIXTURE_DB))
    mosaic = TileMosaic.build(db, zoom=ZOOM)
    nw_lat, nw_lon = mosaic.pixel_to_latlon(0.0, 0.0)
    se_lat, se_lon = mosaic.pixel_to_latlon(mosaic.width, mosaic.height)
    waypoints = diagonal_route(se_lat, nw_lat, nw_lon, se_lon, margin=ROUTE_MARGIN)
    runner = KinematicRunner(dt=DT_S, cruise_ms=CRUISE_MS, alt_agl_m=ALT_M, waypoint_radius_m=60.0)
    poses = runner.run_route(waypoints, max_duration_s=MAX_DURATION_S, record_every_n=RECORD_EVERY_N)
    assert len(poses) >= 6, f"route too short ({len(poses)} poses)"

    # --- metric scale (mirror route replay derivation) ---------------------
    cam = CameraModel(fov_deg=FOV_DEG, output_size=OUTPUT_SIZE, apply_attitude_warp=False)
    alt_mean = float(np.mean([p.alt_m for p in poses]))
    footprint_m = cam.footprint_m(alt_mean)
    metres_per_patch = footprint_m / grid_size
    gsd_patch = metres_per_patch / patch_px          # so patch_px * gsd == metres_per_patch
    gsd_lightglue = footprint_m / OUTPUT_SIZE        # metres per IMAGE pixel

    # --- render every pose's frame ONCE, prepare both input streams --------
    frames: list = []        # raw RGB frames for lightglue
    grids: list = []         # DINOv3 patch grids for the patch backend
    rendered = 0
    for pose in poses:
        frame = cam.render(mosaic, pose.lat, pose.lon, pose.alt_m, pose.heading_deg)
        if frame is None:
            frames.append(None)
            grids.append(None)
            continue
        rendered += 1
        frames.append(np.asarray(frame))
        grids.append(extractor.extract_patches(frame))
    assert rendered >= 6, f"only {rendered} frames rendered"
    route_len_m = route_length_m([(p.lat, p.lon) for p in poses])

    # --- run every config off the identical frames -------------------------
    configs: list[tuple[str, dict]] = []

    patch_tracker = VisualFrameTracker(extractor, gsd_m=gsd_patch, max_shift=6)
    configs.append(("patch (DINOv3, i=1)", _replay(patch_tracker, grids, poses)))

    for interval in (1, 5, 10):
        lg_tracker = LightGlueFrameTracker(
            match_interval=interval,
            gsd_m=gsd_lightglue,
            superpoint=superpoint,
            lightglue=lightglue,
            min_inliers=8,
        )
        configs.append((f"lightglue (i={interval})", _replay(lg_tracker, frames, poses)))

    # --- print the comparison table ----------------------------------------
    print("\n" + "=" * 96)
    print(f"HIGH-RATE BACKEND SWEEP  (golden z{ZOOM} fixture, diagonal route, "
          f"{len(poses)} poses / {rendered} rendered, route {route_len_m:.0f} m)")
    print(f"  scale: footprint={footprint_m:.1f} m  grid={grid_size}x{grid_size}  "
          f"gsd_patch={gsd_patch:.4f} m/px  gsd_lightglue={gsd_lightglue:.4f} m/px")
    print("=" * 96)
    header = (f"{'config':<22} {'acc':>4} {'drift_m':>9} {'drift_%':>8} "
             f"{'CEP50':>7} {'CEP90':>7} {'corr_N':>7} {'corr_E':>7} {'ms/upd':>8}")
    print(header)
    print("-" * 96)
    for name, r in configs:
        print(f"{name:<22} {r['accepted']:>4d} {r['signed_drift_m']:>9.1f} "
              f"{r['drift_frac'] * 100:>7.1f}% {r['cep50']:>7.2f} {r['cep90']:>7.2f} "
              f"{r['corr_n']:>+7.3f} {r['corr_e']:>+7.3f} {r['mean_update_ms']:>8.2f}")
    print("=" * 96 + "\n")

    # --- machine-readable artifact + marker --------------------------------
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "route_length_m": round(route_len_m, 1),
        "poses": len(poses),
        "rendered": rendered,
        "configs": {name: {k: (round(v, 4) if isinstance(v, float) else v)
                           for k, v in r.items()} for name, r in configs},
    }
    (ARTIFACT_DIR / "high_rate_backend_compare.json").write_text(json.dumps(payload, indent=2) + "\n")
    print("VNS_RESULT " + json.dumps(payload))

    # --- assertions -------------------------------------------------------
    # Every config's numbers must be finite (a config may legitimately accept 0
    # frames if its interval pushes frame pairs out of footprint overlap — that
    # is itself a reported finding, not a failure).
    by_name = dict(configs)
    for name, r in configs:
        assert math.isfinite(r["mean_update_ms"]) or r["accepted"] == 0, f"[{name}] bad timing"
    # The patch baseline and lightglue@1 (every-pair) must both track the route.
    assert by_name["patch (DINOv3, i=1)"]["accepted"] >= 3, "patch baseline did not track"
    assert by_name["lightglue (i=1)"]["accepted"] >= 3, "lightglue@1 did not track"
    assert by_name["lightglue (i=1)"]["est_dist"] > 0.0, "lightglue@1 collapsed"
    # Sub-pixel claim: lightglue@1 per-frame CEP50 should be no worse than the
    # coarse patch backend's (patch is quantized to ~1 patch ~ metres_per_patch).
    assert by_name["lightglue (i=1)"]["cep50"] <= by_name["patch (DINOv3, i=1)"]["cep50"] + 1e-6, (
        "lightglue@1 should be at least as fine as the patch backend per-frame"
    )
