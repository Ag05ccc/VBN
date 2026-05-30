#!/usr/bin/env python3
"""
Day 7-8: Full JSBSim integration loop.

Runs a fixed-wing UAV simulation over the tile AOI, generates synthetic
camera frames at each timestep, matches them against the FAISS tile index,
and records true vs estimated GPS positions.

Output files
------------
data/jsbsim_trajectory.npy   — array of UAVState dicts
data/jsbsim_estimates.npy    — array of match result dicts
results/08_jsbsim_results.png — visualisation
"""

import argparse
import logging
import sys
import time
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from vns.core.config import apply_region_override, crop_aoi_by_distance, load_config
from vns.core.regions import REGIONS, get_region
from vns.debug.live_viewer import LiveViewer
from vns.evaluation.metrics import summarize_errors
from vns.evaluation.plots import plot_jsbsim_results
from vns.pipeline.localization_loop import LocalizationLoopOptions, run_localization_loop
from vns.pipeline.matcher_factory import MatcherFactoryOptions, build_matcher_bundle
from vns.pipeline.recorder import save_run_outputs
from vns.pipeline.simulation_factory import (
    RouteOptions,
    SimulationOptions,
    build_simulation_bundle,
)

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)-8s  %(message)s",
                    datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)


def parse_args():
    p = argparse.ArgumentParser(description="JSBSim integration loop")
    p.add_argument("--config",      default="config.yaml")
    p.add_argument("--duration",    type=float, default=600.0,
                   help="Max simulation duration safety cap (s)")
    p.add_argument("--dt",          type=float, default=0.1,
                   help="Simulation timestep (s)")
    p.add_argument("--alt-ft",      type=float, default=500.0,
                   help="Target AGL altitude in feet (~150 m)")
    p.add_argument("--fov",         type=float, default=60.0,
                   help="Camera horizontal FOV in degrees")
    p.add_argument("--record-hz",   type=float, default=2.0,
                   help="State recording rate (Hz)")
    p.add_argument("--no-attitude-warp", action="store_true")
    p.add_argument("--jsbsim", action="store_true",
                   help="Use JSBSim full-physics runner")
    p.add_argument("--viz", action="store_true",
                   help="Show live OpenCV window")
    p.add_argument("--delay", type=float, default=0.5,
                   help="Delay between viz frames (s)")
    p.add_argument("--max-speed", type=float, default=80.0,
                   help="Max UAV ground speed in m/s for spatial gating")
    p.add_argument("--gate-margin", type=float, default=1.5,
                   help="Safety multiplier on gate radius")
    p.add_argument("--conf-threshold", type=float, default=0.25,
                   help="Max FAISS L2 distance to accept (normalized: 0.15-0.30 typical)")
    p.add_argument("--conf-ratio", type=float, default=0.95,
                   help="Reject if best/second distance > ratio")
    p.add_argument("--no-gate", action="store_true",
                   help="Disable spatial gating")
    p.add_argument("--use-crops", action="store_true",
                   help="Use multi-scale crop index instead of tile index")
    p.add_argument("--template", action="store_true",
                   help="Use OpenCV template matching instead of DINOv2+FAISS")
    p.add_argument("--search-radius", type=float, default=500.0,
                   help="Template matching search radius in metres (0=full mosaic)")
    p.add_argument("--min-score", type=float, default=0.3,
                   help="Minimum template/patch matching score to accept (0-1)")
    p.add_argument("--patch", action="store_true",
                   help="Use DINOv2 patch-token spatial matching instead of CLS+FAISS")
    p.add_argument("--lightglue", action="store_true",
                   help="Use SuperPoint+LightGlue keypoint matching")
    p.add_argument("--tile-aligned", action="store_true",
                   help="Use 256x256 native-res crop (same scale as tiles, no resize/warp)")
    p.add_argument("--route", default="rectangle",
                   choices=["rectangle", "diagonal", "lawnmower", "figure8", "cross"],
                   help="Mission plan route pattern")
    p.add_argument("--legs", type=int, default=5,
                   help="Number of legs for lawnmower route")
    p.add_argument("--region", type=str, default=None,
                   choices=list(REGIONS.keys()),
                   help="Select a predefined region (overrides config AOI)")
    p.add_argument("--zoom", type=int, default=None,
                   help="Override zoom level from config")
    p.add_argument("--distance", type=float, default=None,
                   help="Limit test area to this many km from region center (crops the AOI)")
    p.add_argument("--no-final-window", action="store_true",
                   help="Do not show blocking final OpenCV error graph")
    return p.parse_args()


def main():
    args = parse_args()

    cfg = load_config(args.config)

    # ── Region override ───────────────────────────────────────────────
    if args.region:
        cfg = apply_region_override(cfg, args.region)
        region = get_region(args.region)
        logger.info("Region: %s (zoom %d)", region.name, region.zoom)

    if args.zoom:
        cfg["tiles"]["zoom"] = args.zoom

    aoi = cfg["area_of_interest"]

    # ── Crop AOI by --distance if specified ────────────────────────────
    if args.distance is not None:
        aoi = crop_aoi_by_distance(aoi, args.distance)
        cfg["area_of_interest"] = aoi
        logger.info("Cropped AOI to %.0f km: [%.3f,%.3f] x [%.3f,%.3f]",
                     args.distance, aoi["lat_min"], aoi["lat_max"], aoi["lon_min"], aoi["lon_max"])

    # ── Load pipeline components ──────────────────────────────────────
    logger.info("Loading tile mosaic ...")
    from vns.tiles.database import TileDatabase
    from vns.simulation.mosaic import TileMosaic
    db = TileDatabase(cfg["database"]["path"])
    aoi_bounds = (aoi["lat_min"], aoi["lat_max"], aoi["lon_min"], aoi["lon_max"])

    # Cache mosaic per region+zoom+bounds
    region_tag = args.region or aoi.get("name", "default")
    zoom_tag = cfg["tiles"]["zoom"]
    dist_tag = f"_{int(args.distance)}km" if args.distance else ""
    mosaic_cache = Path("data") / f"mosaic_{region_tag}_z{zoom_tag}{dist_tag}.npy"

    if mosaic_cache.exists():
        logger.info("Loading cached mosaic from %s ...", mosaic_cache)
        mosaic_data = np.load(str(mosaic_cache), allow_pickle=True).item()
        mosaic = TileMosaic(
            mosaic_data["image"], zoom_tag,
            mosaic_data["tx_min"], mosaic_data["ty_min"], mosaic_data["gsd_m"],
        )
    else:
        mosaic = TileMosaic.build(db, zoom=cfg["tiles"]["zoom"], bounds=aoi_bounds)
        np.save(str(mosaic_cache), {
            "image": mosaic.image,
            "tx_min": mosaic.tx_min,
            "ty_min": mosaic.ty_min,
            "gsd_m": mosaic.gsd_m,
        })
        logger.info("Cached mosaic → %s", mosaic_cache)

    # ── Matcher selection ────────────────────────────────────────────
    matcher_bundle = build_matcher_bundle(
        cfg,
        mosaic,
        db,
        MatcherFactoryOptions(
            template=args.template,
            patch=args.patch,
            lightglue=args.lightglue,
            use_crops=args.use_crops,
            search_radius_m=args.search_radius,
            min_score=args.min_score,
            region_tag=region_tag,
            zoom_tag=zoom_tag,
            distance_tag=dist_tag,
            use_gpu=True,
            lightglue_min_matches=getattr(args, "min_matches", 10),
        ),
    )
    crop_meta = matcher_bundle.crop_meta

    logger.info("Setting up camera model (FOV=%.0f°, alt=%.0f ft) ...",
                args.fov, args.alt_ft)
    from vns.simulation.camera_model import CameraModel
    camera = CameraModel(
        fov_deg=args.fov,
        output_size=224,
        apply_attitude_warp=not args.no_attitude_warp,
    )
    alt_m = args.alt_ft * 0.3048
    fp_m = camera.footprint_m(alt_m)
    logger.info("  Footprint at %.0f m AGL: %.1f × %.1f m  (~%.1f px in mosaic)",
                alt_m, fp_m, fp_m, fp_m / mosaic.gsd_m)

    # ── Build route and simulator ────────────────────────────────────
    sim_bundle = build_simulation_bundle(
        aoi,
        RouteOptions(route=args.route, legs=args.legs, margin=0.15),
        SimulationOptions(
            use_jsbsim=args.jsbsim,
            dt=args.dt,
            record_hz=args.record_hz,
            duration_s=args.duration,
            alt_ft=args.alt_ft,
        ),
    )
    waypoints = sim_bundle.waypoints
    runner = sim_bundle.runner

    # ── Spatial gate ────────────────────────────────────────────────
    from vns.matching.spatial_gate import SpatialGate
    gate = None
    if args.lightglue:
        logger.info("Spatial gate OFF (LightGlue uses its own position tracking)")
    elif not args.no_gate:
        gate = SpatialGate(
            max_speed_ms=args.max_speed,
            margin=args.gate_margin,
            conf_threshold=args.conf_threshold,
            conf_ratio=args.conf_ratio,
        )
        gate.init(waypoints[0][0], waypoints[0][1], t_sec=0.0)
        logger.info("Spatial gate ON: max_speed=%.0f m/s, margin=%.1f×, conf=%.2f",
                    args.max_speed, args.gate_margin, args.conf_threshold)
    else:
        logger.info("Spatial gate OFF (raw FAISS matches)")

    logger.info("Starting simulation ...")
    t_sim_start = time.perf_counter()

    trajectory = runner.run_route(
        waypoints,
        max_duration_s=sim_bundle.duration_s,
        record_every_n=sim_bundle.record_every_n,
    )

    sim_elapsed = time.perf_counter() - t_sim_start
    logger.info("Simulation done: %d frames in %.1f s real-time", len(trajectory), sim_elapsed)

    # ── Match each frame ─────────────────────────────────────────────
    logger.info("Matching %d frames through %s ...", len(trajectory), matcher_bundle.mode)
    viewer = LiveViewer(delay_s=args.delay) if args.viz else None
    try:
        loop_result = run_localization_loop(
            trajectory=trajectory,
            camera=camera,
            mosaic=mosaic,
            matchers=matcher_bundle,
            gate=gate,
            waypoints=waypoints,
            route_length_m=sim_bundle.route_length_m,
            options=LocalizationLoopOptions(
                fov_deg=args.fov,
                search_radius_m=args.search_radius,
                max_speed_ms=args.max_speed,
                tile_aligned=args.tile_aligned,
                show_lightglue_viz=args.viz,
            ),
            viewer=viewer,
            db=db,
            crop_meta=crop_meta,
        )
    except Exception as e:
        logger.error("CRASH: %s", e)
        traceback.print_exc()
        if viewer is not None:
            viewer.show_crash(e)
        return

    valid = loop_result.valid
    errors = loop_result.errors
    summary = summarize_errors(
        errors,
        total_frames=len(trajectory),
        skipped_frames=loop_result.skipped,
        held_frames=loop_result.held_count,
        elapsed_s=loop_result.match_elapsed_s,
    )

    logger.info("Matching done in %.1f s  (%.1f frames/s)",
                loop_result.match_elapsed_s, summary.fps or 0.0)

    # ── Statistics ──────────────────────────────────────────────────
    logger.info("\n── Results ──────────────────────────────────────")
    logger.info("  Total frames    : %d", summary.total_frames)
    logger.info("  Valid frames    : %d  (skipped=%d out-of-bounds, held=%d)",
                summary.valid_frames, summary.skipped_frames, summary.held_frames)
    if summary.has_errors:
        logger.info("  Mean error      : %.1f m", summary.mean_error_m)
        logger.info("  Median (CEP50)  : %.1f m", summary.cep50_m)
        logger.info("  CEP90           : %.1f m", summary.cep90_m)
        logger.info("  CEP95           : %.1f m", summary.cep95_m)
        logger.info("  Max error       : %.1f m", summary.max_error_m)
        logger.info("  Frames < 100m   : %.1f%%", summary.under_100m_pct)
        logger.info("  Frames < 300m   : %.1f%%", summary.under_300m_pct)
    if gate is not None:
        gs = gate.stats
        logger.info("  Gate held       : %d / %d frames (%.1f%% accepted)",
                    gs["held"], gs["total"], gs["accepted_pct"])
        logger.info("    Conf rejected : %d", gs["conf_rejected"])
        logger.info("    Spatial reject: %d", gs["spatial_rejected"])

    # ── Save raw data ───────────────────────────────────────────────
    trajectory_path, estimates_path = save_run_outputs(trajectory, loop_result.results)
    logger.info("Saved -> %s  %s", trajectory_path, estimates_path)

    # ── Visualise ──────────────────────────────────────────────────
    if len(valid) > 0:
        plot_jsbsim_results(
            trajectory=trajectory,
            valid=valid,
            errors=errors,
            mosaic=mosaic,
            alt_ft=args.alt_ft,
            fov_deg=args.fov,
            show_error_window=not args.no_final_window,
        )


if __name__ == "__main__":
    main()
