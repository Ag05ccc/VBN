"""Run a headless VBN test flight and write runtime events."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

from vns.runtime.test_flight import TestFlightOptions, TestFlightRunner

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run VBN headless test flight.")
    parser.add_argument("--config", default="atlas_local", help="Config path or profile name.")
    parser.add_argument(
        "--tile-zoom",
        type=int,
        help="Override config tiles.zoom for the run.",
    )
    parser.add_argument(
        "--matcher",
        choices=["template", "faiss", "patch", "lightglue"],
        default="template",
        help="Matcher backend.",
    )
    parser.add_argument(
        "--route",
        choices=["rectangle", "diagonal", "lawnmower", "figure8", "cross"],
        default="rectangle",
    )
    parser.add_argument(
        "--route-file",
        type=Path,
        help="JSON file with custom route waypoints. Accepts a list or {'route': [...]} / {'waypoints': [...]}.",
    )
    parser.add_argument("--duration", type=float, default=45.0)
    parser.add_argument("--dt", type=float, default=0.1)
    parser.add_argument("--record-hz", type=float, default=1.0)
    parser.add_argument("--alt-ft", type=float, default=500.0)
    parser.add_argument("--fov", type=float, default=60.0)
    parser.add_argument("--search-radius", type=float, default=800.0)
    parser.add_argument(
        "--max-search-radius",
        type=float,
        help="Maximum dynamic search radius after match loss.",
    )
    parser.add_argument("--min-score", type=float, default=0.3)
    parser.add_argument(
        "--top-k",
        type=int,
        help="Number of FAISS retrieval candidates per frame. Defaults to config matching.top_k.",
    )
    parser.add_argument("--include-frames", action="store_true", help="Include base64 camera frames in JSON output.")
    parser.add_argument(
        "--include-match-debug",
        action="store_true",
        help="Include optional matcher debug details such as LightGlue keypoints.",
    )
    parser.add_argument(
        "--show-lightglue-window",
        action="store_true",
        help="Open an OpenCV window with backend-rendered LightGlue feature matches.",
    )
    parser.add_argument(
        "--lightglue-window-every-n",
        type=int,
        default=1,
        help="Show only every Nth LightGlue debug frame in the OpenCV window.",
    )
    parser.add_argument(
        "--lightglue-window-wait-ms",
        type=int,
        default=50,
        help="Milliseconds to let OpenCV process GUI events after each LightGlue debug frame.",
    )
    parser.add_argument(
        "--route-until-complete",
        action="store_true",
        help="Use route-length-based max duration instead of the fixed --duration limit.",
    )
    parser.add_argument(
        "--json",
        type=Path,
        default=Path("data/test_flights/latest.json"),
        help="Summary JSON output path.",
    )
    parser.add_argument(
        "--jsonl",
        type=Path,
        default=Path("data/test_flights/latest.jsonl"),
        help="Per-frame JSONL output path.",
    )
    parser.add_argument("--no-gpu", action="store_true", help="Disable GPU for matchers that support it.")
    parser.add_argument("--no-gate", action="store_true", help="Disable spatial gate.")
    parser.add_argument(
        "--lightglue-verify",
        action="store_true",
        help="For --matcher faiss: verify+refine FAISS candidates with LightGlue (reject weak, sub-tile refine).",
    )
    parser.add_argument("--verify-min-inliers", type=int, default=10, help="Min RANSAC inliers to accept a verified candidate.")
    parser.add_argument("--verify-min-score", type=float, default=0.02, help="Min geometric score (inliers/keypoints) to accept.")
    parser.add_argument("--verify-search-radius", type=float, default=300.0, help="Map crop radius (m) around each candidate for verification.")
    parser.add_argument("--verify-max-candidates", type=int, default=5, help="Max top-K candidates to verify per frame.")
    parser.add_argument(
        "--match-gsd",
        action="store_true",
        help="Enable dynamic GSD crop scaling in LightGlue matching (off by default; "
        "SuperPoint is already scale-robust on synthetic frames, so this mostly helps real imagery).",
    )
    parser.add_argument(
        "--use-fusion",
        action="store_true",
        help="Route low-rate fixes through SimpleFusionEstimator (predict on sim motion + "
        "uncertainty-gated correct). Reported estimate becomes the fused state. Off by default.",
    )
    parser.add_argument(
        "--fusion-gate-k",
        type=float,
        default=3.0,
        help="Innovation gate: reject a fix farther than k*sigma from the predicted prior.",
    )
    parser.add_argument(
        "--low-rate-every-n",
        type=int,
        default=1,
        help="Run the expensive relocalizer ~1/N frames and coast on fusion in between "
        "(needs --use-fusion). 1 = every frame.",
    )
    parser.add_argument(
        "--low-rate-uncertainty-m",
        type=float,
        default=None,
        help="Also relocalize when the fused uncertainty grows past this many metres.",
    )
    parser.add_argument(
        "--no-low-rate-run-on-loss",
        action="store_true",
        help="Do not force a relocalization when the track is lost/rejected.",
    )
    return parser.parse_args(argv)


def load_route_file(path: Path) -> tuple[tuple[float, float], ...]:
    data = json.loads(path.read_text(encoding="utf-8"))
    points = _route_points(data)
    if len(points) < 2:
        raise SystemExit("--route-file must contain at least two waypoints")
    return tuple(points)


def _route_points(data: Any) -> list[tuple[float, float]]:
    if isinstance(data, dict):
        if "route" in data:
            return _route_points(data["route"])
        if "waypoints" in data:
            return _route_points(data["waypoints"])

    if not isinstance(data, list):
        raise SystemExit("--route-file must be a list of waypoints or an object with route/waypoints")

    points: list[tuple[float, float]] = []
    for item in data:
        if isinstance(item, dict):
            lat = item.get("lat")
            lon = item.get("lon", item.get("lng"))
        elif isinstance(item, (list, tuple)) and len(item) >= 2:
            lat, lon = item[0], item[1]
        else:
            raise SystemExit(f"Bad waypoint in --route-file: {item!r}")
        points.append((float(lat), float(lon)))
    return points


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    route_waypoints = load_route_file(args.route_file) if args.route_file else None
    result = TestFlightRunner(
        TestFlightOptions(
            config=args.config,
            tile_zoom=args.tile_zoom,
            matcher=args.matcher,
            route=args.route,
            route_waypoints=route_waypoints,
            duration_s=args.duration,
            dt=args.dt,
            record_hz=args.record_hz,
            alt_ft=args.alt_ft,
            fov_deg=args.fov,
            search_radius_m=args.search_radius,
            max_search_radius_m=args.max_search_radius,
            min_score=args.min_score,
            top_k=args.top_k,
            include_frames=args.include_frames,
            include_match_debug=args.include_match_debug,
            show_lightglue_window=args.show_lightglue_window,
            lightglue_window_every_n=args.lightglue_window_every_n,
            lightglue_window_wait_ms=args.lightglue_window_wait_ms,
            route_until_complete=args.route_until_complete,
            use_gpu=not args.no_gpu,
            no_gate=args.no_gate,
            lightglue_verify=args.lightglue_verify,
            verify_min_inliers=args.verify_min_inliers,
            verify_min_score=args.verify_min_score,
            verify_search_radius_m=args.verify_search_radius,
            verify_max_candidates=args.verify_max_candidates,
            match_gsd=args.match_gsd,
            use_fusion=args.use_fusion,
            fusion_gate_k=args.fusion_gate_k,
            low_rate_every_n=args.low_rate_every_n,
            low_rate_uncertainty_m=args.low_rate_uncertainty_m,
            low_rate_run_on_loss=not args.no_low_rate_run_on_loss,
        ).to_run_config()
    ).run()

    result.save_json(args.json, include_frames=args.include_frames)
    result.save_jsonl(args.jsonl, include_frames=args.include_frames)

    metrics = result.metrics
    logger.info("Saved summary -> %s", args.json)
    logger.info("Saved events  -> %s", args.jsonl)
    logger.info("Matcher       : %s", result.matcher)
    logger.info("Frames        : %d", metrics["total_frames"])
    logger.info("Valid         : %d", metrics["valid_frames"])
    logger.info("Held/skipped  : %d / %d", metrics["held_frames"], metrics["skipped_frames"])
    if metrics["mean_error_m"] is not None:
        logger.info("Mean error    : %.1f m", metrics["mean_error_m"])
        logger.info("CEP90         : %.1f m", metrics["cep90_m"])
        logger.info("Max error     : %.1f m", metrics["max_error_m"])
    logger.info("FPS           : %.1f", metrics["fps"] or 0.0)


if __name__ == "__main__":
    main()
