"""Controlled simple-world benchmarks for the VBN pipeline."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from vns.benchmark.fixtures import GoldenBenchmarkFixture, build_golden_tile_dataset
from vns.benchmark.results import BenchmarkCaseResult, BenchmarkSuiteResult
from vns.core.geo import haversine_m
from vns.evaluation.metrics import summarize_errors
from vns.matching.template_matcher import TemplateMatcher
from vns.pipeline.localization_loop import LocalizationLoopOptions, run_localization_loop
from vns.pipeline.matcher_factory import MatcherBundle
from vns.simulation.camera_model import CameraModel
from vns.simulation.jsbsim_runner import UAVState
from vns.simulation.mosaic import TileMosaic
from vns.tiles.database import TileDatabase


@dataclass(frozen=True)
class ControlledBenchmarkOptions:
    """Options for the deterministic golden benchmark suite."""

    output_dir: Path = Path("data/benchmarks/golden")
    json_path: Path | None = None
    zoom: int = 15
    grid_size: int = 3
    fov_deg: float = 60.0
    alt_m: float = 180.0
    min_score: float = 0.5
    overwrite_fixture: bool = True


def run_controlled_benchmark(options: ControlledBenchmarkOptions | None = None) -> BenchmarkSuiteResult:
    """Run exact-tile, crop, and short-route benchmarks on a synthetic fixture."""
    options = options or ControlledBenchmarkOptions()
    fixture = build_golden_tile_dataset(
        options.output_dir / "fixture",
        zoom=options.zoom,
        grid_size=options.grid_size,
        overwrite=options.overwrite_fixture,
    )
    db = TileDatabase(fixture.db_path)
    mosaic = TileMosaic.build(db, zoom=fixture.zoom)
    matcher = TemplateMatcher(mosaic, search_radius_m=None, min_score=options.min_score)

    cases = [
        _run_exact_tile_case(fixture, db, mosaic, matcher),
        _run_crop_case(mosaic, matcher),
        _run_short_route_case(mosaic, matcher, options),
    ]
    suite = BenchmarkSuiteResult.create(
        name="golden_controlled",
        cases=cases,
        metadata={
            "output_dir": options.output_dir,
            "fixture_db": fixture.db_path,
            "zoom": fixture.zoom,
            "grid_size": fixture.grid_size,
            "mosaic_width": mosaic.width,
            "mosaic_height": mosaic.height,
            "gsd_m": mosaic.gsd_m,
            "camera_realism": "none",
            "matcher": "template",
        },
    )

    json_path = options.json_path or (options.output_dir / "result.json")
    suite.save_json(json_path)
    return suite


def _run_exact_tile_case(
    fixture: GoldenBenchmarkFixture,
    db: TileDatabase,
    mosaic: TileMosaic,
    matcher: TemplateMatcher,
) -> BenchmarkCaseResult:
    tx, ty = fixture.center_tile_xy()
    tile = db.get_tile(fixture.zoom, tx, ty)
    if tile is None:
        raise RuntimeError("Golden fixture center tile is missing")

    frame = np.asarray(Image.open(tile["image_path"]).convert("RGB"))
    started = time.perf_counter()
    best = matcher.match(frame, alt_m=100.0, fov_deg=60.0, raw=True)
    elapsed = time.perf_counter() - started
    record = _record_from_best("exact_tile", best, tile["lat_center"], tile["lon_center"])
    threshold = max(2.0 * mosaic.gsd_m, 1.0)
    return _case_from_records(
        name="exact_tile",
        tier="benchmark-controlled",
        description="A stored tile image is queried against the same mosaic.",
        records=[record] if record else [],
        total_frames=1,
        skipped=0,
        held=0 if record else 1,
        elapsed_s=elapsed,
        max_error_m=threshold,
        details={"tile": {"zoom": fixture.zoom, "tx": tx, "ty": ty}},
    )


def _run_crop_case(mosaic: TileMosaic, matcher: TemplateMatcher) -> BenchmarkCaseResult:
    crop_size = 96
    center_px = int(mosaic.width * 0.56)
    center_py = int(mosaic.height * 0.44)
    half = crop_size // 2
    crop = mosaic.image[
        center_py - half:center_py + half,
        center_px - half:center_px + half,
    ]
    true_lat, true_lon = mosaic.pixel_to_latlon(center_px, center_py)

    started = time.perf_counter()
    best = matcher.match(crop, alt_m=100.0, fov_deg=60.0, raw=True)
    elapsed = time.perf_counter() - started
    record = _record_from_best("crop_from_mosaic", best, true_lat, true_lon)
    threshold = max(2.0 * mosaic.gsd_m, 1.0)
    return _case_from_records(
        name="crop_from_mosaic",
        tier="benchmark-controlled",
        description="A known raw mosaic crop is localized back into the same mosaic.",
        records=[record] if record else [],
        total_frames=1,
        skipped=0,
        held=0 if record else 1,
        elapsed_s=elapsed,
        max_error_m=threshold,
        details={"crop_size_px": crop_size, "center_px": center_px, "center_py": center_py},
    )


def _run_short_route_case(
    mosaic: TileMosaic,
    matcher: TemplateMatcher,
    options: ControlledBenchmarkOptions,
) -> BenchmarkCaseResult:
    trajectory = _build_short_trajectory(mosaic, alt_m=options.alt_m)
    camera = CameraModel(
        fov_deg=options.fov_deg,
        output_size=128,
        apply_attitude_warp=False,
    )
    matchers = MatcherBundle(mode="template", template_matcher=matcher)

    result = run_localization_loop(
        trajectory=trajectory,
        camera=camera,
        mosaic=mosaic,
        matchers=matchers,
        gate=None,
        waypoints=[(trajectory[0].lat, trajectory[0].lon)],
        route_length_m=0.0,
        options=LocalizationLoopOptions(
            fov_deg=options.fov_deg,
            search_radius_m=0.0,
            tile_aligned=False,
            progress_interval=0,
        ),
    )

    threshold = max(3.0 * mosaic.gsd_m, 1.0)
    return _case_from_records(
        name="short_route_template",
        tier="benchmark-controlled",
        description="A short synthetic route is rendered from the mosaic and localized with template matching.",
        records=result.valid,
        total_frames=result.total_frames,
        skipped=result.skipped,
        held=result.held_count,
        elapsed_s=result.match_elapsed_s,
        max_error_m=threshold,
        details={"frames": len(trajectory), "alt_m": options.alt_m, "fov_deg": options.fov_deg},
    )


def _build_short_trajectory(mosaic: TileMosaic, *, alt_m: float) -> list[UAVState]:
    points_px = [
        (int(mosaic.width * 0.32), int(mosaic.height * 0.32)),
        (int(mosaic.width * 0.45), int(mosaic.height * 0.38)),
        (int(mosaic.width * 0.58), int(mosaic.height * 0.48)),
        (int(mosaic.width * 0.68), int(mosaic.height * 0.62)),
    ]
    states: list[UAVState] = []
    for i, (px, py) in enumerate(points_px):
        lat, lon = mosaic.pixel_to_latlon(px, py)
        states.append(
            UAVState(
                t_sec=float(i),
                lat=lat,
                lon=lon,
                alt_m=alt_m,
                heading_deg=0.0,
                pitch_deg=0.0,
                roll_deg=0.0,
                vel_north_ms=0.0,
                vel_east_ms=0.0,
                vel_down_ms=0.0,
            )
        )
    return states


def _record_from_best(name: str, best: dict[str, Any] | None, true_lat: float, true_lon: float) -> dict[str, Any] | None:
    if best is None:
        return None
    error_m = haversine_m(true_lat, true_lon, best["lat_center"], best["lon_center"])
    return {
        "case": name,
        "true_lat": true_lat,
        "true_lon": true_lon,
        "est_lat": best["lat_center"],
        "est_lon": best["lon_center"],
        "error_m": error_m,
        "distance": best["distance"],
        "score": best.get("score"),
        "status": "accepted",
    }


def _case_from_records(
    *,
    name: str,
    tier: str,
    description: str,
    records: list[dict[str, Any]],
    total_frames: int,
    skipped: int,
    held: int,
    elapsed_s: float,
    max_error_m: float,
    details: dict[str, Any] | None = None,
) -> BenchmarkCaseResult:
    errors = [record["error_m"] for record in records]
    summary = summarize_errors(
        errors,
        total_frames=total_frames,
        skipped_frames=skipped,
        held_frames=held,
        elapsed_s=elapsed_s,
    )
    metrics = _summary_dict(summary)
    passed = (
        metrics["valid_frames"] == total_frames
        and metrics["max_error_m"] is not None
        and metrics["max_error_m"] <= max_error_m
    )
    return BenchmarkCaseResult(
        name=name,
        tier=tier,
        description=description,
        passed=passed,
        metrics=metrics,
        thresholds={"max_error_m": max_error_m, "required_valid_frames": total_frames},
        details=details or {},
        records=records,
    )


def _summary_dict(summary: Any) -> dict[str, Any]:
    def finite(value: float | None) -> float | None:
        if value is None or not np.isfinite(value):
            return None
        return float(value)

    return {
        "total_frames": summary.total_frames,
        "valid_frames": summary.valid_frames,
        "skipped_frames": summary.skipped_frames,
        "held_frames": summary.held_frames,
        "mean_error_m": finite(summary.mean_error_m),
        "cep50_m": finite(summary.cep50_m),
        "cep90_m": finite(summary.cep90_m),
        "cep95_m": finite(summary.cep95_m),
        "max_error_m": finite(summary.max_error_m),
        "under_100m_pct": summary.under_100m_pct,
        "under_300m_pct": summary.under_300m_pct,
        "fps": finite(summary.fps),
    }
