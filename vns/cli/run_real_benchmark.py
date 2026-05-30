"""CLI: run the Track-B real-data benchmark over a captured dataset.

Produces a :class:`~vns.benchmark.results.BenchmarkSuiteResult` (the first
NON-synthetic CEP) by feeding REAL captured frames through the proven matcher.

Usage
-----
::

    python -m vns.cli.run_real_benchmark \
        --dataset uav_visloc \
        --path data/datasets/uav_visloc \
        --config real_data_template \
        --matcher faiss \
        --json data/benchmarks/real/uav_visloc.json

Reference-DB / GSD-band note
----------------------------
Before running with ``--matcher faiss`` (or ``patch``/``lightglue``), the
reference database for ``--config`` must already be built from the dataset's
shipped satellite map via the existing pipeline::

    python -m vns.cli.prepare_dataset --config <real_config>

and the query GSD must land in the matcher's working band (see
``vns.benchmark.real_dataset_runner`` docstring). ``--matcher template`` needs
only the mosaic (no FAISS index) and is the quickest smoke path.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from vns.benchmark.real_dataset_runner import RealBenchmarkOptions, RealDataBenchmarkRunner


def _build_adapter(dataset: str, path: Path):
    if dataset == "uav_visloc":
        from vns.datasets.uav_visloc import UAVVisLocAdapter

        return UAVVisLocAdapter(path)
    if dataset == "aerial_vl":
        from vns.datasets.aerial_vl import AerialVLAdapter

        return AerialVLAdapter(path)
    raise ValueError(f"Unknown dataset: {dataset!r} (expected 'uav_visloc' or 'aerial_vl')")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the VNS real-data benchmark.")
    parser.add_argument(
        "--dataset",
        required=True,
        choices=["uav_visloc", "aerial_vl"],
        help="Real dataset adapter to use.",
    )
    parser.add_argument(
        "--path", required=True, type=Path, help="Dataset root directory."
    )
    parser.add_argument(
        "--config",
        default="real_data_template",
        help="Config profile/path for the reference map + matcher (mirror real_data_template).",
    )
    parser.add_argument(
        "--matcher",
        default="faiss",
        choices=["faiss", "template", "patch", "lightglue"],
        help="Matcher to drive over the real frames.",
    )
    parser.add_argument("--fov", type=float, default=60.0, help="Camera FOV (deg).")
    parser.add_argument(
        "--default-alt-m",
        type=float,
        default=500.0,
        help="Fallback altitude (m) when the dataset frame has no recorded height.",
    )
    parser.add_argument("--search-radius-m", type=float, default=2000.0)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--false-lock-threshold", type=float, default=200.0)
    parser.add_argument(
        "--max-cep90-m",
        type=float,
        default=None,
        help="If set, grade each sequence against this CEP90 floor; else sanity-only.",
    )
    parser.add_argument("--no-gpu", action="store_true", help="Disable GPU for matchers.")
    parser.add_argument(
        "--json",
        dest="json_path",
        type=Path,
        default=None,
        help="Output path for the BenchmarkSuiteResult JSON.",
    )
    parser.add_argument(
        "--limit-sequences",
        type=int,
        default=None,
        help="Only run the first N sequences (quick iteration / smoke).",
    )
    return parser.parse_args(argv)


def _build_mosaic_and_matcher(config: str, matcher: str, fov_deg: float, use_gpu: bool):
    """Build the reference mosaic + a source-agnostic MatcherBundle from a config.

    Lazy-imports the heavy stack so ``--help`` and import are cheap. The mosaic
    is built from the configured tile DB (the reference DB prepared from the
    dataset's shipped satellite map).
    """
    from vns.core.config import load_config, resolve_config_path
    from vns.pipeline.matcher_factory import MatcherFactoryOptions, build_matcher_bundle
    from vns.simulation.camera_model import CameraModel
    from vns.simulation.mosaic import TileMosaic
    from vns.tiles.database import TileDatabase

    cfg = load_config(resolve_config_path(config))
    db = TileDatabase(cfg["database"]["path"])
    aoi = cfg.get("area_of_interest", {})
    bounds = None
    if {"lat_min", "lat_max", "lon_min", "lon_max"} <= set(aoi):
        bounds = (aoi["lat_min"], aoi["lat_max"], aoi["lon_min"], aoi["lon_max"])
    mosaic = TileMosaic.build(db, int(cfg["tiles"]["zoom"]), bounds=bounds)
    camera = CameraModel(fov_deg=fov_deg, output_size=224, apply_attitude_warp=False)

    bundle = build_matcher_bundle(
        cfg,
        mosaic,
        db,
        MatcherFactoryOptions(
            template=matcher == "template",
            patch=matcher == "patch",
            lightglue=matcher == "lightglue",
            region_tag=str(aoi.get("name", "default")),
            zoom_tag=int(cfg["tiles"]["zoom"]),
            use_gpu=use_gpu,
        ),
    )
    return mosaic, camera, bundle


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    adapter = _build_adapter(args.dataset, args.path)
    sequences = adapter.load_sequences()
    if args.limit_sequences is not None:
        sequences = sequences[: args.limit_sequences]
    if not sequences:
        print(f"No sequences found for dataset={args.dataset!r} at {args.path}")
        sys.exit(2)

    mosaic, camera, bundle = _build_mosaic_and_matcher(
        args.config, args.matcher, args.fov, not args.no_gpu
    )

    runner = RealDataBenchmarkRunner(
        sequences,
        mosaic=mosaic,
        matcher_bundle=bundle,
        camera=camera,
        options=RealBenchmarkOptions(
            matcher=args.matcher,
            fov_deg=args.fov,
            default_alt_m=args.default_alt_m,
            search_radius_m=args.search_radius_m,
            top_k=args.top_k,
            false_lock_threshold_m=args.false_lock_threshold,
            max_cep90_m=args.max_cep90_m,
        ),
    )
    suite = runner.run()

    json_path = args.json_path or Path(f"data/benchmarks/real/{args.dataset}.json")
    suite.save_json(json_path)

    rollup = suite.metadata.get("rollup", {})
    print(f"Benchmark suite: {suite.name}")
    print(f"Datasets: {suite.metadata.get('datasets')}  matcher: {suite.metadata.get('matcher')}")
    print(
        f"Sequences passed: {rollup.get('sequences_passed')}/{rollup.get('sequences_total')}  "
        f"pooled CEP50={_fmt(rollup.get('pooled_cep50_m'), ' m')}  "
        f"CEP90={_fmt(rollup.get('pooled_cep90_m'), ' m')}"
    )
    for case in suite.cases:
        m = case.metrics
        print(
            f"- {case.name}: passed={case.passed} "
            f"cep50={_fmt(m.get('cep50_m'), ' m')} cep90={_fmt(m.get('cep90_m'), ' m')} "
            f"held={_fmt(m.get('held_rate'))} n={m.get('evaluated_frames')}"
        )
    print(f"Result JSON: {json_path}")
    sys.exit(0 if suite.passed else 1)


def _fmt(value: object, suffix: str = "") -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.3f}{suffix}"
    return f"{value}{suffix}"


if __name__ == "__main__":
    main()
