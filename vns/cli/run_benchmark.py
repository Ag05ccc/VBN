"""Run controlled VBN benchmark suites."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from vns.benchmark.controlled import ControlledBenchmarkOptions, run_controlled_benchmark


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run VBN benchmark suites.")
    parser.add_argument(
        "--suite",
        choices=["golden", "faiss_verify"],
        default="golden",
        help="Benchmark suite to run.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory for benchmark output. Defaults to data/benchmarks/<suite>.",
    )
    parser.add_argument(
        "--json",
        dest="json_path",
        type=Path,
        help="Path for benchmark result JSON. Defaults to OUTPUT_DIR/result.json.",
    )
    # golden suite options
    parser.add_argument("--zoom", type=int, default=15)
    parser.add_argument("--grid-size", type=int, default=3)
    parser.add_argument("--alt-m", type=float, default=180.0)
    parser.add_argument("--fov", type=float, default=60.0)
    parser.add_argument(
        "--reuse-fixture",
        action="store_true",
        help="Reuse existing generated fixture files instead of overwriting them.",
    )
    # faiss_verify suite options
    parser.add_argument("--config", default="eskisehir_z15_dinov3_vlad", help="Dataset config for faiss_verify.")
    parser.add_argument(
        "--routes-dir",
        type=Path,
        default=Path("data/benchmarks/faiss_verify/routes"),
        help="Directory of frozen route files (*.json); every route is flown (raw + verify).",
    )
    parser.add_argument(
        "--route-file",
        type=Path,
        default=None,
        help="Run a single route file instead of every route in --routes-dir (quick iteration).",
    )
    parser.add_argument("--alt-ft", type=float, default=2400.0, help="Altitude (ft) for faiss_verify; keep in the GSD band.")
    parser.add_argument("--top-k", type=int, default=10, help="FAISS top-K for faiss_verify.")
    parser.add_argument("--false-lock-threshold", type=float, default=200.0, help="Error (m) above which an accepted fix is a false lock.")
    parser.add_argument("--no-gpu", action="store_true", help="Disable GPU for faiss_verify matchers.")
    return parser.parse_args(argv)


def _fmt(value: object, suffix: str = "") -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.3f}{suffix}"
    return f"{value}{suffix}"


def _run_golden(args: argparse.Namespace) -> int:
    output_dir = args.output_dir or Path("data/benchmarks/golden")
    result = run_controlled_benchmark(
        ControlledBenchmarkOptions(
            output_dir=output_dir,
            json_path=args.json_path,
            zoom=args.zoom,
            grid_size=args.grid_size,
            alt_m=args.alt_m,
            fov_deg=args.fov,
            overwrite_fixture=not args.reuse_fixture,
        )
    )
    json_path = args.json_path or (output_dir / "result.json")
    print(f"Benchmark suite: {result.name}")
    print(f"Passed: {result.passed}")
    for case in result.cases:
        max_error = case.metrics.get("max_error_m")
        max_error_text = "n/a" if max_error is None else f"{max_error:.3f} m"
        print(f"- {case.name}: passed={case.passed} max_error={max_error_text}")
    print(f"Result JSON: {json_path}")
    return 0 if result.passed else 1


def _run_faiss_verify(args: argparse.Namespace) -> int:
    from vns.benchmark.flight_compare import FlightCompareOptions, run_flight_compare_benchmark

    output_dir = args.output_dir or Path("data/benchmarks/faiss_verify")
    options = FlightCompareOptions(
        config=args.config,
        routes_dir=args.routes_dir,
        route_path=args.route_file,
        output_dir=output_dir,
        json_path=args.json_path,
        alt_ft=args.alt_ft,
        top_k=args.top_k,
        false_lock_threshold_m=args.false_lock_threshold,
        use_gpu=not args.no_gpu,
    )
    suite = run_flight_compare_benchmark(options)
    json_path = args.json_path or (output_dir / "result.json")

    summary = suite.metadata.get("summary", {})
    print(f"Benchmark suite: {suite.name}")
    print(
        f"Routes: {summary.get('n_routes')}  "
        f"verify passed: {summary.get('verify_passed')}/{summary.get('verify_total')}"
    )
    print(f"Passed (ALL verify cases): {suite.passed}")
    # One compact line per route, pairing its raw + verify metrics.
    per_route = suite.metadata.get("per_route", {})
    for name in suite.metadata.get("routes", []):
        r = per_route.get(name, {})
        print(
            f"- {name}: verify passed={r.get('verify_passed')} "
            f"cep90={_fmt(r.get('verify_cep90_m'), ' m')} "
            f"max={_fmt(r.get('verify_max_error_m'), ' m')} "
            f"false_lock={_fmt(r.get('verify_false_lock_rate'))} "
            f"(raw {_fmt(r.get('raw_false_lock_rate'))}) "
            f"held={_fmt(r.get('verify_held_rate'))} "
            f"n={r.get('evaluated_frames')}"
        )
    if summary.get("failed_routes"):
        print(f"FAILED routes: {summary['failed_routes']}")
    print(f"Result JSON: {json_path}")
    return 0 if suite.passed else 1


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.suite == "golden":
        code = _run_golden(args)
    elif args.suite == "faiss_verify":
        code = _run_faiss_verify(args)
    else:
        raise ValueError(f"Unsupported benchmark suite: {args.suite}")

    if code != 0:
        sys.exit(code)


if __name__ == "__main__":
    main()
