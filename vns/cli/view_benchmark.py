"""Render benchmark JSON results as a small HTML report."""

from __future__ import annotations

import argparse
import sys
import webbrowser
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from vns.benchmark.report import write_benchmark_report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render a VBN benchmark JSON file as HTML.")
    parser.add_argument(
        "result_json",
        nargs="?",
        type=Path,
        default=Path("data/benchmarks/golden/result.json"),
        help="Benchmark result JSON path.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="HTML output path. Defaults to RESULT_JSON with .html suffix.",
    )
    parser.add_argument("--open", action="store_true", help="Open the generated report in a browser.")
    parser.add_argument("--serve", action="store_true", help="Serve the report directory over HTTP.")
    parser.add_argument("--host", default="127.0.0.1", help="Host for --serve.")
    parser.add_argument("--port", type=int, default=8766, help="Port for --serve.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if not args.result_json.exists():
        print(f"Benchmark JSON not found: {args.result_json}", file=sys.stderr)
        sys.exit(1)

    output_path = write_benchmark_report(args.result_json, args.output)
    print(f"Benchmark report: {output_path}")

    if args.open:
        webbrowser.open(output_path.resolve().as_uri())

    if args.serve:
        _serve(output_path, args.host, args.port)


def _serve(report_path: Path, host: str, port: int) -> None:
    report_dir = report_path.resolve().parent
    report_name = report_path.name
    handler = partial(SimpleHTTPRequestHandler, directory=str(report_dir))
    server = ThreadingHTTPServer((host, port), handler)
    url = f"http://{host}:{port}/{report_name}"
    print(f"Serving benchmark report: {url}")
    print("Press Ctrl+C to stop.")
    try:
        webbrowser.open(url)
        server.serve_forever()
    except KeyboardInterrupt:
        print("")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
