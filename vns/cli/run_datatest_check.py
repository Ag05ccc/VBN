"""Run the automated DataTest validation flow."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from vns.datatest.automation import (
    DEFAULT_MODES,
    DataTestAutomationOptions,
    run_datatest_automation,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run automated DataTest camera + module checks.")
    parser.add_argument("--dataset", default="uav_visloc_sample")
    parser.add_argument("--seq", default="03")
    parser.add_argument(
        "--reference-source",
        choices=["atlas_esri", "dataset_ortho"],
        default="atlas_esri",
    )
    parser.add_argument("--zoom", type=int, default=15)
    parser.add_argument("--matcher", choices=["faiss", "template", "patch", "lightglue"], default="faiss")
    parser.add_argument(
        "--mode",
        dest="modes",
        action="append",
        choices=list(DEFAULT_MODES),
        help="Mode to run. Repeat for multiple modes. Defaults to low_rate, high_rate, fusion.",
    )
    parser.add_argument("--max-frames", type=int, default=30)
    parser.add_argument("--camera-frames", type=int, default=30)
    parser.add_argument("--camera-fps", type=float, default=4.0)
    parser.add_argument("--result-root", type=Path, default=Path("data/datatest"))
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument("--search-radius-m", type=float, default=2000.0)
    parser.add_argument("--max-search-radius-m", type=float, default=3000.0)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--use-gate", action="store_true")
    parser.add_argument("--gate-select", choices=["rank", "nearest"], default="rank")
    parser.add_argument("--query-preprocess", action="store_true")
    parser.add_argument("--lightglue-verify", action="store_true")
    parser.add_argument("--no-match-debug", dest="include_match_debug", action="store_false")
    parser.set_defaults(include_match_debug=True)
    parser.add_argument("--high-rate-backend", choices=["lightglue", "patch"], default="lightglue")
    parser.add_argument("--high-rate-match-interval", type=int, default=5)
    parser.add_argument("--fusion-gate-k", type=float, default=8.0)
    parser.add_argument("--low-rate-every-n", type=int, default=5)
    parser.add_argument("--low-rate-uncertainty-m", type=float, default=None)
    parser.add_argument("--no-low-rate-run-on-loss", dest="low_rate_run_on_loss", action="store_false")
    parser.set_defaults(low_rate_run_on_loss=True)
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    options = DataTestAutomationOptions(
        dataset=args.dataset,
        sequence_id=args.seq,
        reference_source=args.reference_source,
        zoom=args.zoom,
        matcher=args.matcher,
        modes=tuple(args.modes or DEFAULT_MODES),
        max_frames=args.max_frames,
        camera_frames=args.camera_frames,
        camera_fps=args.camera_fps,
        result_root=args.result_root,
        search_radius_m=args.search_radius_m,
        max_search_radius_m=args.max_search_radius_m,
        top_k=args.top_k,
        use_gate=args.use_gate,
        gate_select=args.gate_select,
        query_preprocess=args.query_preprocess,
        lightglue_verify=args.lightglue_verify,
        include_match_debug=args.include_match_debug,
        high_rate_backend=args.high_rate_backend,
        high_rate_match_interval=args.high_rate_match_interval,
        fusion_gate_k=args.fusion_gate_k,
        low_rate_every_n=args.low_rate_every_n,
        low_rate_uncertainty_m=args.low_rate_uncertainty_m,
        low_rate_run_on_loss=args.low_rate_run_on_loss,
        rebuild=args.rebuild,
        report_path=args.report,
    )
    report = run_datatest_automation(options)

    print("\n=== DataTest Automated Check ===")
    print(f"camera: {'PASS' if report.camera.passed else 'FAIL'} "
          f"({report.camera.checked_frames}/{report.camera.requested_frames} frames, "
          f"mean decode {report.camera.mean_decode_ms:.1f} ms)"
          if report.camera.mean_decode_ms is not None
          else f"camera: {'PASS' if report.camera.passed else 'FAIL'}")
    for mode in report.modes:
        if mode.error:
            print(f"{mode.mode}: FAIL ({mode.error})")
        else:
            cep = "n/a" if mode.cep50_m is None else f"{mode.cep50_m:.1f} m"
            print(f"{mode.mode}: {'PASS' if mode.passed else 'FAIL'} "
                  f"({mode.evaluated_frames}/{mode.n_frames} frames, CEP50 {cep})")
    print(f"report -> {report.report_path}")
    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
