"""CLI: ``python -m vns.datatest`` -- run a real-flight DataTest on a dataset.

Examples
--------
    # Smoke (few frames, full-ortho reference cached once) on UAV-VisLoc AOI 03:
    python -m vns.datatest --dataset uav_visloc \
        --root data/datasets/uav_visloc_sample/extracted --seq 03 --smoke

    # Full sequence:
    python -m vns.datatest --dataset uav_visloc \
        --root data/datasets/uav_visloc/extracted --seq 02 --zoom 15
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from vns.datatest.config import DataTestConfig
from vns.datatest.runner import run_datatest


def _fmt(v: object, suffix: str = "") -> str:
    if v is None:
        return "n/a"
    if isinstance(v, float):
        return f"{v:.3f}{suffix}"
    return f"{v}{suffix}"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="python -m vns.datatest", description=__doc__)
    p.add_argument("--dataset", default="uav_visloc", choices=["uav_visloc", "aerial_vl"])
    p.add_argument("--root", type=Path, default=Path("data/datasets/uav_visloc_sample/extracted"),
                   help="Extracted dataset root the adapter parses.")
    p.add_argument("--seq", default=None, help="Sequence/AOI id (e.g. 03). Default: first found.")
    p.add_argument("--zoom", type=int, default=15, help="Reference tile zoom (z15 ~ 4 m/px sweet spot).")
    p.add_argument("--matcher", default="faiss", choices=["faiss", "template", "patch", "lightglue"])
    p.add_argument("--work-dir", type=Path, default=None, help="Override per-run artifact dir.")

    p.add_argument("--max-frames", type=int, default=None, help="Cap query frames.")
    p.add_argument("--frame-stride", type=int, default=1, help="Replay every Nth frame.")
    p.add_argument("--smoke", action="store_true",
                   help="Fast end-to-end check: first 60 contiguous frames (dense -> gating works).")
    p.add_argument("--rebuild", action="store_true", help="Force re-tile + re-extract + re-index.")

    p.add_argument("--no-gate", dest="use_gate", action="store_false",
                   help="Disable tracking spatial gate (pure per-frame global relocalization).")
    p.add_argument("--gate-conf-threshold", type=float, default=10.0,
                   help="SpatialGate confidence threshold (high ~ off; tune down to reject weak matches).")
    p.set_defaults(use_gate=True)

    p.add_argument("--lightglue-verify", action="store_true", help="Enable FAISS+LightGlue sub-tile refine.")
    p.add_argument("--verify-fine-zoom", action="store_true",
                   help="Verify each candidate against a FINER reference (dataset ortho re-tiled at "
                        "--verify-reference-zoom, default zoom+2) so LightGlue has enough texture. "
                        "Requires --lightglue-verify and reference_source=dataset_ortho.")
    p.add_argument("--verify-reference-zoom", type=int, default=None,
                   help="Finer zoom for --verify-fine-zoom (default: --zoom + 2).")
    p.add_argument("--match-gsd", action="store_true", help="Resample crops to camera GSD before LightGlue.")
    p.add_argument("--fov", type=float, default=60.0)
    p.add_argument("--alt", type=float, default=466.0, help="Fallback altitude (m) when frame has none.")
    p.add_argument("--search-radius-m", type=float, default=2000.0)
    p.add_argument("--top-k", type=int, default=10)
    p.add_argument("--max-cep90-m", type=float, default=None,
                   help="Grade each sequence against this CEP90 floor; else sanity-only.")
    p.add_argument("--map", dest="make_map", action="store_true",
                   help="Write a standalone Leaflet HTML map (GT track vs estimates) to the work dir.")
    p.add_argument("-v", "--verbose", action="store_true")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    max_frames = args.max_frames
    frame_stride = args.frame_stride
    if args.smoke:
        # Dense contiguous chunk so the tracking gate's frames overlap.
        max_frames = max_frames or 60

    cfg = DataTestConfig(
        dataset=args.dataset,
        dataset_root=args.root,
        sequence_id=args.seq,
        zoom=args.zoom,
        work_dir=args.work_dir,
        matcher=args.matcher,
        fov_deg=args.fov,
        default_alt_m=args.alt,
        search_radius_m=args.search_radius_m,
        top_k=args.top_k,
        max_cep90_m=args.max_cep90_m,
        lightglue_verify=args.lightglue_verify,
        verify_fine_zoom=args.verify_fine_zoom,
        verify_reference_zoom=args.verify_reference_zoom,
        match_gsd=args.match_gsd,
        use_gate=args.use_gate,
        gate_conf_threshold=args.gate_conf_threshold,
        max_frames=max_frames,
        frame_stride=frame_stride,
        rebuild=args.rebuild,
    )

    res = run_datatest(cfg)

    print(f"\n=== DataTest: {res.dataset} / seq {res.sequence_id} ===")
    print(f"reference tiles (z{cfg.zoom}): {res.n_tiles}   query frames: {res.n_frames}")
    print(f"bbox (lat_min,lat_max,lon_min,lon_max): {res.bbox}")
    print(f"evaluated frames: {res.evaluated_frames}")
    print(f"CEP50: {_fmt(res.cep50_m, ' m')}   CEP90: {_fmt(res.cep90_m, ' m')}   "
          f"held_rate: {_fmt(res.held_rate)}")
    print(f"passed (sanity): {res.passed}")
    print(f"result JSON -> {res.result_json}")

    if args.make_map:
        from vns.datatest.visualize import render_datatest_map

        gate_tag = "gated" if cfg.use_gate else "ungated"
        out = cfg.work_dir / f"datatest_map_{gate_tag}.html"
        stats = {
            "frames": res.n_frames,
            "CEP50": _fmt(res.cep50_m, "m"),
            "CEP90": _fmt(res.cep90_m, "m"),
            "held": _fmt(res.held_rate),
            "mode": gate_tag,
        }
        path = render_datatest_map(
            res.events, res.bbox, out,
            title=f"DataTest {res.dataset}/{res.sequence_id}", stats=stats,
        )
        print(f"map -> {path}")
    return 0 if res.passed else 1


if __name__ == "__main__":
    sys.exit(main())
