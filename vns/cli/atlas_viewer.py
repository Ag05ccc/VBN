"""CLI compatibility launcher for the Atlas map GUI."""

from __future__ import annotations

import argparse
import runpy
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
ATLAS_ROOT = REPO_ROOT / "Atlas"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Launch the Atlas map GUI.",
        epilog=(
            "All remaining arguments are forwarded to Atlas, for example: "
            "vns-atlas-viewer --port 8080 --no-browser"
        ),
    )
    parser.add_argument(
        "--atlas-root",
        default=str(ATLAS_ROOT),
        help="Path to the Atlas project root.",
    )
    args, atlas_args = parser.parse_known_args()
    args.atlas_args = atlas_args
    return args


def main() -> None:
    args = parse_args()
    atlas_root = Path(args.atlas_root).resolve()
    atlas_viewer = atlas_root / "scripts" / "tile_viewer.py"

    if not atlas_viewer.exists():
        raise SystemExit(f"Atlas tile viewer not found: {atlas_viewer}")

    forwarded_args = args.atlas_args
    if forwarded_args and forwarded_args[0] == "--":
        forwarded_args = forwarded_args[1:]

    sys.path.insert(0, str(atlas_root))
    sys.argv = [str(atlas_viewer), *forwarded_args]
    runpy.run_path(str(atlas_viewer), run_name="__main__")


if __name__ == "__main__":
    main()
