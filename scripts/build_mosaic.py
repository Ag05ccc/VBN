#!/usr/bin/env python3
"""
Build and save the tile mosaic.

Usage:
    python scripts/build_mosaic.py
    python scripts/build_mosaic.py --out data/mosaic.png
"""

import argparse
import logging
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).parent.parent))

from vns.tiles.database import TileDatabase
from vns.simulation.mosaic import TileMosaic

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)-8s  %(message)s",
                    datefmt="%H:%M:%S")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--out", type=Path, default=Path("data/mosaic.png"))
    args = p.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    db = TileDatabase(cfg["database"]["path"])
    zoom = cfg["tiles"]["zoom"]

    mosaic = TileMosaic.build(db, zoom=zoom)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    mosaic.save(args.out)

    print(f"Mosaic: {mosaic.width}×{mosaic.height} px  GSD={mosaic.gsd_m:.3f} m/px")
    print(f"Saved → {args.out}")


if __name__ == "__main__":
    main()
