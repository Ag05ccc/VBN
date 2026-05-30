#!/usr/bin/env python3
"""
Day 4 demo: Query the FAISS index with a tile image to verify the full pipeline.

Given an image path (e.g. one of the downloaded tiles), extract its DINOv2
embedding and find the top-k nearest tiles in the index, then print the
estimated GPS location vs the true GPS location.

Usage:
    python scripts/query_demo.py --image data/tiles/17/20971/50690.png
    python scripts/query_demo.py --image data/tiles/17/20971/50690.png --top-k 3
"""

import argparse
import logging
import sys
from pathlib import Path

import yaml
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent.parent))

from vns.features.extractor import DINOv2Extractor
from vns.matching.faiss_index import FaissIndex
from vns.tiles.database import TileDatabase
from vns.tiles.utils import lat_lon_to_tile
from vns.core.geo import haversine_m

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Query the VNS tile index with an image.")
    p.add_argument("--image", required=True, type=Path, help="Query image path")
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--model", help="DINOv2 model name")
    p.add_argument("--device", choices=["auto", "cuda", "cpu"])
    p.add_argument("--index-path", type=Path)
    p.add_argument("--metadata-path", type=Path)
    p.add_argument("--db-path", type=Path)
    return p.parse_args()


def main() -> None:
    args = parse_args()

    cfg: dict = {}
    if Path(args.config).exists():
        with open(args.config) as f:
            cfg = yaml.safe_load(f)

    feat_cfg  = cfg.get("features", {})
    match_cfg = cfg.get("matching", {})
    db_cfg    = cfg.get("database", {})
    tile_cfg  = cfg.get("tiles", {})

    model_name    = args.model        or feat_cfg.get("model", "dinov2_vitb14")
    device        = args.device       or feat_cfg.get("device", "auto")
    top_k         = args.top_k        or match_cfg.get("top_k", 5)
    index_path    = args.index_path   or Path(match_cfg.get("index_path", "data/faiss.index"))
    metadata_path = args.metadata_path or Path(match_cfg.get("metadata_path", "data/faiss_metadata.npy"))
    db_path       = args.db_path      or Path(db_cfg.get("path", "data/tile_db.sqlite"))
    zoom          = tile_cfg.get("zoom", 17)

    if not args.image.exists():
        logger.error("Query image not found: %s", args.image)
        sys.exit(1)

    # Load index
    faiss_index = FaissIndex()
    faiss_index.load(index_path, metadata_path)
    logger.info("Index loaded: %d vectors", faiss_index.ntotal)

    # Load query image and extract embedding
    extractor = DINOv2Extractor(model_name=model_name, device=device)
    query_img = Image.open(args.image).convert("RGB")
    query_emb = extractor.extract_one(query_img)

    # Query
    matches = faiss_index.query(query_emb, top_k=top_k)

    # Try to get true GPS from DB (if the query image is a known tile)
    true_lat, true_lon = None, None
    db = TileDatabase(db_path)
    # Parse tile coords from path: .../zoom/x/y.ext
    parts = args.image.parts
    try:
        ty = int(args.image.stem)
        tx = int(parts[-2])
        tz = int(parts[-3])
        tile_row = db.get_tile(tz, tx, ty)
        if tile_row:
            true_lat = tile_row["lat_center"]
            true_lon = tile_row["lon_center"]
    except (ValueError, IndexError):
        pass

    # Print results
    print(f"\nQuery: {args.image}")
    if true_lat is not None:
        print(f"True location:  lat={true_lat:.6f}  lon={true_lon:.6f}")
    print(f"\nTop-{top_k} matches:")
    print(f"{'Rank':<6} {'tile_id':<10} {'lat_center':<14} {'lon_center':<14} {'L2 dist':<12}", end="")
    if true_lat is not None:
        print(f"  {'error (m)':>10}", end="")
    print()
    print("-" * (60 + (12 if true_lat is not None else 0)))

    for m in matches:
        err_str = ""
        if true_lat is not None:
            err_m = haversine_m(true_lat, true_lon, m["lat_center"], m["lon_center"])
            err_str = f"  {err_m:>10.1f}"
        print(
            f"{m['rank']:<6} {m['tile_id']:<10} {m['lat_center']:<14.6f} "
            f"{m['lon_center']:<14.6f} {m['distance']:<12.4f}{err_str}"
        )

    if matches:
        best = matches[0]
        print(f"\nBest estimate: lat={best['lat_center']:.6f}  lon={best['lon_center']:.6f}")
        if true_lat is not None:
            err_m = haversine_m(true_lat, true_lon, best["lat_center"], best["lon_center"])
            print(f"Error vs true:  {err_m:.1f} m")


if __name__ == "__main__":
    main()
