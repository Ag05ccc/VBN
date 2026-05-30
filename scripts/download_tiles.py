#!/usr/bin/env python3
"""
Day 1-2: Download satellite tiles for an area of interest.

Usage:
    python scripts/download_tiles.py
    python scripts/download_tiles.py --config config.yaml
    python scripts/download_tiles.py --lat-min 37.77 --lat-max 37.79 \
                                     --lon-min -122.42 --lon-max -122.40 \
                                     --zoom 17
"""

import argparse
import logging
import sys
from pathlib import Path

import yaml

# Make the vns package importable when running from the repo root
sys.path.insert(0, str(Path(__file__).parent.parent))

from vns.tiles.downloader import download_tiles
from vns.tiles.database import TileDatabase
from vns.tiles.utils import tile_count_for_bbox, meters_per_pixel

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Download satellite tiles for VNS.")
    p.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    p.add_argument("--lat-min", type=float)
    p.add_argument("--lat-max", type=float)
    p.add_argument("--lon-min", type=float)
    p.add_argument("--lon-max", type=float)
    p.add_argument("--zoom", type=int)
    p.add_argument("--source", choices=["esri", "osm", "stadia_satellite"])
    p.add_argument("--output-dir", type=Path)
    p.add_argument("--db-path", type=Path)
    p.add_argument("--delay", type=float, help="Seconds between requests")
    p.add_argument("--overwrite", action="store_true", help="Re-download existing tiles")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    # Load config
    cfg: dict = {}
    config_path = Path(args.config)
    if config_path.exists():
        with open(config_path) as f:
            cfg = yaml.safe_load(f)
    elif args.config != "config.yaml":
        logger.error("Config not found: %s", args.config)
        sys.exit(1)

    aoi = cfg.get("area_of_interest", {})
    tile_cfg = cfg.get("tiles", {})
    db_cfg = cfg.get("database", {})

    lat_min = args.lat_min or aoi.get("lat_min")
    lat_max = args.lat_max or aoi.get("lat_max")
    lon_min = args.lon_min or aoi.get("lon_min")
    lon_max = args.lon_max or aoi.get("lon_max")
    zoom    = args.zoom   or tile_cfg.get("zoom", 17)
    source  = args.source or tile_cfg.get("source", "esri")
    delay   = args.delay  if args.delay is not None else tile_cfg.get("download_delay", 0.1)
    output_dir = args.output_dir or Path(tile_cfg.get("output_dir", "data/tiles"))
    db_path    = args.db_path    or Path(db_cfg.get("path", "data/tile_db.sqlite"))
    image_fmt  = tile_cfg.get("image_format", "png")

    if None in (lat_min, lat_max, lon_min, lon_max):
        logger.error("Bounding box not specified. Provide --lat/lon args or configure config.yaml")
        sys.exit(1)

    center_lat = (lat_min + lat_max) / 2
    gsd = meters_per_pixel(center_lat, zoom)
    n_tiles = tile_count_for_bbox(lat_min, lat_max, lon_min, lon_max, zoom)

    logger.info("Area: lat [%.4f, %.4f]  lon [%.4f, %.4f]", lat_min, lat_max, lon_min, lon_max)
    logger.info("Zoom: %d  (~%.1f m/px GSD)  Tiles: %d", zoom, gsd, n_tiles)
    logger.info("Source: %s  →  %s", source, output_dir)

    # Download
    results = download_tiles(
        lat_min=lat_min, lat_max=lat_max,
        lon_min=lon_min, lon_max=lon_max,
        zoom=zoom,
        output_dir=output_dir,
        source=source,
        image_format=image_fmt,
        delay=delay,
        overwrite=args.overwrite,
    )

    if not results:
        logger.error("No tiles downloaded.")
        sys.exit(1)

    # Persist to database
    db = TileDatabase(db_path)
    db.insert_tiles(results)
    logger.info("Inserted %d tiles into %s", len(results), db_path)
    logger.info("Total tiles in DB: %d", db.count())


if __name__ == "__main__":
    main()
