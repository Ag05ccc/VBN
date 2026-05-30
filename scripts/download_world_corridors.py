#!/usr/bin/env python3
"""Download 500km+ flight corridors from 8 world regions at zoom 14."""

import logging
import sys
import time
from pathlib import Path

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

ZOOM = 14
OUTPUT_DIR = Path("data/tiles")
DB_PATH = Path("data/tile_db.sqlite")
SOURCE = "esri"
DELAY = 0.05  # faster for bulk download

# 500km+ corridors across diverse world regions
CORRIDORS = [
    # (name, lat_min, lat_max, lon_min, lon_max, description)
    ("turkey",  38.57, 38.73, 34.00, 39.80, "Cappadocia → Euphrates, 504km, plateau+mountains+river"),
    ("alps",    46.62, 46.78,  6.10, 12.50, "Geneva → Innsbruck, 489km, lakes+mountains+valleys"),
    ("italy",   43.32, 43.48, 11.00, 16.50, "Florence → Adriatic, 445km, farmland+hills+coast"),
    ("morocco", 31.43, 31.57, -8.00, -2.50, "Atlantic coast → Sahara, 522km, coast+atlas+desert"),
    ("namibia",-23.57,-23.43, 14.50, 20.00, "Skeleton Coast → Kalahari, 561km, dunes+savanna"),
    ("usa_sw",  36.12, 36.28,-112.50,-106.50,"Grand Canyon → Monument Valley, 539km, canyon+desert+mesa"),
    ("peru",   -13.57,-13.43, -76.50,-70.50, "Pacific coast → Andes → Amazon, 649km, coast+mountain+jungle"),
    ("japan",   35.92, 36.08, 136.50, 142.00,"Sea of Japan → Pacific, 495km, mountains+farms+coast"),
]


def main():
    db = TileDatabase(DB_PATH)
    total_downloaded = 0
    t0 = time.time()

    logger.info("=" * 70)
    logger.info("WORLD CORRIDORS DOWNLOAD — %d regions, zoom %d", len(CORRIDORS), ZOOM)
    logger.info("=" * 70)

    for name, lat_min, lat_max, lon_min, lon_max, desc in CORRIDORS:
        center_lat = (lat_min + lat_max) / 2
        dist_km = abs(lon_max - lon_min) * 111.32 * __import__("math").cos(__import__("math").radians(center_lat))
        n_tiles = tile_count_for_bbox(lat_min, lat_max, lon_min, lon_max, ZOOM)
        gsd = meters_per_pixel(center_lat, ZOOM)

        logger.info("")
        logger.info("— %s — %s", name.upper(), desc)
        logger.info("  Bbox: [%.2f,%.2f] x [%.2f,%.2f]  %d tiles  %.0fkm  %.1f m/px",
                     lat_min, lat_max, lon_min, lon_max, n_tiles, dist_km, gsd)

        results = download_tiles(
            lat_min=lat_min, lat_max=lat_max,
            lon_min=lon_min, lon_max=lon_max,
            zoom=ZOOM,
            output_dir=OUTPUT_DIR,
            source=SOURCE,
            image_format="png",
            delay=DELAY,
            overwrite=False,
        )

        if results:
            db.insert_tiles(results)
            total_downloaded += len(results)
            logger.info("  Done: %d tiles → DB total: %d", len(results), db.count())
        else:
            logger.warning("  FAILED: no tiles for %s", name)

    elapsed = time.time() - t0
    logger.info("")
    logger.info("=" * 70)
    logger.info("ALL DONE in %.1f min", elapsed / 60)
    logger.info("  Processed: %d  Total in DB: %d", total_downloaded, db.count())
    logger.info("=" * 70)


if __name__ == "__main__":
    main()
