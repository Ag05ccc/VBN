"""
Tile mosaic — stitch downloaded tiles into a single georeferenced image.

Coordinate system
-----------------
Mosaic pixel (px, py) maps to a specific lat/lon via the standard Web Mercator
XYZ tile math.  Top-left pixel corresponds to the NW corner of the
top-left tile in the grid.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
from PIL import Image

from vns.tiles.database import TileDatabase
from vns.tiles.utils import tile_to_lat_lon, lat_lon_to_tile

logger = logging.getLogger(__name__)

TILE_PX = 256  # pixels per tile side


class TileMosaic:
    """
    Georeferenced mosaic built from a TileDatabase.

    Attributes
    ----------
    image   : np.ndarray  (H, W, 3) uint8
    zoom    : int
    tx_min, ty_min : top-left tile indices
    gsd_m   : ground sampling distance in metres/pixel at mosaic centre latitude
    """

    def __init__(
        self,
        image: np.ndarray,
        zoom: int,
        tx_min: int,
        ty_min: int,
        gsd_m: float,
    ) -> None:
        self.image   = image
        self.zoom    = zoom
        self.tx_min  = tx_min
        self.ty_min  = ty_min
        self.gsd_m   = gsd_m
        self.height, self.width = image.shape[:2]

    # ------------------------------------------------------------------
    # Factory

    @classmethod
    def build(cls, db: TileDatabase, zoom: int,
              bounds: tuple[float, float, float, float] | None = None) -> "TileMosaic":
        """Stitch tiles at *zoom* from *db* into a single image.

        bounds: optional (lat_min, lat_max, lon_min, lon_max) to filter tiles.
        """
        tiles = db.get_all_tiles(zoom=zoom)
        if bounds is not None:
            lat_min, lat_max, lon_min, lon_max = bounds
            margin = 0.01  # small margin to avoid edge clipping
            tiles = [t for t in tiles
                     if lat_min - margin <= t["lat_center"] <= lat_max + margin
                     and lon_min - margin <= t["lon_center"] <= lon_max + margin]
        if not tiles:
            available = _available_zoom_summary(db)
            raise ValueError(
                f"No tiles at zoom={zoom} in database (bounds={bounds}). "
                f"Available zooms: {available or 'none'}. "
                "Update the config AOI/zoom or download matching tiles in Atlas."
            )

        tx_min = min(t["tx"] for t in tiles)
        tx_max = max(t["tx"] for t in tiles)
        ty_min = min(t["ty"] for t in tiles)
        ty_max = max(t["ty"] for t in tiles)

        cols = tx_max - tx_min + 1
        rows = ty_max - ty_min + 1
        H = rows * TILE_PX
        W = cols * TILE_PX

        logger.info(
            "Building mosaic: %d×%d tiles → %d×%d px",
            cols, rows, W, H,
        )

        canvas = np.zeros((H, W, 3), dtype=np.uint8)

        missing = 0
        for tile in tiles:
            px = (tile["tx"] - tx_min) * TILE_PX
            py = (tile["ty"] - ty_min) * TILE_PX
            try:
                img = Image.open(tile["image_path"]).convert("RGB")
                arr = np.asarray(img)
                if arr.shape != (TILE_PX, TILE_PX, 3):
                    arr = np.asarray(img.resize((TILE_PX, TILE_PX)))
                canvas[py : py + TILE_PX, px : px + TILE_PX] = arr
            except Exception as e:
                logger.warning("Skipping tile (%d,%d): %s", tile["tx"], tile["ty"], e)
                missing += 1

        if missing:
            logger.warning("%d / %d tiles missing from mosaic", missing, len(tiles))

        # GSD at mosaic centre latitude
        import math
        lat_centre = sum(t["lat_center"] for t in tiles) / len(tiles)
        gsd_m = 40_075_016.686 * math.cos(math.radians(lat_centre)) / (TILE_PX * 2 ** zoom)

        logger.info("Mosaic ready: %d×%d px, GSD=%.3f m/px", W, H, gsd_m)
        return cls(canvas, zoom, tx_min, ty_min, gsd_m)

    # ------------------------------------------------------------------
    # Coordinate helpers

    def latlon_to_pixel(self, lat: float, lon: float) -> tuple[float, float]:
        """Return fractional mosaic pixel (px, py) for a lat/lon."""
        import math
        n = 2 ** self.zoom
        px = (lon + 180.0) / 360.0 * n * TILE_PX - self.tx_min * TILE_PX
        lat_rad = math.radians(lat)
        py = (1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n * TILE_PX - self.ty_min * TILE_PX
        return px, py

    def pixel_to_latlon(self, px: float, py: float) -> tuple[float, float]:
        """Return lat/lon for a mosaic pixel coordinate."""
        import math
        n = 2 ** self.zoom
        tile_x = (px + self.tx_min * TILE_PX) / TILE_PX
        tile_y = (py + self.ty_min * TILE_PX) / TILE_PX
        lon = tile_x / n * 360.0 - 180.0
        lat = math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * tile_y / n))))
        return lat, lon

    def in_bounds(self, lat: float, lon: float) -> bool:
        px, py = self.latlon_to_pixel(lat, lon)
        return 0 <= px < self.width and 0 <= py < self.height

    def save(self, path: Path | str) -> None:
        Image.fromarray(self.image).save(str(path))
        logger.info("Saved mosaic → %s  (%d×%d px)", path, self.width, self.height)


def _available_zoom_summary(db: TileDatabase) -> str:
    counts: dict[int, int] = {}
    for tile in db.get_all_tiles():
        zoom = int(tile["zoom"])
        counts[zoom] = counts.get(zoom, 0) + 1
    return ", ".join(f"z{zoom}={count}" for zoom, count in sorted(counts.items()))
