"""Slice a north-up satellite ortho into Web-Mercator tiles (the only new logic).

A real dataset (UAV-VisLoc, AerialVL, ...) ships ONE big georeferenced ortho per
sequence (e.g. ``satellite03.tif``, 35092x24308). The proven matcher localizes
against a :class:`~vns.simulation.mosaic.TileMosaic` built from a
:class:`~vns.tiles.database.TileDatabase` of z-tiles. This module bridges the
two: it cuts the ortho into z<zoom> tiles geo-referenced by the ortho's bbox and
inserts them with the EXISTING ``TileDatabase.insert_tiles`` -- after which the
EXISTING ``TileMosaic.build`` + ``extract_tile_features`` + ``build_faiss_index``
pipeline runs unmodified.

Why bbox + PIL, not a GeoTIFF geotransform: rasterio/GDAL is not installed, and
the dataset's georeference is the range-CSV / map-filename bbox anyway. The ortho
is treated as a north-up, axis-aligned image spanning exactly that bbox; each
tile's ground extent is mapped to ortho pixels by LINEAR interpolation across the
bbox. Web-Mercator's nonlinearity over a single sequence's lat span is sub-pixel
at z15 -- acceptable for a benchmark, and the tile GEO-CENTER (the value the
FAISS match returns) is always computed exactly via the tile math.

Partial edge tiles (extending past the ortho) are padded to the full tile ground
extent before resizing, so their pixel SCALE matches interior tiles (no stretch).
"""

from __future__ import annotations

import logging
from pathlib import Path

from PIL import Image

from vns.tiles.database import TileDatabase
from vns.tiles.utils import tile_bbox, tile_center_lat_lon, tiles_for_bbox

logger = logging.getLogger(__name__)

TILE_PX = 256  # must match vns.simulation.mosaic.TILE_PX

# Skip tiles whose visible (in-ortho) area is below this fraction of a full tile
# -- avoids inserting near-empty slivers at the ortho boundary.
_MIN_VISIBLE_FRACTION = 0.10


def ingest_ortho(
    ortho_path: str | Path,
    bbox: tuple[float, float, float, float],
    zoom: int,
    db: TileDatabase,
    tiles_out_dir: str | Path,
    *,
    subwindow: tuple[float, float, float, float] | None = None,
) -> int:
    """Tile ``ortho_path`` into z<zoom> PNGs and insert them into ``db``.

    Parameters
    ----------
    ortho_path : the shipped satellite ortho (north-up, spans ``bbox``).
    bbox       : ``(lat_min, lat_max, lon_min, lon_max)`` -- the ortho's full
                 geographic extent.
    zoom       : target Web-Mercator zoom.
    db         : destination tile DB (UPSERT on (zoom,tx,ty) -> idempotent).
    tiles_out_dir : where tile PNGs are written (``<dir>/<zoom>/<tx>/<ty>.png``).
    subwindow  : optional ``(lat_min,lat_max,lon_min,lon_max)`` to tile only a
                 central region (smoke runs) instead of the whole ortho.

    Returns the number of tiles inserted.
    """
    ortho_path = Path(ortho_path)
    tiles_out_dir = Path(tiles_out_dir)
    lat_min, lat_max, lon_min, lon_max = bbox
    if not (lat_max > lat_min and lon_max > lon_min):
        raise ValueError(f"ingest_ortho: invalid bbox {bbox!r} (need lat_max>lat_min, lon_max>lon_min)")

    region = subwindow if subwindow is not None else bbox
    r_lat_min, r_lat_max, r_lon_min, r_lon_max = region

    # The 850MP ortho exceeds PIL's default decompression-bomb cap; lift it.
    prev_cap = Image.MAX_IMAGE_PIXELS
    Image.MAX_IMAGE_PIXELS = None
    try:
        img = Image.open(ortho_path).convert("RGB")
        W, H = img.size  # PIL size is (width, height)

        def lon_to_px(lon: float) -> float:
            return (lon - lon_min) / (lon_max - lon_min) * W

        def lat_to_py(lat: float) -> float:
            # y inverted: lat_max maps to py=0 (top).
            return (lat_max - lat) / (lat_max - lat_min) * H

        tiles_meta: list[dict] = []
        for tx, ty in tiles_for_bbox(r_lat_min, r_lat_max, r_lon_min, r_lon_max, zoom):
            t_lat_min, t_lat_max, t_lon_min, t_lon_max = tile_bbox(tx, ty, zoom)

            # Full tile ground extent in ortho-pixel space (may exceed [0,W]/[0,H]).
            fx0, fx1 = lon_to_px(t_lon_min), lon_to_px(t_lon_max)
            fy0, fy1 = lat_to_py(t_lat_max), lat_to_py(t_lat_min)  # top, bottom
            full_w = fx1 - fx0
            full_h = fy1 - fy0
            if full_w <= 1 or full_h <= 1:
                continue

            # Visible (clamped) region actually present in the ortho.
            L = max(0, int(round(fx0)))
            R = min(W, int(round(fx1)))
            T = max(0, int(round(fy0)))
            B = min(H, int(round(fy1)))
            if R - L < 2 or B - T < 2:
                continue  # tile lies (almost) entirely outside the ortho
            if ((R - L) * (B - T)) < _MIN_VISIBLE_FRACTION * (full_w * full_h):
                continue  # too little of this tile is covered by the ortho

            crop = img.crop((L, T, R, B))

            # Pad the clamped crop back to the FULL tile ground extent so the
            # pixel scale matches interior tiles (no stretch from partial tiles).
            full_wi, full_hi = max(1, int(round(full_w))), max(1, int(round(full_h)))
            if (R - L, B - T) == (full_wi, full_hi):
                canvas = crop
            else:
                canvas = Image.new("RGB", (full_wi, full_hi), (0, 0, 0))
                canvas.paste(crop, (max(0, L - int(round(fx0))), max(0, T - int(round(fy0)))))

            tile_img = canvas.resize((TILE_PX, TILE_PX), Image.LANCZOS)

            tile_path = tiles_out_dir / str(zoom) / str(tx) / f"{ty}.png"
            tile_path.parent.mkdir(parents=True, exist_ok=True)
            tile_img.save(tile_path)

            lat_c, lon_c = tile_center_lat_lon(tx, ty, zoom)
            tiles_meta.append(
                {
                    "zoom": int(zoom),
                    "tx": int(tx),
                    "ty": int(ty),
                    "lat_center": float(lat_c),
                    "lon_center": float(lon_c),
                    "image_path": str(tile_path),
                }
            )
    finally:
        Image.MAX_IMAGE_PIXELS = prev_cap

    if tiles_meta:
        db.insert_tiles(tiles_meta)
    logger.info(
        "ingest_ortho: %d z%d tiles from %s -> %s",
        len(tiles_meta), zoom, ortho_path.name, tiles_out_dir,
    )
    return len(tiles_meta)
