"""Satellite tile downloader (Esri World Imagery / OSM XYZ tiles)."""

from __future__ import annotations

import time
import logging
from pathlib import Path

import requests
from PIL import Image
import io

from .utils import tiles_for_bbox, tile_center_lat_lon, tile_count_for_bbox

logger = logging.getLogger(__name__)

TILE_SOURCES: dict[str, str] = {
    # Free, no API key required — Esri World Imagery satellite
    "esri": "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
    # OpenStreetMap (road map, not satellite — useful for testing)
    "osm": "https://tile.openstreetmap.org/{z}/{x}/{y}.png",
    # Stadia (requires API key in production)
    "stadia_satellite": "https://tiles.stadiamaps.com/tiles/alidade_satellite/{z}/{x}/{y}.jpg",
}

_SESSION = requests.Session()
_SESSION.headers.update({
    "User-Agent": "VNS-Prototype/0.1 (research; contact: vns@example.com)"
})


def _tile_url(source: str, z: int, x: int, y: int) -> str:
    template = TILE_SOURCES.get(source)
    if template is None:
        raise ValueError(f"Unknown tile source '{source}'. Available: {list(TILE_SOURCES)}")
    return template.format(z=z, x=x, y=y)


def _tile_path(output_dir: Path, zoom: int, x: int, y: int, fmt: str) -> Path:
    return output_dir / str(zoom) / str(x) / f"{y}.{fmt}"


def download_tile(
    zoom: int,
    x: int,
    y: int,
    output_dir: Path,
    source: str = "esri",
    image_format: str = "png",
    overwrite: bool = False,
) -> Path | None:
    """Download a single tile and save to disk. Returns path or None on failure."""
    dest = _tile_path(output_dir, zoom, x, y, image_format)
    if dest.exists() and not overwrite:
        return dest

    dest.parent.mkdir(parents=True, exist_ok=True)
    url = _tile_url(source, zoom, x, y)

    try:
        resp = _SESSION.get(url, timeout=15)
        resp.raise_for_status()
        # Validate it's an actual image
        img = Image.open(io.BytesIO(resp.content))
        img.verify()
        dest.write_bytes(resp.content)
        return dest
    except requests.RequestException as e:
        logger.warning("Failed to download tile z=%d x=%d y=%d: %s", zoom, x, y, e)
        return None
    except Exception as e:
        logger.warning("Invalid image for tile z=%d x=%d y=%d: %s", zoom, x, y, e)
        return None


def download_tiles(
    lat_min: float,
    lat_max: float,
    lon_min: float,
    lon_max: float,
    zoom: int,
    output_dir: Path | str,
    source: str = "esri",
    image_format: str = "png",
    delay: float = 0.1,
    overwrite: bool = False,
) -> list[dict]:
    """
    Download all satellite tiles covering a bounding box.

    Returns a list of dicts with tile metadata (zoom, tx, ty, lat_center,
    lon_center, image_path) for successfully downloaded tiles.
    """
    output_dir = Path(output_dir)
    total = tile_count_for_bbox(lat_min, lat_max, lon_min, lon_max, zoom)
    logger.info("Downloading %d tiles (zoom=%d, source=%s)", total, zoom, source)

    results: list[dict] = []
    downloaded = 0
    skipped = 0

    for x, y in tiles_for_bbox(lat_min, lat_max, lon_min, lon_max, zoom):
        dest = _tile_path(output_dir, zoom, x, y, image_format)
        if dest.exists() and not overwrite:
            skipped += 1
            lat_c, lon_c = tile_center_lat_lon(x, y, zoom)
            results.append({
                "zoom": zoom, "tx": x, "ty": y,
                "lat_center": lat_c, "lon_center": lon_c,
                "image_path": str(dest),
            })
            continue

        path = download_tile(zoom, x, y, output_dir, source, image_format, overwrite)
        if path is not None:
            lat_c, lon_c = tile_center_lat_lon(x, y, zoom)
            results.append({
                "zoom": zoom, "tx": x, "ty": y,
                "lat_center": lat_c, "lon_center": lon_c,
                "image_path": str(path),
            })
            downloaded += 1
            if delay > 0:
                time.sleep(delay)

    logger.info("Done: %d downloaded, %d already cached, %d failed",
                downloaded, skipped, total - downloaded - skipped)
    return results
