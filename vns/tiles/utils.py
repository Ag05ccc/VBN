"""Tile coordinate math: lat/lon <-> XYZ (Slippy Map / Web Mercator)."""
from __future__ import annotations

import math
from typing import Generator


def lat_lon_to_tile(lat: float, lon: float, zoom: int) -> tuple[int, int]:
    """Convert WGS84 lat/lon to XYZ tile indices at a given zoom level."""
    n = 2 ** zoom
    x = int((lon + 180.0) / 360.0 * n)
    lat_rad = math.radians(lat)
    y = int((1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n)
    # Clamp to valid range
    x = max(0, min(n - 1, x))
    y = max(0, min(n - 1, y))
    return x, y


def tile_to_lat_lon(x: int, y: int, zoom: int) -> tuple[float, float]:
    """Return the lat/lon of the NW corner of tile (x, y, zoom)."""
    n = 2 ** zoom
    lon = x / n * 360.0 - 180.0
    lat_rad = math.atan(math.sinh(math.pi * (1.0 - 2.0 * y / n)))
    lat = math.degrees(lat_rad)
    return lat, lon


def tile_bbox(x: int, y: int, zoom: int) -> tuple[float, float, float, float]:
    """Return (lat_min, lat_max, lon_min, lon_max) bounding box of a tile."""
    lat_nw, lon_nw = tile_to_lat_lon(x, y, zoom)
    lat_se, lon_se = tile_to_lat_lon(x + 1, y + 1, zoom)
    return lat_se, lat_nw, lon_nw, lon_se  # lat_min, lat_max, lon_min, lon_max


def tile_center_lat_lon(x: int, y: int, zoom: int) -> tuple[float, float]:
    """Return the center lat/lon of tile (x, y, zoom)."""
    lat_min, lat_max, lon_min, lon_max = tile_bbox(x, y, zoom)
    return (lat_min + lat_max) / 2.0, (lon_min + lon_max) / 2.0


def tiles_for_bbox(
    lat_min: float,
    lat_max: float,
    lon_min: float,
    lon_max: float,
    zoom: int,
) -> Generator[tuple[int, int], None, None]:
    """Yield all (x, y) tile indices covering the given bounding box."""
    # y-axis is flipped: higher lat → lower tile y
    x_min, y_max = lat_lon_to_tile(lat_min, lon_min, zoom)
    x_max, y_min = lat_lon_to_tile(lat_max, lon_max, zoom)
    for x in range(x_min, x_max + 1):
        for y in range(y_min, y_max + 1):
            yield x, y


def tile_count_for_bbox(
    lat_min: float,
    lat_max: float,
    lon_min: float,
    lon_max: float,
    zoom: int,
) -> int:
    """Return the number of tiles covering the bounding box."""
    x_min, y_max = lat_lon_to_tile(lat_min, lon_min, zoom)
    x_max, y_min = lat_lon_to_tile(lat_max, lon_max, zoom)
    return (x_max - x_min + 1) * (y_max - y_min + 1)


def meters_per_pixel(lat: float, zoom: int) -> float:
    """Approximate ground sampling distance (m/px) at a given lat and zoom."""
    earth_circumference = 40_075_016.686  # meters
    return earth_circumference * math.cos(math.radians(lat)) / (256 * 2 ** zoom)
