"""Compatibility exports for shared VNS tile coordinate math."""

from vns.tiles.utils import (
    lat_lon_to_tile,
    meters_per_pixel,
    tile_bbox,
    tile_center_lat_lon,
    tile_count_for_bbox,
    tile_to_lat_lon,
    tiles_for_bbox,
)

__all__ = [
    "lat_lon_to_tile",
    "tile_to_lat_lon",
    "tile_bbox",
    "tile_center_lat_lon",
    "tiles_for_bbox",
    "tile_count_for_bbox",
    "meters_per_pixel",
]
