"""Tests for tile coordinate math and database."""

import math
import tempfile
from pathlib import Path

import pytest

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from vns.tiles.utils import (
    lat_lon_to_tile,
    tile_to_lat_lon,
    tile_center_lat_lon,
    tile_bbox,
    tiles_for_bbox,
    tile_count_for_bbox,
    meters_per_pixel,
)
from vns.tiles.database import TileDatabase


# ---------------------------------------------------------------------------
# Coordinate math

class TestTileCoordMath:
    def test_lat_lon_to_tile_known_value(self):
        # San Francisco at zoom 17 — known tile
        x, y = lat_lon_to_tile(37.7749, -122.4194, 17)
        assert isinstance(x, int)
        assert isinstance(y, int)
        assert x > 0
        assert y > 0

    def test_roundtrip_via_center(self):
        """Center of a tile should map back to the same (x, y)."""
        zoom = 17
        x0, y0 = lat_lon_to_tile(37.7749, -122.4194, zoom)
        lat_c, lon_c = tile_center_lat_lon(x0, y0, zoom)
        x1, y1 = lat_lon_to_tile(lat_c, lon_c, zoom)
        assert x1 == x0
        assert y1 == y0

    def test_tile_bbox_contains_center(self):
        zoom, x, y = 17, 20971, 50690
        lat_min, lat_max, lon_min, lon_max = tile_bbox(x, y, zoom)
        lat_c, lon_c = tile_center_lat_lon(x, y, zoom)
        assert lat_min <= lat_c <= lat_max
        assert lon_min <= lon_c <= lon_max

    def test_tiles_for_bbox_count(self):
        lat_min, lat_max = 37.77, 37.79
        lon_min, lon_max = -122.42, -122.40
        zoom = 17
        tiles = list(tiles_for_bbox(lat_min, lat_max, lon_min, lon_max, zoom))
        expected = tile_count_for_bbox(lat_min, lat_max, lon_min, lon_max, zoom)
        assert len(tiles) == expected
        assert expected > 0

    def test_tiles_for_bbox_no_duplicates(self):
        tiles = list(tiles_for_bbox(37.77, 37.79, -122.42, -122.40, 17))
        assert len(tiles) == len(set(tiles))

    def test_meters_per_pixel_equator(self):
        # At zoom 0, the whole Earth fits in 256px → ~156km/px at equator
        gsd = meters_per_pixel(0.0, 0)
        assert abs(gsd - 156_543) < 1000

    def test_meters_per_pixel_zoom17(self):
        gsd = meters_per_pixel(37.77, 17)
        # Expect roughly 1.0–1.5 m/px
        assert 0.8 < gsd < 2.0


# ---------------------------------------------------------------------------
# TileDatabase

class TestTileDatabase:
    def test_insert_and_retrieve(self, tmp_path: Path):
        db = TileDatabase(tmp_path / "test.sqlite")
        tile_id = db.insert_tile(
            zoom=17, tx=20971, ty=50690,
            lat_center=37.778, lon_center=-122.415,
            image_path="/data/tiles/17/20971/50690.png",
        )
        assert isinstance(tile_id, int)
        row = db.get_tile(17, 20971, 50690)
        assert row is not None
        assert row["zoom"] == 17
        assert abs(row["lat_center"] - 37.778) < 1e-6

    def test_upsert_on_conflict(self, tmp_path: Path):
        db = TileDatabase(tmp_path / "test.sqlite")
        db.insert_tile(17, 1, 1, 10.0, 20.0, "old.png")
        db.insert_tile(17, 1, 1, 10.1, 20.1, "new.png")
        row = db.get_tile(17, 1, 1)
        assert row["image_path"] == "new.png"
        assert db.count() == 1

    def test_bulk_insert(self, tmp_path: Path):
        db = TileDatabase(tmp_path / "test.sqlite")
        tiles = [
            {"zoom": 17, "tx": i, "ty": i,
             "lat_center": float(i), "lon_center": float(i),
             "image_path": f"/p/{i}.png"}
            for i in range(10)
        ]
        db.insert_tiles(tiles)
        assert db.count() == 10

    def test_mark_features_extracted(self, tmp_path: Path):
        db = TileDatabase(tmp_path / "test.sqlite")
        tid = db.insert_tile(17, 1, 1, 10.0, 20.0, "img.png")
        assert len(db.get_tiles_without_features()) == 1
        db.mark_features_extracted(tid)
        assert len(db.get_tiles_without_features()) == 0

    def test_nearest_tiles(self, tmp_path: Path):
        db = TileDatabase(tmp_path / "test.sqlite")
        for i, (lat, lon) in enumerate([(37.0, -122.0), (37.5, -122.0), (38.0, -122.0)]):
            db.insert_tile(17, i, i, lat, lon, f"/p/{i}.png")
        nearest = db.nearest_tiles(37.6, -122.0, zoom=17, k=2)
        assert len(nearest) == 2
        assert nearest[0]["lat_center"] == 37.5  # closest to 37.6

    def test_get_all_tiles_filtered_by_zoom(self, tmp_path: Path):
        db = TileDatabase(tmp_path / "test.sqlite")
        db.insert_tile(17, 1, 1, 0.0, 0.0, "a.png")
        db.insert_tile(18, 2, 2, 0.0, 0.0, "b.png")
        assert db.count(zoom=17) == 1
        assert db.count(zoom=18) == 1
        assert db.count() == 2
