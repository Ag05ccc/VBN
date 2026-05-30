from pathlib import Path

import pytest

from atlas.tiles.database import TileDatabase
import atlas.tiles.downloader as downloader
from atlas.tiles.downloader import _tile_url
from atlas.tiles.utils import (
    lat_lon_to_tile,
    meters_per_pixel,
    tile_bbox,
    tile_center_lat_lon,
    tile_count_for_bbox,
    tiles_for_bbox,
)
from vns.tiles.database import TileDatabase as SharedTileDatabase
from vns.tiles.utils import lat_lon_to_tile as shared_lat_lon_to_tile


def test_atlas_tile_exports_use_shared_vns_implementation():
    assert TileDatabase is SharedTileDatabase
    assert lat_lon_to_tile is shared_lat_lon_to_tile


def test_lat_lon_to_tile_roundtrips_through_tile_center():
    zoom = 17
    x0, y0 = lat_lon_to_tile(37.7749, -122.4194, zoom)
    lat_c, lon_c = tile_center_lat_lon(x0, y0, zoom)
    x1, y1 = lat_lon_to_tile(lat_c, lon_c, zoom)

    assert (x1, y1) == (x0, y0)


def test_tile_bbox_contains_center():
    lat_min, lat_max, lon_min, lon_max = tile_bbox(20971, 50690, 17)
    lat_c, lon_c = tile_center_lat_lon(20971, 50690, 17)

    assert lat_min <= lat_c <= lat_max
    assert lon_min <= lon_c <= lon_max


def test_tiles_for_bbox_matches_count_and_has_no_duplicates():
    bounds = (37.77, 37.79, -122.42, -122.40)
    zoom = 17
    tiles = list(tiles_for_bbox(*bounds, zoom))

    assert len(tiles) == tile_count_for_bbox(*bounds, zoom)
    assert len(tiles) == len(set(tiles))
    assert len(tiles) > 0


def test_meters_per_pixel_known_ranges():
    assert meters_per_pixel(0.0, 0) == pytest.approx(156_543, rel=0.01)
    assert 0.8 < meters_per_pixel(37.77, 17) < 2.0


def test_database_insert_upsert_and_nearest_tiles(tmp_path: Path):
    db = TileDatabase(tmp_path / "tiles.sqlite")
    db.insert_tile(17, 1, 1, 10.0, 20.0, "old.png")
    db.insert_tile(17, 1, 1, 10.1, 20.1, "new.png")
    db.insert_tile(17, 2, 2, 10.5, 20.1, "near.png")

    row = db.get_tile(17, 1, 1)
    nearest = db.nearest_tiles(10.4, 20.1, zoom=17, k=1)

    assert db.count() == 2
    assert row["image_path"] == "new.png"
    assert nearest[0]["image_path"] == "near.png"


def test_database_feature_flags(tmp_path: Path):
    db = TileDatabase(tmp_path / "tiles.sqlite")
    tile_id = db.insert_tile(17, 1, 1, 10.0, 20.0, "tile.png")

    assert len(db.get_tiles_without_features()) == 1
    db.mark_features_extracted(tile_id)
    assert db.get_tiles_without_features() == []


def test_downloader_reuses_cached_tile_without_network(tmp_path: Path, monkeypatch):
    zoom = 1
    bounds = (0.0, 1.0, -1.0, 0.0)
    expected_tiles = list(tiles_for_bbox(*bounds, zoom))
    for x, y in expected_tiles:
        tile_path = tmp_path / str(zoom) / str(x) / f"{y}.png"
        tile_path.parent.mkdir(parents=True, exist_ok=True)
        tile_path.write_bytes(b"cached")

    def fail_if_network_downloaded(*args, **kwargs):
        raise AssertionError("download_tile should not be called for cached tiles")

    monkeypatch.setattr(downloader, "download_tile", fail_if_network_downloaded)

    records = downloader.download_tiles(
        lat_min=bounds[0],
        lat_max=bounds[1],
        lon_min=bounds[2],
        lon_max=bounds[3],
        zoom=zoom,
        output_dir=tmp_path,
        delay=0.0,
        overwrite=False,
    )

    assert len(records) == len(expected_tiles)
    assert {Path(record["image_path"]).name for record in records} == {
        f"{y}.png" for _, y in expected_tiles
    }


def test_downloader_rejects_unknown_tile_source():
    with pytest.raises(ValueError):
        _tile_url("missing_source", z=1, x=0, y=0)
