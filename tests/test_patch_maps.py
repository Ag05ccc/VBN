from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from vns.matching.patch_maps import build_mosaic_feature_map, build_tile_patches


class FakeMosaic:
    tx_min = 0
    ty_min = 0
    width = 256
    height = 256


class FakeTileDb:
    def __init__(self, tiles):
        self._tiles = tiles

    def get_all_tiles(self, zoom=None):
        return self._tiles


class FakePatchExtractor:
    embed_dim = 3
    grid_size = 2
    input_size = 128

    def extract_patches(self, image):
        return np.ones((2, 2, 3), dtype=np.float32)


def _tile_image(tmp_path: Path) -> str:
    path = tmp_path / "tile.png"
    Image.new("RGB", (8, 8), color=(10, 20, 30)).save(path)
    return str(path)


def test_build_tile_patches_normalizes_per_patch(tmp_path):
    tile_db = FakeTileDb([{"tx": 0, "ty": 0, "image_path": _tile_image(tmp_path)}])

    patches = build_tile_patches(FakeMosaic(), FakePatchExtractor(), tile_db, zoom=15)

    assert list(patches) == [(0, 0)]
    assert patches[(0, 0)].shape == (2, 2, 3)
    assert np.linalg.norm(patches[(0, 0)][0, 0]) == pytest.approx(1.0)


def test_build_mosaic_feature_map_normalizes_filled_cells(tmp_path):
    tile_db = FakeTileDb([{"tx": 0, "ty": 0, "image_path": _tile_image(tmp_path)}])

    feature_map = build_mosaic_feature_map(
        FakeMosaic(),
        FakePatchExtractor(),
        tile_db,
        zoom=15,
        patch_px=64,
    )

    nonzero_cells = np.linalg.norm(feature_map, axis=2) > 0
    assert feature_map.shape == (4, 4, 3)
    assert nonzero_cells.sum() == 4
    assert np.linalg.norm(feature_map[nonzero_cells][0]) == pytest.approx(1.0)


def test_patch_map_builders_require_overlapping_tiles():
    tile_db = FakeTileDb([{"tx": 10, "ty": 10, "image_path": "missing.png"}])

    with pytest.raises(ValueError, match="No tiles overlap"):
        build_tile_patches(FakeMosaic(), FakePatchExtractor(), tile_db, zoom=15)
