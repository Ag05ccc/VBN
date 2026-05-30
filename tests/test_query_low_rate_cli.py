from __future__ import annotations

import numpy as np
from PIL import Image

from vns.cli import query_low_rate


class FakeFaissIndex:
    def __init__(self, use_gpu=True):
        self.use_gpu = use_gpu
        self.ntotal = 1

    def load(self, index_path, metadata_path):
        self.index_path = index_path
        self.metadata_path = metadata_path

    def query(self, descriptor, top_k):
        return [
            {
                "rank": 0,
                "tile_id": 1,
                "lat_center": 10.0,
                "lon_center": 20.0,
                "distance": 0.0,
            }
        ]


class FakeExtractor:
    def extract_one(self, image):
        return np.array([1.0, 0.0], dtype=np.float32)


def test_query_image_uses_descriptor_and_faiss(monkeypatch, tmp_path) -> None:
    image_path = tmp_path / "query.png"
    Image.fromarray(np.zeros((8, 8, 3), dtype=np.uint8)).save(image_path)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        """
features:
  backbone: dinov2
  model: dinov2_vitb14
matching:
  top_k: 1
  index_path: fake.index
  metadata_path: fake.npy
database:
  path: missing.sqlite
""",
        encoding="utf-8",
    )

    monkeypatch.setattr(query_low_rate, "FaissIndex", FakeFaissIndex)
    monkeypatch.setattr(query_low_rate, "build_descriptor_extractor", lambda cfg: FakeExtractor())

    result = query_low_rate.query_image(
        config=config_path,
        image_path=image_path,
        use_gpu=False,
    )

    assert result["descriptor_dim"] == 2
    assert result["matches"][0]["tile_id"] == 1
    assert result["matches"][0]["lat_center"] == 10.0
