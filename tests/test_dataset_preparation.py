from pathlib import Path

import numpy as np
import pytest

from vns.pipeline import dataset_preparation as prep


class FakeStore:
    saved = None

    def __init__(self, path):
        self.path = Path(path)

    def exists(self):
        return False

    def count(self):
        return 0

    def embedding_dim(self):
        return None

    def save(self, embeddings, tile_ids, overwrite=False, metadata=None):
        FakeStore.saved = {
            "path": self.path,
            "embeddings": embeddings,
            "tile_ids": tile_ids,
            "overwrite": overwrite,
            "metadata": metadata,
        }

    def load(self):
        return np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32), np.array([1, 2])


class ExistingStore(FakeStore):
    def exists(self):
        return True

    def count(self):
        return 3

    def embedding_dim(self):
        return 2


class FakeDb:
    marked = None

    def __init__(self, path):
        self.path = Path(path)

    def get_all_tiles(self, zoom=None):
        return [
            {"id": 1, "image_path": "a.png", "lat_center": 10.0, "lon_center": 20.0},
            {"id": 2, "image_path": "b.png", "lat_center": 11.0, "lon_center": 21.0},
        ]

    def mark_features_extracted_bulk(self, tile_ids):
        FakeDb.marked = list(tile_ids)


class FakeExtractor:
    calls = None

    def __init__(self, model_name, device, batch_size):
        FakeExtractor.calls = {
            "model_name": model_name,
            "device": device,
            "batch_size": batch_size,
        }

    def extract_files(self, image_paths, progress=True):
        FakeExtractor.calls["image_paths"] = image_paths
        FakeExtractor.calls["progress"] = progress
        return np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)


class FakeDINOv3VladExtractor(FakeExtractor):
    metadata = {
        "backbone": "dinov3",
        "model": "dinov3_vitl16_sat493m",
        "descriptor": "vlad",
    }

    def __init__(self, model_name, device, batch_size, **kwargs):
        super().__init__(model_name=model_name, device=device, batch_size=batch_size)
        FakeExtractor.calls["kwargs"] = kwargs


class FakeIndex:
    built = None
    saved = None

    def __init__(self, index_type, use_gpu):
        self.index_type = index_type
        self.use_gpu = use_gpu
        self.ntotal = 0

    def build(self, embeddings, tile_ids, lat_centers, lon_centers):
        self.ntotal = len(tile_ids)
        FakeIndex.built = {
            "embeddings": embeddings,
            "tile_ids": tile_ids,
            "lat_centers": lat_centers,
            "lon_centers": lon_centers,
            "index_type": self.index_type,
            "use_gpu": self.use_gpu,
        }

    def save(self, index_path, metadata_path):
        FakeIndex.saved = {
            "index_path": Path(index_path),
            "metadata_path": Path(metadata_path),
        }


def _cfg(db_path, store_path):
    return {
        "tiles": {"zoom": 17},
        "database": {"path": str(db_path)},
        "features": {
            "model": "fake_model",
            "batch_size": 4,
            "device": "cpu",
            "store_path": str(store_path),
        },
        "matching": {
            "index_type": "flat",
            "index_path": "index.faiss",
            "metadata_path": "index_meta.npy",
        },
    }


def test_extract_tile_features_uses_config_and_marks_db(monkeypatch, tmp_path):
    db_path = tmp_path / "tiles.sqlite"
    db_path.write_text("", encoding="utf-8")
    monkeypatch.setattr(prep, "FeatureStore", FakeStore)
    monkeypatch.setattr(prep, "TileDatabase", FakeDb)
    monkeypatch.setattr(prep, "DINOv2Extractor", FakeExtractor)

    result = prep.extract_tile_features(_cfg(db_path, tmp_path / "features.h5"))

    assert result.tile_count == 2
    assert result.embedding_dim == 2
    assert not result.skipped
    assert FakeExtractor.calls["model_name"] == "fake_model"
    assert FakeExtractor.calls["image_paths"] == ["a.png", "b.png"]
    assert FakeStore.saved["tile_ids"] == [1, 2]
    assert FakeDb.marked == [1, 2]


def test_extract_tile_features_can_use_dinov3_vlad_pipeline(monkeypatch, tmp_path):
    db_path = tmp_path / "tiles.sqlite"
    db_path.write_text("", encoding="utf-8")
    cfg = _cfg(db_path, tmp_path / "features.h5")
    cfg["features"].update({
        "backbone": "dinov3",
        "model": "dinov3_vitl16_sat493m",
        "descriptor": "vlad",
        "input_size": 256,
    })
    cfg["vlad"] = {
        "clusters": 4,
        "codebook_path": str(tmp_path / "codebook.npy"),
    }

    monkeypatch.setattr(prep, "FeatureStore", FakeStore)
    monkeypatch.setattr(prep, "TileDatabase", FakeDb)
    monkeypatch.setattr(
        "vns.features.dinov3_extractor.DINOv3VladExtractor",
        FakeDINOv3VladExtractor,
    )

    result = prep.extract_tile_features(cfg)

    assert result.tile_count == 2
    assert FakeExtractor.calls["model_name"] == "dinov3_vitl16_sat493m"
    assert FakeStore.saved["metadata"]["backbone"] == "dinov3"


def test_extract_tile_features_filters_tiles_to_configured_aoi(monkeypatch, tmp_path):
    class AoiDb(FakeDb):
        def get_all_tiles(self, zoom=None):
            return [
                {"id": 1, "image_path": "inside.png", "lat_center": 10.0, "lon_center": 20.0},
                {"id": 2, "image_path": "outside.png", "lat_center": 30.0, "lon_center": 40.0},
            ]

    db_path = tmp_path / "tiles.sqlite"
    db_path.write_text("", encoding="utf-8")
    cfg = _cfg(db_path, tmp_path / "features.h5")
    cfg["area_of_interest"] = {
        "lat_min": 9.9,
        "lat_max": 10.1,
        "lon_min": 19.9,
        "lon_max": 20.1,
    }
    monkeypatch.setattr(prep, "FeatureStore", FakeStore)
    monkeypatch.setattr(prep, "TileDatabase", AoiDb)
    monkeypatch.setattr(prep, "DINOv2Extractor", FakeExtractor)

    result = prep.extract_tile_features(cfg)

    assert result.tile_count == 1
    assert FakeExtractor.calls["image_paths"] == ["inside.png"]
    assert FakeStore.saved["tile_ids"] == [1]


def test_extract_tile_features_skips_existing_store(monkeypatch, tmp_path):
    db_path = tmp_path / "tiles.sqlite"
    db_path.write_text("", encoding="utf-8")
    monkeypatch.setattr(prep, "FeatureStore", ExistingStore)

    result = prep.extract_tile_features(_cfg(db_path, tmp_path / "features.h5"))

    assert result.skipped
    assert result.tile_count == 3
    assert result.embedding_dim == 2


def test_build_faiss_index_uses_store_and_tile_metadata(monkeypatch, tmp_path):
    store_path = tmp_path / "features.h5"
    store_path.write_text("", encoding="utf-8")
    db_path = tmp_path / "tiles.sqlite"
    db_path.write_text("", encoding="utf-8")
    monkeypatch.setattr(prep, "FeatureStore", FakeStore)
    monkeypatch.setattr(prep, "TileDatabase", FakeDb)
    monkeypatch.setattr(prep, "FaissIndex", FakeIndex)

    result = prep.build_faiss_index(
        _cfg(db_path, store_path),
        prep.FaissIndexOptions(use_gpu=False),
    )

    assert result.vector_count == 2
    assert not result.use_gpu
    assert FakeIndex.built["tile_ids"].tolist() == [1, 2]
    assert FakeIndex.built["lat_centers"].tolist() == [10.0, 11.0]
    assert FakeIndex.saved["index_path"] == Path("index.faiss")


def test_build_faiss_index_reports_missing_store(tmp_path):
    db_path = tmp_path / "tiles.sqlite"
    db_path.write_text("", encoding="utf-8")

    with pytest.raises(prep.DatasetPreparationError):
        prep.build_faiss_index(_cfg(db_path, tmp_path / "missing.h5"))
