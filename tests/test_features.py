"""Tests for DINOv2 extractor and FeatureStore (CPU-only, no model download)."""

import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from PIL import Image

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from vns.features.store import FeatureStore


# ---------------------------------------------------------------------------
# FeatureStore (no GPU/model required)

class TestFeatureStore:
    def _make_data(self, n: int = 50, d: int = 768):
        embeddings = np.random.randn(n, d).astype(np.float32)
        tile_ids = np.arange(n, dtype=np.int64)
        return embeddings, tile_ids

    def test_save_and_load_roundtrip(self, tmp_path: Path):
        store = FeatureStore(tmp_path / "feats.h5")
        emb, ids = self._make_data()
        store.save(emb, ids)
        emb2, ids2 = store.load()
        np.testing.assert_array_almost_equal(emb, emb2)
        np.testing.assert_array_equal(ids, ids2)

    def test_raises_if_overwrite_false(self, tmp_path: Path):
        store = FeatureStore(tmp_path / "feats.h5")
        emb, ids = self._make_data()
        store.save(emb, ids)
        with pytest.raises(FileExistsError):
            store.save(emb, ids, overwrite=False)

    def test_overwrite_works(self, tmp_path: Path):
        store = FeatureStore(tmp_path / "feats.h5")
        emb, ids = self._make_data(n=10)
        store.save(emb, ids)
        new_emb, new_ids = self._make_data(n=5)
        store.save(new_emb, new_ids, overwrite=True)
        loaded_emb, loaded_ids = store.load()
        assert loaded_emb.shape[0] == 5

    def test_append(self, tmp_path: Path):
        store = FeatureStore(tmp_path / "feats.h5")
        emb1, ids1 = self._make_data(n=20)
        store.save(emb1, ids1)
        emb2, ids2 = self._make_data(n=10)
        ids2 += 20  # unique IDs
        store.append(emb2, ids2)
        loaded_emb, loaded_ids = store.load()
        assert loaded_emb.shape[0] == 30

    def test_count_and_dim(self, tmp_path: Path):
        store = FeatureStore(tmp_path / "feats.h5")
        assert store.count() == 0
        assert store.embedding_dim() is None
        emb, ids = self._make_data(n=15, d=384)
        store.save(emb, ids)
        assert store.count() == 15
        assert store.embedding_dim() == 384

    def test_metadata_roundtrip(self, tmp_path: Path):
        store = FeatureStore(tmp_path / "feats.h5")
        emb, ids = self._make_data(n=3, d=8)
        store.save(
            emb,
            ids,
            metadata={
                "backbone": "dinov3",
                "descriptor": "vlad",
                "input_size": 256,
            },
        )
        metadata = store.metadata()
        assert metadata["backbone"] == "dinov3"
        assert metadata["descriptor"] == "vlad"
        assert metadata["input_size"] == 256

    def test_file_not_found_on_load(self, tmp_path: Path):
        store = FeatureStore(tmp_path / "nonexistent.h5")
        with pytest.raises(FileNotFoundError):
            store.load()


# ---------------------------------------------------------------------------
# DINOv2Extractor — mock the model to avoid downloading weights in CI

class TestDINOv2ExtractorMocked:
    def _make_mock_extractor(self, embed_dim: int = 768):
        """Return an extractor with a mocked torch hub model."""
        from vns.features.extractor import DINOv2Extractor
        import torch

        extractor = DINOv2Extractor.__new__(DINOv2Extractor)
        extractor.model_name = "dinov2_vitb14"
        extractor.embed_dim = embed_dim
        extractor.batch_size = 8
        extractor.device = torch.device("cpu")

        # Mock model: returns fixed-size tensor
        mock_model = MagicMock()
        mock_model.return_value = torch.randn(1, embed_dim)
        extractor.model = mock_model

        from torchvision import transforms
        from vns.features.extractor import _NORMALIZE
        extractor.transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            _NORMALIZE,
        ])
        return extractor

    def test_extract_one_shape(self):
        extractor = self._make_mock_extractor(768)
        img = Image.fromarray(np.zeros((256, 256, 3), dtype=np.uint8))
        emb = extractor.extract_one(img)
        assert emb.shape == (768,)
        assert emb.dtype == np.float32

    def test_metadata_identifies_dinov2_cls_pipeline(self):
        extractor = self._make_mock_extractor(768)
        metadata = extractor.metadata
        assert metadata["backbone"] == "dinov2"
        assert metadata["descriptor"] == "cls"
        assert metadata["model"] == "dinov2_vitb14"
        assert metadata["embedding_dim"] == 768

    def test_extract_images_batch(self):
        extractor = self._make_mock_extractor(768)
        import torch
        extractor.model.return_value = torch.randn(4, 768)
        imgs = [Image.fromarray(np.zeros((64, 64, 3), dtype=np.uint8)) for _ in range(4)]
        embs = extractor.extract_images(imgs)
        assert embs.shape == (4, 768)

    def test_extract_files_skips_missing(self, tmp_path: Path):
        extractor = self._make_mock_extractor(768)
        import torch
        extractor.model.return_value = torch.randn(1, 768)

        # Create one valid image, one nonexistent path
        valid_img = tmp_path / "valid.png"
        Image.fromarray(np.zeros((64, 64, 3), dtype=np.uint8)).save(valid_img)
        missing = tmp_path / "missing.png"

        embs = extractor.extract_files([str(valid_img), str(missing)], progress=False)
        assert embs.shape == (2, 768)
        # Missing image slot should be zero
        np.testing.assert_array_equal(embs[1], np.zeros(768))
