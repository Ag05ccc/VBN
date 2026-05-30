"""Tests for FaissIndex — requires faiss-cpu or faiss-gpu installed."""

import tempfile
from pathlib import Path

import numpy as np
import pytest

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

try:
    import faiss
    _FAISS_AVAILABLE = True
except ImportError:
    _FAISS_AVAILABLE = False

pytestmark = pytest.mark.skipif(
    not _FAISS_AVAILABLE,
    reason="faiss not installed (pip install faiss-cpu)"
)

from vns.matching.faiss_index import FaissIndex


def _make_index_data(n: int = 200, d: int = 768, seed: int = 42):
    rng = np.random.default_rng(seed)
    embeddings = rng.standard_normal((n, d)).astype(np.float32)
    tile_ids = np.arange(n, dtype=np.int64)
    lats = rng.uniform(37.0, 38.0, n)
    lons = rng.uniform(-123.0, -122.0, n)
    return embeddings, tile_ids, lats, lons


class TestFaissIndex:
    def test_build_and_query_flat(self):
        emb, ids, lats, lons = _make_index_data()
        idx = FaissIndex(index_type="flat", use_gpu=False)
        idx.build(emb, ids, lats, lons)
        assert idx.ntotal == len(ids)

        results = idx.query(emb[0], top_k=5)
        assert len(results) == 5
        # The closest match to emb[0] should be itself (distance ≈ 0)
        assert results[0]["tile_id"] == 0
        assert results[0]["distance"] < 1e-3

    def test_query_returns_correct_gps(self):
        emb, ids, lats, lons = _make_index_data()
        idx = FaissIndex(index_type="flat", use_gpu=False)
        idx.build(emb, ids, lats, lons)
        results = idx.query(emb[5], top_k=1)
        assert results[0]["lat_center"] == pytest.approx(lats[5], abs=1e-6)
        assert results[0]["lon_center"] == pytest.approx(lons[5], abs=1e-6)

    def test_query_ranks_ascending_distance(self):
        emb, ids, lats, lons = _make_index_data()
        idx = FaissIndex(index_type="flat", use_gpu=False)
        idx.build(emb, ids, lats, lons)
        results = idx.query(emb[0], top_k=10)
        distances = [r["distance"] for r in results]
        assert distances == sorted(distances)

    def test_build_ivf(self):
        emb, ids, lats, lons = _make_index_data(n=500)
        idx = FaissIndex(index_type="ivf", use_gpu=False)
        idx.build(emb, ids, lats, lons)
        assert idx.ntotal == 500
        results = idx.query(emb[0], top_k=5)
        assert len(results) == 5

    def test_query_batch(self):
        emb, ids, lats, lons = _make_index_data()
        idx = FaissIndex(index_type="flat", use_gpu=False)
        idx.build(emb, ids, lats, lons)
        batch_results = idx.query_batch(emb[:3], top_k=5)
        assert len(batch_results) == 3
        for res in batch_results:
            assert len(res) == 5

    def test_save_and_load(self, tmp_path: Path):
        emb, ids, lats, lons = _make_index_data()
        idx = FaissIndex(index_type="flat", use_gpu=False)
        idx.build(emb, ids, lats, lons)

        index_path = tmp_path / "test.index"
        meta_path  = tmp_path / "test_meta.npy"
        idx.save(index_path, meta_path)

        idx2 = FaissIndex(use_gpu=False)
        idx2.load(index_path, meta_path)
        assert idx2.ntotal == len(ids)

        r1 = idx.query(emb[10], top_k=3)
        r2 = idx2.query(emb[10], top_k=3)
        assert [r["tile_id"] for r in r1] == [r["tile_id"] for r in r2]

    def test_raises_before_build(self):
        idx = FaissIndex(use_gpu=False)
        with pytest.raises(RuntimeError, match="build\\(\\) or load\\(\\)"):
            idx.query(np.zeros(768, dtype=np.float32))

    def test_unknown_index_type_raises(self):
        emb, ids, lats, lons = _make_index_data()
        idx = FaissIndex(index_type="bad_type", use_gpu=False)
        with pytest.raises(ValueError):
            idx.build(emb, ids, lats, lons)
