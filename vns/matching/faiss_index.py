"""FAISS-based nearest-neighbour matching engine for tile retrieval."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

try:
    import faiss
    _FAISS_AVAILABLE = True
except ImportError:
    _FAISS_AVAILABLE = False
    logger.warning(
        "faiss not installed. Run: pip install faiss-gpu  (or faiss-cpu for CPU-only). "
        "FaissIndex will be unavailable."
    )


class FaissIndex:
    """
    FAISS index over DINOv2 embeddings for top-k tile retrieval.

    Metadata (tile_ids, lat/lon arrays) is stored alongside the index
    so that a query returns GPS coordinates directly.

    Supported index types
    ---------------------
    "flat"   — IndexFlatL2 (exact search, best for < ~100k tiles)
    "ivf"    — IndexIVFFlat (approximate, faster for large collections)
    """

    def __init__(
        self,
        index_type: str = "flat",
        use_gpu: bool | None = None,
    ) -> None:
        if not _FAISS_AVAILABLE:
            raise ImportError(
                "faiss is not installed. Run: pip install faiss-gpu  or  pip install faiss-cpu"
            )
        self.index_type = index_type
        self._index: faiss.Index | None = None
        self._tile_ids: np.ndarray | None = None      # (N,) int64
        self._lat_centers: np.ndarray | None = None   # (N,) float64
        self._lon_centers: np.ndarray | None = None   # (N,) float64

        # Auto-detect GPU
        if use_gpu is None:
            try:
                self._use_gpu = faiss.get_num_gpus() > 0
            except Exception:
                self._use_gpu = False
        else:
            self._use_gpu = use_gpu

        # Fall back to CPU if GPU FAISS is not actually usable — e.g. the
        # CPU-only `faiss-cpu` wheel (no StandardGpuResources) or no CUDA
        # device. This keeps index build/query working regardless of caller.
        if self._use_gpu:
            try:
                gpu_ok = hasattr(faiss, "StandardGpuResources") and faiss.get_num_gpus() > 0
            except Exception:
                gpu_ok = False
            if not gpu_ok:
                logger.warning(
                    "GPU FAISS requested but unavailable (faiss-cpu build or no GPU). "
                    "Falling back to CPU index."
                )
                self._use_gpu = False

        if self._use_gpu:
            logger.info("FAISS will use GPU (num_gpus=%d)", faiss.get_num_gpus())

    # ------------------------------------------------------------------
    # Build

    def build(
        self,
        embeddings: np.ndarray,
        tile_ids: np.ndarray,
        lat_centers: np.ndarray,
        lon_centers: np.ndarray,
        nlist: int = 100,
    ) -> None:
        """
        Build the index from embeddings and associated metadata.

        embeddings  : (N, D) float32 — L2-normalised recommended for cosine sim
        tile_ids    : (N,)   int64
        lat_centers : (N,)   float64
        lon_centers : (N,)   float64
        nlist       : number of IVF cells (only used for index_type="ivf")
        """
        n, d = embeddings.shape
        emb = np.ascontiguousarray(embeddings, dtype=np.float32)

        if self.index_type == "flat":
            index = faiss.IndexFlatL2(d)
        elif self.index_type == "ivf":
            quantizer = faiss.IndexFlatL2(d)
            nlist = min(nlist, max(1, n // 10))  # can't have more cells than vectors
            index = faiss.IndexIVFFlat(quantizer, d, nlist, faiss.METRIC_L2)
            index.train(emb)
        else:
            raise ValueError(f"Unknown index_type '{self.index_type}'")

        if self._use_gpu:
            res = faiss.StandardGpuResources()
            index = faiss.index_cpu_to_gpu(res, 0, index)

        index.add(emb)
        self._index = index
        self._tile_ids = np.asarray(tile_ids, dtype=np.int64)
        self._lat_centers = np.asarray(lat_centers, dtype=np.float64)
        self._lon_centers = np.asarray(lon_centers, dtype=np.float64)
        logger.info("Built FAISS index: type=%s, n=%d, d=%d, gpu=%s",
                    self.index_type, n, d, self._use_gpu)

    # ------------------------------------------------------------------
    # Query

    def query(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
    ) -> list[dict]:
        """
        Find the top-k most similar tiles to a query embedding.

        query_embedding : (D,) or (1, D) float32

        Returns a list of dicts (sorted by ascending L2 distance):
            [{"tile_id": int, "lat_center": float, "lon_center": float,
              "distance": float, "rank": int}, ...]
        """
        self._check_built()
        q = np.ascontiguousarray(
            query_embedding.reshape(1, -1), dtype=np.float32
        )
        distances, indices = self._index.search(q, top_k)

        results: list[dict] = []
        for rank, (dist, idx) in enumerate(zip(distances[0], indices[0])):
            if idx < 0:  # FAISS returns -1 for empty slots
                continue
            results.append({
                "rank": rank,
                "tile_id": int(self._tile_ids[idx]),
                "lat_center": float(self._lat_centers[idx]),
                "lon_center": float(self._lon_centers[idx]),
                "distance": float(dist),
            })
        return results

    def query_batch(
        self,
        query_embeddings: np.ndarray,
        top_k: int = 5,
    ) -> list[list[dict]]:
        """Query multiple embeddings at once. Returns list of per-query results."""
        self._check_built()
        q = np.ascontiguousarray(query_embeddings, dtype=np.float32)
        distances, indices = self._index.search(q, top_k)

        all_results: list[list[dict]] = []
        for row_dists, row_idxs in zip(distances, indices):
            results: list[dict] = []
            for rank, (dist, idx) in enumerate(zip(row_dists, row_idxs)):
                if idx < 0:
                    continue
                results.append({
                    "rank": rank,
                    "tile_id": int(self._tile_ids[idx]),
                    "lat_center": float(self._lat_centers[idx]),
                    "lon_center": float(self._lon_centers[idx]),
                    "distance": float(dist),
                })
            all_results.append(results)
        return all_results

    # ------------------------------------------------------------------
    # Persistence

    def save(self, index_path: Path | str, metadata_path: Path | str) -> None:
        """Save FAISS index and metadata arrays to disk."""
        self._check_built()
        index_path = Path(index_path)
        metadata_path = Path(metadata_path)
        index_path.parent.mkdir(parents=True, exist_ok=True)
        metadata_path.parent.mkdir(parents=True, exist_ok=True)

        # Move to CPU before serialising if on GPU
        index = self._index
        if self._use_gpu:
            index = faiss.index_gpu_to_cpu(index)
        faiss.write_index(index, str(index_path))

        np.save(
            str(metadata_path),
            {
                "tile_ids": self._tile_ids,
                "lat_centers": self._lat_centers,
                "lon_centers": self._lon_centers,
            },
        )
        logger.info("Saved FAISS index → %s  metadata → %s", index_path, metadata_path)

    def load(self, index_path: Path | str, metadata_path: Path | str) -> None:
        """Load FAISS index and metadata from disk."""
        index_path = Path(index_path)
        metadata_path = Path(metadata_path)

        if not index_path.exists():
            raise FileNotFoundError(f"FAISS index not found: {index_path}")
        if not metadata_path.exists():
            raise FileNotFoundError(f"Metadata file not found: {metadata_path}")

        index = faiss.read_index(str(index_path))
        if self._use_gpu:
            res = faiss.StandardGpuResources()
            index = faiss.index_cpu_to_gpu(res, 0, index)
        self._index = index

        meta = np.load(str(metadata_path), allow_pickle=True).item()
        self._tile_ids = meta["tile_ids"]
        self._lat_centers = meta["lat_centers"]
        self._lon_centers = meta["lon_centers"]
        logger.info("Loaded FAISS index: n=%d", self._index.ntotal)

    # ------------------------------------------------------------------

    def _check_built(self) -> None:
        if self._index is None:
            raise RuntimeError("Index not built. Call build() or load() first.")

    @property
    def ntotal(self) -> int:
        return self._index.ntotal if self._index is not None else 0

    @property
    def use_gpu(self) -> bool:
        """Whether the currently configured FAISS index uses GPU execution."""
        return self._use_gpu
