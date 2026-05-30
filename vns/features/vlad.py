"""VLAD aggregation for local/patch descriptors."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.cluster import MiniBatchKMeans


def l2_normalize(arr: np.ndarray, axis: int = -1, eps: float = 1e-12) -> np.ndarray:
    """Return an L2-normalized copy of an array."""
    values = np.asarray(arr, dtype=np.float32)
    norms = np.linalg.norm(values, axis=axis, keepdims=True)
    return values / np.maximum(norms, eps)


@dataclass(frozen=True)
class VladCodebook:
    """VLAD cluster centers."""

    centers: np.ndarray

    @property
    def num_clusters(self) -> int:
        return int(self.centers.shape[0])

    @property
    def descriptor_dim(self) -> int:
        return int(self.centers.shape[1])

    @property
    def output_dim(self) -> int:
        return self.num_clusters * self.descriptor_dim

    def save(self, path: str | Path) -> Path:
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(output_path, {"centers": self.centers.astype(np.float32)})
        return output_path

    @classmethod
    def load(cls, path: str | Path) -> "VladCodebook":
        data = np.load(str(path), allow_pickle=True).item()
        return cls(centers=np.asarray(data["centers"], dtype=np.float32))


class VladAggregator:
    """Aggregate local descriptors into one global VLAD descriptor."""

    def __init__(self, codebook: VladCodebook) -> None:
        if codebook.centers.ndim != 2:
            raise ValueError("VLAD centers must have shape (K, D)")
        self.codebook = codebook
        self.centers = l2_normalize(codebook.centers, axis=1)

    def encode(self, descriptors: np.ndarray) -> np.ndarray:
        """Encode descriptors shaped (N, D), (H, W, D), or (1, H, W, D)."""
        desc = _flatten_descriptors(descriptors)
        if desc.shape[1] != self.codebook.descriptor_dim:
            raise ValueError(
                f"Descriptor dim {desc.shape[1]} does not match VLAD codebook "
                f"dim {self.codebook.descriptor_dim}"
            )
        if desc.shape[0] == 0:
            return np.zeros(self.codebook.output_dim, dtype=np.float32)

        desc = l2_normalize(desc, axis=1)
        distances = _squared_l2(desc, self.centers)
        assignments = np.argmin(distances, axis=1)

        vlad = np.zeros(
            (self.codebook.num_clusters, self.codebook.descriptor_dim),
            dtype=np.float32,
        )
        for cluster_idx in range(self.codebook.num_clusters):
            mask = assignments == cluster_idx
            if not np.any(mask):
                continue
            residuals = desc[mask] - self.centers[cluster_idx]
            vlad[cluster_idx] = residuals.sum(axis=0)

        vlad = l2_normalize(vlad, axis=1)
        return l2_normalize(vlad.reshape(-1), axis=0).astype(np.float32)

    def encode_batch(self, descriptor_batch: list[np.ndarray]) -> np.ndarray:
        """Encode a list of local descriptor arrays into (N, K*D)."""
        if not descriptor_batch:
            return np.zeros((0, self.codebook.output_dim), dtype=np.float32)
        return np.stack([self.encode(desc) for desc in descriptor_batch]).astype(np.float32)


def train_vlad_codebook(
    descriptors: np.ndarray,
    *,
    num_clusters: int = 64,
    random_state: int = 0,
    batch_size: int = 4096,
    max_iter: int = 100,
) -> VladCodebook:
    """Train a MiniBatchKMeans VLAD codebook from local descriptors."""
    desc = _flatten_descriptors(descriptors)
    if desc.shape[0] < num_clusters:
        raise ValueError(
            f"Need at least {num_clusters} descriptors to train VLAD, got {desc.shape[0]}"
        )

    desc = l2_normalize(desc, axis=1)
    kmeans = MiniBatchKMeans(
        n_clusters=num_clusters,
        random_state=random_state,
        batch_size=batch_size,
        max_iter=max_iter,
        n_init="auto",
    )
    kmeans.fit(desc)
    return VladCodebook(centers=kmeans.cluster_centers_.astype(np.float32))


def _flatten_descriptors(descriptors: np.ndarray) -> np.ndarray:
    arr = np.asarray(descriptors, dtype=np.float32)
    if arr.ndim == 2:
        return arr
    if arr.ndim >= 3:
        return arr.reshape(-1, arr.shape[-1])
    raise ValueError("Descriptors must have shape (N, D) or (..., D)")


def _squared_l2(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a2 = np.sum(a * a, axis=1, keepdims=True)
    b2 = np.sum(b * b, axis=1)[None, :]
    return a2 + b2 - 2.0 * (a @ b.T)
