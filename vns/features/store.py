"""HDF5-backed feature store — persist and load tile embeddings."""

from __future__ import annotations

import logging
from pathlib import Path

import h5py
import numpy as np

logger = logging.getLogger(__name__)


class FeatureStore:
    """
    Stores tile embeddings in an HDF5 file.

    Layout
    ------
    /embeddings  : float32 (N, D)   — image descriptors
    /tile_ids    : int64   (N,)     — TileDatabase row IDs
    """

    EMBEDDINGS_KEY = "embeddings"
    TILE_IDS_KEY = "tile_ids"

    def __init__(self, store_path: Path | str) -> None:
        self.path = Path(store_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Write

    def save(
        self,
        embeddings: np.ndarray,
        tile_ids: list[int] | np.ndarray,
        overwrite: bool = False,
        metadata: dict | None = None,
    ) -> None:
        """
        Write embeddings and tile IDs to HDF5 (full overwrite or create).

        embeddings : (N, D) float32
        tile_ids   : (N,)  int
        """
        if self.path.exists() and not overwrite:
            raise FileExistsError(
                f"{self.path} already exists. Use overwrite=True to replace."
            )
        tile_ids_arr = np.asarray(tile_ids, dtype=np.int64)
        assert embeddings.shape[0] == tile_ids_arr.shape[0], \
            "embeddings and tile_ids must have the same length"

        with h5py.File(self.path, "w") as f:
            f.create_dataset(
                self.EMBEDDINGS_KEY, data=embeddings,
                maxshape=(None, embeddings.shape[1]),
                compression="gzip", compression_opts=4,
            )
            f.create_dataset(
                self.TILE_IDS_KEY, data=tile_ids_arr,
                maxshape=(None,),
            )
            if metadata:
                for key, value in metadata.items():
                    if value is not None:
                        f.attrs[key] = value
        logger.info("Saved %d embeddings (dim=%d) to %s",
                    len(tile_ids_arr), embeddings.shape[1], self.path)

    def append(
        self,
        new_embeddings: np.ndarray,
        new_tile_ids: list[int] | np.ndarray,
    ) -> None:
        """Append embeddings to an existing store (or create if absent)."""
        if not self.path.exists():
            self.save(new_embeddings, new_tile_ids, overwrite=True)
            return

        new_ids_arr = np.asarray(new_tile_ids, dtype=np.int64)
        with h5py.File(self.path, "a") as f:
            old_emb: h5py.Dataset = f[self.EMBEDDINGS_KEY]
            old_ids: h5py.Dataset = f[self.TILE_IDS_KEY]

            n_old = old_emb.shape[0]
            n_new = new_embeddings.shape[0]
            n_total = n_old + n_new

            old_emb.resize(n_total, axis=0)
            old_emb[n_old:] = new_embeddings

            old_ids.resize(n_total, axis=0)
            old_ids[n_old:] = new_ids_arr

        logger.info("Appended %d embeddings to %s (total=%d)", n_new, self.path, n_old + n_new)

    # ------------------------------------------------------------------
    # Read

    def load(self) -> tuple[np.ndarray, np.ndarray]:
        """
        Load all embeddings and tile IDs.

        Returns
        -------
        embeddings : (N, D) float32
        tile_ids   : (N,)   int64
        """
        if not self.path.exists():
            raise FileNotFoundError(f"Feature store not found: {self.path}")
        with h5py.File(self.path, "r") as f:
            embeddings = f[self.EMBEDDINGS_KEY][:]  # type: ignore[index]
            tile_ids = f[self.TILE_IDS_KEY][:]  # type: ignore[index]
        logger.info("Loaded %d embeddings (dim=%d) from %s",
                    len(tile_ids), embeddings.shape[1], self.path)
        return embeddings, tile_ids

    def exists(self) -> bool:
        return self.path.exists()

    def count(self) -> int:
        if not self.path.exists():
            return 0
        with h5py.File(self.path, "r") as f:
            return f[self.TILE_IDS_KEY].shape[0]

    def embedding_dim(self) -> int | None:
        if not self.path.exists():
            return None
        with h5py.File(self.path, "r") as f:
            return f[self.EMBEDDINGS_KEY].shape[1]

    def metadata(self) -> dict:
        if not self.path.exists():
            return {}
        with h5py.File(self.path, "r") as f:
            return dict(f.attrs)
