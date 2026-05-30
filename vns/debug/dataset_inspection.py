"""Developer helpers for inspecting prepared VNS datasets."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from vns.core.config import load_config, resolve_config_path
from vns.features.store import FeatureStore
from vns.tiles.database import TileDatabase


@dataclass(frozen=True)
class TileDbReport:
    path: str
    exists: bool
    total_tiles: int = 0
    by_zoom: dict[int, int] | None = None


@dataclass(frozen=True)
class FeatureStoreReport:
    path: str
    exists: bool
    count: int = 0
    embedding_dim: int | None = None


@dataclass(frozen=True)
class FaissIndexReport:
    index_path: str
    metadata_path: str
    index_exists: bool
    metadata_exists: bool
    metadata_count: int = 0


@dataclass(frozen=True)
class DatasetInspectionReport:
    config_path: str
    dataset_name: str
    tile_db: TileDbReport
    features: FeatureStoreReport
    index: FaissIndexReport

    @property
    def ready_for_localization(self) -> bool:
        return (
            self.tile_db.exists
            and self.tile_db.total_tiles > 0
            and self.features.exists
            and self.features.count > 0
            and self.index.index_exists
            and self.index.metadata_exists
            and self.index.metadata_count > 0
        )

    def as_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["ready_for_localization"] = self.ready_for_localization
        return data


def inspect_dataset(config: str | Path) -> DatasetInspectionReport:
    """Inspect tile DB, feature store, and FAISS artifacts for a config/profile."""
    config_path = resolve_config_path(config)
    cfg = load_config(config_path)

    aoi = cfg.get("area_of_interest", {})
    db_path = Path(cfg.get("database", {}).get("path", "data/tile_db.sqlite"))
    store_path = Path(cfg.get("features", {}).get("store_path", "data/features.h5"))
    index_path = Path(cfg.get("matching", {}).get("index_path", "data/faiss.index"))
    metadata_path = Path(cfg.get("matching", {}).get("metadata_path", "data/faiss_metadata.npy"))

    tile_report = _inspect_tile_db(db_path)
    feature_report = _inspect_feature_store(store_path)
    index_report = _inspect_faiss_index(index_path, metadata_path)

    return DatasetInspectionReport(
        config_path=str(config_path),
        dataset_name=str(aoi.get("name", config_path.stem)),
        tile_db=tile_report,
        features=feature_report,
        index=index_report,
    )


def _inspect_tile_db(db_path: Path) -> TileDbReport:
    if not db_path.exists():
        return TileDbReport(path=str(db_path), exists=False, by_zoom={})

    db = TileDatabase(db_path)
    tiles = db.get_all_tiles()
    by_zoom: dict[int, int] = {}
    for tile in tiles:
        zoom = int(tile["zoom"])
        by_zoom[zoom] = by_zoom.get(zoom, 0) + 1

    return TileDbReport(
        path=str(db_path),
        exists=True,
        total_tiles=len(tiles),
        by_zoom=dict(sorted(by_zoom.items())),
    )


def _inspect_feature_store(store_path: Path) -> FeatureStoreReport:
    store = FeatureStore(store_path)
    if not store.exists():
        return FeatureStoreReport(path=str(store_path), exists=False)
    return FeatureStoreReport(
        path=str(store_path),
        exists=True,
        count=store.count(),
        embedding_dim=store.embedding_dim(),
    )


def _inspect_faiss_index(index_path: Path, metadata_path: Path) -> FaissIndexReport:
    metadata_count = 0
    if metadata_path.exists():
        meta = np.load(str(metadata_path), allow_pickle=True).item()
        tile_ids = meta.get("tile_ids", [])
        metadata_count = len(tile_ids)

    return FaissIndexReport(
        index_path=str(index_path),
        metadata_path=str(metadata_path),
        index_exists=index_path.exists(),
        metadata_exists=metadata_path.exists(),
        metadata_count=metadata_count,
    )
