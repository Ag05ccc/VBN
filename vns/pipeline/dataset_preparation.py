"""Dataset artifact preparation for VNS localization."""

from __future__ import annotations

import gc
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from vns.core.config import load_config
from vns.features.extractor import DINOv2Extractor
from vns.features.store import FeatureStore
from vns.matching.faiss_index import FaissIndex
from vns.tiles.database import TileDatabase

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class FeatureExtractionOptions:
    zoom: int | None = None
    model_name: str | None = None
    batch_size: int | None = None
    device: str | None = None
    db_path: Path | None = None
    store_path: Path | None = None
    overwrite: bool = False


@dataclass(frozen=True)
class FeatureExtractionResult:
    store_path: Path
    tile_count: int
    embedding_dim: int | None
    skipped: bool = False


@dataclass(frozen=True)
class FaissIndexOptions:
    index_type: str | None = None
    db_path: Path | None = None
    store_path: Path | None = None
    index_path: Path | None = None
    metadata_path: Path | None = None
    use_gpu: bool = True


@dataclass(frozen=True)
class FaissIndexResult:
    index_path: Path
    metadata_path: Path
    vector_count: int
    index_type: str
    use_gpu: bool


@dataclass(frozen=True)
class DatasetPreparationOptions:
    features: FeatureExtractionOptions = field(default_factory=FeatureExtractionOptions)
    index: FaissIndexOptions = field(default_factory=FaissIndexOptions)
    skip_features: bool = False
    skip_index: bool = False
    dry_run: bool = False


@dataclass(frozen=True)
class DatasetPreparationResult:
    feature_result: FeatureExtractionResult | None
    index_result: FaissIndexResult | None


class DatasetPreparationError(RuntimeError):
    """Raised when a dataset cannot be prepared."""


def load_preparation_config(config: str | Path) -> tuple[Path, dict[str, Any]]:
    """Resolve and load a config path or profile name."""
    from vns.core.config import resolve_config_path

    config_path = resolve_config_path(config)
    return config_path, load_config(config_path)


def extract_tile_features(
    cfg: dict[str, Any],
    options: FeatureExtractionOptions = FeatureExtractionOptions(),
) -> FeatureExtractionResult:
    """Extract configured image descriptors for all tiles at the configured zoom."""
    feat_cfg = cfg.get("features", {})
    db_cfg = cfg.get("database", {})
    tile_cfg = cfg.get("tiles", {})

    zoom = options.zoom or tile_cfg.get("zoom", 17)
    model_name = options.model_name or feat_cfg.get("model", "dinov2_vitb14")
    batch_size = options.batch_size or feat_cfg.get("batch_size", 32)
    device = options.device or feat_cfg.get("device", "auto")
    db_path = options.db_path or Path(db_cfg.get("path", "data/tile_db.sqlite"))
    store_path = options.store_path or Path(feat_cfg.get("store_path", "data/features.h5"))

    if not db_path.exists():
        raise DatasetPreparationError(
            f"Tile database not found: {db_path}. Run Atlas or download tiles first."
        )

    store = FeatureStore(store_path)
    if store.exists() and not options.overwrite:
        count = store.count()
        logger.info(
            "Feature store already exists (%d entries). Use overwrite=True to redo.",
            count,
        )
        return FeatureExtractionResult(
            store_path=store_path,
            tile_count=count,
            embedding_dim=store.embedding_dim(),
            skipped=True,
        )

    db = TileDatabase(db_path)
    tiles = db.get_all_tiles(zoom=zoom)
    if not tiles:
        available = _available_zoom_summary(db)
        raise DatasetPreparationError(
            f"No tiles found in DB for zoom={zoom}. "
            f"Available zooms in {db_path}: {available or 'none'}. "
            "Update the config `tiles.zoom` or download tiles at the requested zoom in Atlas."
        )
    zoom_tile_count = len(tiles)
    tiles = _filter_tiles_for_aoi(tiles, cfg.get("area_of_interest", {}))
    if not tiles:
        aoi = cfg.get("area_of_interest", {})
        raise DatasetPreparationError(
            f"Found {zoom_tile_count} tiles at zoom={zoom}, but none overlap the configured AOI "
            f"[{aoi.get('lat_min')}, {aoi.get('lat_max')}] x "
            f"[{aoi.get('lon_min')}, {aoi.get('lon_max')}]. "
            "Update the config AOI or download matching tiles in Atlas."
        )
    if len(tiles) != zoom_tile_count:
        logger.info("Filtered %d zoom-%d tiles to %d tiles inside configured AOI",
                    zoom_tile_count, zoom, len(tiles))
    logger.info("Found %d tiles at zoom=%d", len(tiles), zoom)

    extractor = build_descriptor_extractor(
        cfg,
        model_name=model_name,
        device=device,
        batch_size=batch_size,
    )

    image_paths = [tile["image_path"] for tile in tiles]
    tile_ids = [tile["id"] for tile in tiles]

    logger.info("Extracting features ...")
    embeddings = extractor.extract_files(image_paths, progress=True)

    metadata = getattr(extractor, "metadata", None)
    embedding_dim = int(embeddings.shape[1])
    store.save(embeddings, tile_ids, overwrite=options.overwrite, metadata=metadata)
    db.mark_features_extracted_bulk(tile_ids)

    logger.info(
        "Done. Stored %d embeddings (dim=%d) -> %s",
        len(tile_ids),
        embedding_dim,
        store_path,
    )
    close = getattr(extractor, "close", None)
    if callable(close):
        close()
    del extractor, embeddings
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        logger.debug("Could not release CUDA feature-extraction cache", exc_info=True)
    return FeatureExtractionResult(
        store_path=store_path,
        tile_count=len(tile_ids),
        embedding_dim=embedding_dim,
        skipped=False,
    )


def build_faiss_index(
    cfg: dict[str, Any],
    options: FaissIndexOptions = FaissIndexOptions(),
) -> FaissIndexResult:
    """Build and save the FAISS index for a feature store."""
    match_cfg = cfg.get("matching", {})
    feat_cfg = cfg.get("features", {})
    db_cfg = cfg.get("database", {})

    index_type = options.index_type or match_cfg.get("index_type", "flat")
    db_path = options.db_path or Path(db_cfg.get("path", "data/tile_db.sqlite"))
    store_path = options.store_path or Path(feat_cfg.get("store_path", "data/features.h5"))
    index_path = options.index_path or Path(match_cfg.get("index_path", "data/faiss.index"))
    metadata_path = options.metadata_path or Path(match_cfg.get("metadata_path", "data/faiss_metadata.npy"))

    if not store_path.exists():
        raise DatasetPreparationError(
            f"Feature store not found: {store_path}. Run feature extraction first."
        )

    store = FeatureStore(store_path)
    embeddings, tile_ids = store.load()
    logger.info("Loaded %d embeddings (dim=%d)", len(tile_ids), embeddings.shape[1])

    db = TileDatabase(db_path)
    id_to_tile = {tile["id"]: tile for tile in db.get_all_tiles()}
    missing = [int(tile_id) for tile_id in tile_ids if int(tile_id) not in id_to_tile]
    if missing:
        raise DatasetPreparationError(
            f"{len(missing)} feature tile IDs are missing from tile DB. First missing: {missing[0]}"
        )

    lat_centers = np.array([id_to_tile[int(tile_id)]["lat_center"] for tile_id in tile_ids], dtype=np.float64)
    lon_centers = np.array([id_to_tile[int(tile_id)]["lon_center"] for tile_id in tile_ids], dtype=np.float64)

    index = FaissIndex(index_type=index_type, use_gpu=options.use_gpu)
    index.build(embeddings, tile_ids, lat_centers, lon_centers)
    index.save(index_path, metadata_path)
    actual_use_gpu = bool(getattr(index, "use_gpu", options.use_gpu))

    logger.info(
        "FAISS index built: %d vectors  type=%s  gpu=%s",
        index.ntotal,
        index_type,
        actual_use_gpu,
    )
    logger.info("Index -> %s", index_path)
    logger.info("Metadata -> %s", metadata_path)

    return FaissIndexResult(
        index_path=index_path,
        metadata_path=metadata_path,
        vector_count=index.ntotal,
        index_type=index_type,
        use_gpu=actual_use_gpu,
    )


def prepare_dataset(
    cfg: dict[str, Any],
    options: DatasetPreparationOptions = DatasetPreparationOptions(),
) -> DatasetPreparationResult:
    """Prepare feature and index artifacts from a tile dataset."""
    if options.dry_run:
        logger.info("Dry run: feature extraction skipped=%s", options.skip_features)
        logger.info("Dry run: index build skipped=%s", options.skip_index)
        return DatasetPreparationResult(feature_result=None, index_result=None)

    feature_result = None
    if not options.skip_features:
        feature_result = extract_tile_features(cfg, options.features)

    index_result = None
    if not options.skip_index:
        index_result = build_faiss_index(cfg, options.index)

    return DatasetPreparationResult(
        feature_result=feature_result,
        index_result=index_result,
    )


def build_descriptor_extractor(
    cfg: dict[str, Any],
    *,
    model_name: str,
    device: str,
    batch_size: int,
):
    """Build a descriptor extractor while keeping DINOv2 CLS as the default."""
    feat_cfg = cfg.get("features", {})
    backbone = str(feat_cfg.get("backbone", "dinov2")).lower()
    descriptor = str(feat_cfg.get("descriptor", "cls")).lower()

    if backbone == "dinov2" and descriptor == "cls":
        return DINOv2Extractor(
            model_name=model_name,
            device=device,
            batch_size=batch_size,
        )

    if backbone == "dinov3" and descriptor == "vlad":
        from vns.features.dinov3_extractor import DINOv3VladExtractor

        vlad_cfg = cfg.get("vlad", {})
        return DINOv3VladExtractor(
            model_name=model_name,
            device=device,
            batch_size=batch_size,
            input_size=int(feat_cfg.get("input_size", 256)),
            vlad_clusters=int(vlad_cfg.get("clusters", 64)),
            codebook_path=Path(vlad_cfg.get("codebook_path", "data/vlad/dinov3_sat493m_k64.npy")),
            random_state=int(vlad_cfg.get("random_state", 0)),
            max_codebook_descriptors=int(vlad_cfg.get("max_descriptors", 100_000)),
        )

    if backbone in {"game4loc", "sample4geo"}:
        from vns.features.cvgl_extractor import TimmGlobalExtractor

        return TimmGlobalExtractor(
            model_name=model_name,
            checkpoint_path=feat_cfg.get("checkpoint"),
            device=device,
            batch_size=batch_size,
            input_size=int(feat_cfg.get("input_size", 384)),
            backbone_tag=backbone,
        )

    if backbone == "anyloc":
        from vns.features.cvgl_extractor import AnyLocVladExtractor

        return AnyLocVladExtractor(
            vocabulary_path=feat_cfg.get("checkpoint"),
            model_name=model_name,
            device=device,
            input_size=int(feat_cfg.get("input_size", 320)),
        )

    raise DatasetPreparationError(
        f"Unsupported descriptor pipeline: backbone={backbone!r}, descriptor={descriptor!r}"
    )


def _available_zoom_summary(db: TileDatabase) -> str:
    counts: dict[int, int] = {}
    for tile in db.get_all_tiles():
        zoom = int(tile["zoom"])
        counts[zoom] = counts.get(zoom, 0) + 1
    return ", ".join(f"z{zoom}={count}" for zoom, count in sorted(counts.items()))


def _filter_tiles_for_aoi(tiles: list[dict], aoi: dict[str, Any]) -> list[dict]:
    required = {"lat_min", "lat_max", "lon_min", "lon_max"}
    if not required <= set(aoi):
        return tiles

    lat_min = float(aoi["lat_min"])
    lat_max = float(aoi["lat_max"])
    lon_min = float(aoi["lon_min"])
    lon_max = float(aoi["lon_max"])
    margin = 0.01
    return [
        tile for tile in tiles
        if lat_min - margin <= float(tile["lat_center"]) <= lat_max + margin
        and lon_min - margin <= float(tile["lon_center"]) <= lon_max + margin
    ]
