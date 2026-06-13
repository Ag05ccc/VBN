"""Build the georeferenced reference DB for a DataTest run -- pure orchestration.

Turns a dataset sequence's shipped ortho + bbox into the (mosaic, matcher
bundle) pair the proven :class:`~vns.benchmark.real_dataset_runner.RealDataBenchmarkRunner`
consumes, by chaining EXISTING functions:

    ortho + bbox  --ortho_tiler.ingest_ortho-->  TileDatabase (z-tiles)
                  --extract_tile_features------>  features.h5  (DINOv3 VLAD)
                  --build_faiss_index---------->  faiss.index + metadata
                  --TileMosaic.build----------->  georeferenced mosaic
                  --build_matcher_bundle------->  MatcherBundle(mode='faiss')

Nothing here is novel except the call sequencing + caching: every heavy step is
an existing, tested function. Re-runs reuse the cached tile DB / features /
index unless ``cfg.rebuild`` is set.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from vns.datatest.config import Bbox, DataTestConfig
from vns.datatest.ortho_tiler import ingest_ortho
from vns.pipeline.dataset_preparation import (
    FaissIndexOptions,
    FeatureExtractionOptions,
    build_faiss_index,
    extract_tile_features,
)
from vns.pipeline.matcher_factory import MatcherFactoryOptions, build_matcher_bundle
from vns.simulation.mosaic import TileMosaic
from vns.tiles.database import TileDatabase

logger = logging.getLogger(__name__)


@dataclass
class ReferenceDB:
    """The reference artifacts a DataTest run localizes against."""

    mosaic: Any
    db: TileDatabase
    bundle: Any
    cfg_dict: dict[str, Any]
    bbox: Bbox
    n_tiles: int
    reference_source: str = "dataset_ortho"


def bbox_from_sequence(sequence: Any) -> Bbox:
    """Resolve a sequence's reference-ortho bbox as (lat_min,lat_max,lon_min,lon_max).

    UAV-VisLoc carries it in ``metadata['bbox']`` (parsed from the range CSV).
    AerialVL encodes it in the ``@..._map@lon@lat@lon@lat@`` filename (parsed
    here as a fallback). Raises if neither is available.
    """
    meta = getattr(sequence, "metadata", {}) or {}
    bbox = meta.get("bbox")
    if isinstance(bbox, dict) and {"lat_min", "lat_max", "lon_min", "lon_max"} <= set(bbox):
        return (
            float(bbox["lat_min"]),
            float(bbox["lat_max"]),
            float(bbox["lon_min"]),
            float(bbox["lon_max"]),
        )

    # AerialVL fallback: bbox embedded in the map filename.
    sat = getattr(sequence, "satellite_map_path", None)
    parsed = _bbox_from_map_filename(sat) if sat is not None else None
    if parsed is not None:
        return parsed

    raise ValueError(
        f"Cannot resolve reference bbox for sequence {getattr(sequence, 'sequence_id', '?')!r}: "
        "no metadata['bbox'] and no parseable map-filename bbox. "
        "For UAV-VisLoc ensure the range CSV is present; for other datasets pass bbox explicitly."
    )


def _bbox_from_map_filename(map_path: Path) -> Bbox | None:
    """Parse ``@small_map@<lon_lt>@<lat_lt>@<lon_rb>@<lat_rb>@.tif`` -> bbox.

    AerialVL maps name their georeference as left-top (NW) then right-bottom (SE)
    lon/lat. Returns (lat_min,lat_max,lon_min,lon_max) or ``None``.
    """
    stem = Path(map_path).stem
    nums: list[float] = []
    for part in stem.split("@"):
        try:
            nums.append(float(part))
        except ValueError:
            continue
    if len(nums) < 4:
        return None
    lon_lt, lat_lt, lon_rb, lat_rb = nums[:4]
    lat_min, lat_max = sorted((lat_lt, lat_rb))
    lon_min, lon_max = sorted((lon_lt, lon_rb))
    if not (lat_max > lat_min and lon_max > lon_min):
        return None
    return (lat_min, lat_max, lon_min, lon_max)


def build_reference_db(cfg: DataTestConfig, sequence: Any) -> ReferenceDB:
    """Build (or reuse cached) reference mosaic + matcher bundle for ``sequence``."""
    if cfg.reference_source == "dataset_ortho" and sequence.satellite_map_path is None:
        raise ValueError(
            f"Sequence {sequence.sequence_id!r} has no satellite_map_path; "
            "cannot build a reference DB."
        )

    bbox = bbox_from_sequence(sequence)
    cfg_dict = cfg.build_cfg(bbox)
    cfg.work_dir.mkdir(parents=True, exist_ok=True)

    db = TileDatabase(cfg.db_path)

    need_tiles = cfg.rebuild or db.count(zoom=cfg.zoom) == 0
    if need_tiles and cfg.reference_source == "dataset_ortho":
        logger.info("Tiling reference ortho %s at z%d ...", sequence.satellite_map_path, cfg.zoom)
        n = ingest_ortho(
            sequence.satellite_map_path,
            bbox,
            cfg.zoom,
            db,
            cfg.tiles_dir,
            subwindow=cfg.bbox_subwindow,
        )
        if n == 0:
            raise ValueError(
                "ortho tiling produced 0 tiles -- check the bbox / subwindow vs the ortho extent."
            )
    elif need_tiles and cfg.reference_source == "atlas_esri":
        logger.info("Downloading Atlas/Esri reference tiles for %s at z%d ...", sequence.sequence_id, cfg.zoom)
        from vns.tiles.downloader import download_tiles

        n = db.insert_tiles(
            download_tiles(
                lat_min=bbox[0],
                lat_max=bbox[1],
                lon_min=bbox[2],
                lon_max=bbox[3],
                zoom=cfg.zoom,
                output_dir=cfg.tiles_dir,
                source=cfg.tile_source,
                image_format="png",
                delay=0.05,
                overwrite=cfg.rebuild,
            )
        )
        if n == 0:
            raise ValueError("Atlas/Esri tile download produced 0 tiles -- check network/source/bbox.")
    else:
        logger.info("Reusing %d cached z%d tiles in %s", db.count(zoom=cfg.zoom), cfg.zoom, cfg.db_path)

    # Feature extraction skips itself when features.h5 already exists (unless
    # overwrite). Force a rebuild whenever we (re)tiled so features stay in sync.
    extract_tile_features(
        cfg_dict,
        FeatureExtractionOptions(
            zoom=cfg.zoom,
            device=cfg.device,
            batch_size=cfg.batch_size,
            overwrite=need_tiles or cfg.rebuild,
        ),
    )

    if need_tiles or cfg.rebuild or not (cfg.index_path.exists() and cfg.metadata_path.exists()):
        build_faiss_index(cfg_dict, FaissIndexOptions(use_gpu=cfg.use_gpu_faiss))
    else:
        logger.info(
            "Reusing cached FAISS index %s and metadata %s",
            cfg.index_path,
            cfg.metadata_path,
        )

    mosaic = TileMosaic.build(db, cfg.zoom, bounds=bbox)

    bundle = build_matcher_bundle(
        cfg_dict,
        mosaic,
        db,
        MatcherFactoryOptions(
            template=cfg.matcher == "template",
            patch=cfg.matcher == "patch",
            lightglue=cfg.matcher == "lightglue",
            use_gpu=cfg.use_gpu_faiss,
            search_radius_m=cfg.search_radius_m,
            lightglue_verify=cfg.lightglue_verify,
            match_gsd=cfg.match_gsd,
            verify_max_candidates=cfg.verify_max_candidates,
            verify_search_radius_m=cfg.verify_search_radius_m,
            verify_min_inliers=cfg.verify_min_inliers,
            verify_min_score=cfg.verify_min_score,
            verify_fov_deg=cfg.fov_deg,
            region_tag=f"{cfg.dataset}_{cfg.sequence_id or 'all'}",
            zoom_tag=cfg.zoom,
        ),
    )

    return ReferenceDB(
        mosaic=mosaic,
        db=db,
        bundle=bundle,
        cfg_dict=cfg_dict,
        bbox=bbox,
        n_tiles=db.count(zoom=cfg.zoom),
        reference_source=cfg.reference_source,
    )
