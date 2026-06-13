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
    # Optional finer-resolution mosaic the LightGlue verifier renders from when
    # ``cfg.verify_fine_zoom`` is on (built from the dataset's full-res ortho at
    # ``cfg.verify_reference_zoom``). None when fine-zoom verify is off or the
    # finer reference is unavailable (e.g. atlas_esri without a finer download).
    verify_mosaic: Any = None
    verify_zoom: int | None = None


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


def _resolve_verify_zoom(cfg: DataTestConfig) -> int:
    """Finer zoom the verifier renders from. Defaults to ``zoom + 2`` (~4x finer GSD)."""
    if cfg.verify_reference_zoom is not None:
        return int(cfg.verify_reference_zoom)
    return int(cfg.zoom) + 2


def build_verify_mosaic(cfg: DataTestConfig, sequence: Any, bbox: Bbox) -> tuple[Any, int] | None:
    """Build (or reuse cached) the FINER reference mosaic for the verify gate.

    Re-tiles the dataset's own full-res ortho at ``verify_reference_zoom`` (default
    ``zoom + 2``) into a SEPARATE tile dir + DB and stitches a finer mosaic. The
    FAISS index is NOT rebuilt -- retrieval stays at the coarse ``zoom``; only the
    verifier's LightGlue render uses this finer texture.

    Returns ``(mosaic, verify_zoom)`` or ``None`` when unavailable:
    - off (``cfg.verify_fine_zoom`` False),
    - no finer texture to draw from for ``atlas_esri`` (only coarse tiles were
      downloaded; a finer zoom must be downloaded first -- see docs),
    - the finer zoom is not actually finer than retrieval.
    """
    if not cfg.verify_fine_zoom:
        return None

    verify_zoom = _resolve_verify_zoom(cfg)
    if verify_zoom <= cfg.zoom:
        logger.warning(
            "verify_fine_zoom: verify_reference_zoom=%d is not finer than retrieval "
            "zoom=%d; skipping the finer mosaic (verifier uses the coarse mosaic).",
            verify_zoom, cfg.zoom,
        )
        return None

    if cfg.reference_source != "dataset_ortho" or sequence.satellite_map_path is None:
        # atlas_esri ships only the coarse downloaded tiles; there is no native
        # full-res ortho to re-tile finer. Documented limitation -- fall back.
        logger.warning(
            "verify_fine_zoom requested for reference_source=%r but no full-res "
            "ortho is available to re-tile at z%d; verifier falls back to the "
            "coarse mosaic. (For atlas_esri, download finer z%d tiles first.)",
            cfg.reference_source, verify_zoom, verify_zoom,
        )
        return None

    verify_tiles_dir = cfg.work_dir / f"verify_tiles_z{verify_zoom}"
    verify_db_path = cfg.work_dir / f"verify_tile_db_z{verify_zoom}.sqlite"
    verify_db = TileDatabase(verify_db_path)

    need_tiles = cfg.rebuild or verify_db.count(zoom=verify_zoom) == 0
    if need_tiles:
        logger.info(
            "Tiling FINER verify ortho %s at z%d ...",
            sequence.satellite_map_path, verify_zoom,
        )
        n = ingest_ortho(
            sequence.satellite_map_path,
            bbox,
            verify_zoom,
            verify_db,
            verify_tiles_dir,
            subwindow=cfg.bbox_subwindow,
        )
        if n == 0:
            logger.warning(
                "verify_fine_zoom: ortho tiling at z%d produced 0 tiles; "
                "verifier falls back to the coarse mosaic.",
                verify_zoom,
            )
            return None
    else:
        logger.info(
            "Reusing %d cached z%d verify tiles in %s",
            verify_db.count(zoom=verify_zoom), verify_zoom, verify_db_path,
        )

    verify_mosaic = TileMosaic.build(verify_db, verify_zoom, bounds=bbox)
    logger.info(
        "Verify mosaic ready: z%d, %dx%d px, gsd=%.3f m/px (coarse retrieval z%d)",
        verify_zoom, verify_mosaic.width, verify_mosaic.height,
        verify_mosaic.gsd_m, cfg.zoom,
    )
    return verify_mosaic, verify_zoom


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

    # Optional finer reference for the fine-zoom verify gate (additive, default
    # OFF). None unless cfg.verify_fine_zoom and a full-res ortho is available.
    verify_built = build_verify_mosaic(cfg, sequence, bbox)
    verify_mosaic = verify_built[0] if verify_built is not None else None
    verify_zoom = verify_built[1] if verify_built is not None else None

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
            verify_fine_zoom=cfg.verify_fine_zoom,
            region_tag=f"{cfg.dataset}_{cfg.sequence_id or 'all'}",
            zoom_tag=cfg.zoom,
        ),
        verify_mosaic=verify_mosaic,
    )

    return ReferenceDB(
        mosaic=mosaic,
        db=db,
        bundle=bundle,
        cfg_dict=cfg_dict,
        bbox=bbox,
        n_tiles=db.count(zoom=cfg.zoom),
        reference_source=cfg.reference_source,
        verify_mosaic=verify_mosaic,
        verify_zoom=verify_zoom,
    )
