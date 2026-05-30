"""Patch feature-map builders used by patch-level matching."""

from __future__ import annotations

import logging

import numpy as np
from PIL import Image

from vns.simulation.mosaic import TileMosaic

logger = logging.getLogger(__name__)

TILE_PX = 256


def build_mosaic_feature_map(
    mosaic: TileMosaic,
    patch_extractor,
    tile_db,
    zoom: int,
    patch_px: int = 14,
) -> np.ndarray:
    """Build a dense feature map over the entire mosaic."""
    tiles = _tiles_overlapping_mosaic(mosaic, tile_db, zoom)

    height, width = mosaic.height, mosaic.width
    feat_h = height // patch_px
    feat_w = width // patch_px
    embed_dim = patch_extractor.embed_dim
    grid_size = patch_extractor.grid_size

    feat_map = np.zeros((feat_h, feat_w, embed_dim), dtype=np.float32)
    coverage = np.zeros((feat_h, feat_w), dtype=np.float32)

    logger.info("Building mosaic feature map: %d tiles -> %dx%d patches", len(tiles), feat_w, feat_h)

    for i, tile in enumerate(tiles):
        patches = patch_extractor.extract_patches(Image.open(tile["image_path"]).convert("RGB"))
        tx_off = (tile["tx"] - mosaic.tx_min) * TILE_PX
        ty_off = (tile["ty"] - mosaic.ty_min) * TILE_PX
        _accumulate_tile_patches(
            feat_map,
            coverage,
            patches,
            tx_off=tx_off,
            ty_off=ty_off,
            input_size=patch_extractor.input_size,
            patch_px=patch_px,
            grid_size=grid_size,
        )

        if (i + 1) % 20 == 0:
            logger.info("  Processed %d / %d tiles", i + 1, len(tiles))

    _normalize_feature_map(feat_map, coverage)

    filled = int((coverage > 0).sum())
    total = feat_h * feat_w
    logger.info("Mosaic feature map ready: %dx%d, %.1f%% filled", feat_w, feat_h, 100.0 * filled / total)
    return feat_map


def build_tile_patches(
    mosaic: TileMosaic,
    patch_extractor,
    tile_db,
    zoom: int,
) -> dict:
    """
    Extract and cache patch features per tile.

    Returns dict {(tx, ty): np.ndarray(16, 16, D)}.
    """
    tiles = _tiles_overlapping_mosaic(mosaic, tile_db, zoom)
    logger.info("Extracting per-tile patches: %d tiles ...", len(tiles))

    result = {}
    for i, tile in enumerate(tiles):
        patches = patch_extractor.extract_patches(Image.open(tile["image_path"]).convert("RGB"))
        norms = np.linalg.norm(patches, axis=2, keepdims=True)
        norms[norms == 0] = 1.0
        result[(tile["tx"], tile["ty"])] = (patches / norms).astype(np.float32)

        if (i + 1) % 50 == 0:
            logger.info("  Extracted %d / %d tiles", i + 1, len(tiles))

    logger.info("Tile patches ready: %d tiles", len(result))
    return result


def _tiles_overlapping_mosaic(mosaic: TileMosaic, tile_db, zoom: int) -> list[dict]:
    tiles = tile_db.get_all_tiles(zoom=zoom)
    if not tiles:
        raise ValueError(f"No tiles at zoom={zoom}")

    mosaic_tx_max = mosaic.tx_min + mosaic.width // TILE_PX - 1
    mosaic_ty_max = mosaic.ty_min + mosaic.height // TILE_PX - 1
    tiles = [
        tile for tile in tiles
        if mosaic.tx_min <= tile["tx"] <= mosaic_tx_max
        and mosaic.ty_min <= tile["ty"] <= mosaic_ty_max
    ]
    if not tiles:
        raise ValueError("No tiles overlap with the mosaic extent")
    return tiles


def _accumulate_tile_patches(
    feat_map: np.ndarray,
    coverage: np.ndarray,
    patches: np.ndarray,
    *,
    tx_off: int,
    ty_off: int,
    input_size: int,
    patch_px: int,
    grid_size: int,
) -> None:
    margin = (TILE_PX - input_size) / 2

    for py in range(grid_size):
        for px in range(grid_size):
            mx = tx_off + margin + (px + 0.5) * patch_px
            my = ty_off + margin + (py + 0.5) * patch_px
            fx = int(mx / patch_px)
            fy = int(my / patch_px)
            if 0 <= fx < feat_map.shape[1] and 0 <= fy < feat_map.shape[0]:
                feat_map[fy, fx] += patches[py, px]
                coverage[fy, fx] += 1.0


def _normalize_feature_map(feat_map: np.ndarray, coverage: np.ndarray) -> None:
    mask = coverage > 0
    feat_map[mask] /= coverage[mask, np.newaxis]
    norms = np.linalg.norm(feat_map, axis=2, keepdims=True)
    norms[norms == 0] = 1.0
    feat_map /= norms
