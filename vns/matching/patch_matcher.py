"""
Patch-level spatial matching using DINOv2 patch tokens.

Instead of comparing single global vectors (CLS), this compares 16×16 grids
of local patch features.  A mosaic-wide feature map is built from all tiles,
and a query frame's patch features are correlated against it to find the
best spatial alignment — like template matching, but in DINOv2 feature space
rather than pixel space.

This is fundamentally more discriminative than CLS matching because it
preserves WHERE features appear, not just WHAT features exist.
"""

from __future__ import annotations

import logging

import numpy as np

from vns.matching.patch_maps import (
    TILE_PX,
    build_mosaic_feature_map as _build_mosaic_feature_map,
    build_tile_patches as _build_tile_patches,
)
from vns.simulation.mosaic import TileMosaic

logger = logging.getLogger(__name__)


class PatchMatcher:
    """
    Spatial correlation matching using DINOv2 patch feature maps.

    Supports two modes:
    - **monolithic**: pre-built full mosaic feature map (fast for small areas)
    - **tiled**: per-tile cached patches, assembled locally at match time
      (fast for any area size, constant memory)

    Parameters
    ----------
    mosaic           : the satellite tile mosaic (for coordinate conversion)
    mosaic_feat_map  : (H_p, W_p, D) full feature map (monolithic mode), or None
    tile_patches     : dict {(tx,ty): (16,16,D)} per-tile patches (tiled mode), or None
    search_radius_m  : restrict search to this radius from ref position
    min_score        : minimum average cosine similarity to accept
    patch_px         : pixels per DINOv2 patch (14 for ViT-14)
    """

    def __init__(
        self,
        mosaic: TileMosaic,
        mosaic_feat_map: np.ndarray | None = None,
        tile_patches: dict | None = None,
        search_radius_m: float | None = None,
        min_score: float = 0.3,
        patch_px: int = 14,
    ) -> None:
        self.mosaic = mosaic
        self.feat_map = mosaic_feat_map
        self.tile_patches = tile_patches
        self.search_radius_m = search_radius_m
        self.min_score = min_score
        self.patch_px = patch_px

        if mosaic_feat_map is not None:
            self.feat_h, self.feat_w, self.embed_dim = mosaic_feat_map.shape
            self.mode = "monolithic"
            logger.info("PatchMatcher [monolithic]: feat map %d×%d×%d, patch=%dpx",
                        self.feat_w, self.feat_h, self.embed_dim, patch_px)
        elif tile_patches is not None:
            sample = next(iter(tile_patches.values()))
            self.grid_size = sample.shape[0]  # 16
            self.embed_dim = sample.shape[2]  # 768
            self.feat_h = mosaic.height // patch_px
            self.feat_w = mosaic.width // patch_px
            self.mode = "tiled"
            logger.info("PatchMatcher [tiled]: %d tile patches cached, patch=%dpx",
                        len(tile_patches), patch_px)
        else:
            raise ValueError("Must provide either mosaic_feat_map or tile_patches")

    # ------------------------------------------------------------------
    # Build methods
    # ------------------------------------------------------------------

    @classmethod
    def build_mosaic_feature_map(
        cls,
        mosaic: TileMosaic,
        patch_extractor,
        tile_db,
        zoom: int,
        patch_px: int = 14,
    ) -> np.ndarray:
        """Build a dense feature map over the entire mosaic (monolithic mode)."""
        return _build_mosaic_feature_map(mosaic, patch_extractor, tile_db, zoom, patch_px=patch_px)

    @classmethod
    def build_tile_patches(
        cls,
        mosaic: TileMosaic,
        patch_extractor,
        tile_db,
        zoom: int,
    ) -> dict:
        """
        Extract and cache patch features per tile (tiled mode).

        Returns dict {(tx, ty): np.ndarray(16, 16, 768)}.
        Much more memory-efficient than building the full feature map.
        """
        return _build_tile_patches(mosaic, patch_extractor, tile_db, zoom)

    # ------------------------------------------------------------------
    # Match
    # ------------------------------------------------------------------

    def match(
        self,
        query_patches: np.ndarray,
        alt_m: float,
        fov_deg: float,
        ref_lat: float | None = None,
        ref_lon: float | None = None,
    ) -> dict | None:
        """
        Find the best position for a query patch grid.

        Routes to monolithic or tiled matching based on init mode.
        """
        if self.mode == "tiled":
            return self._match_tiled(query_patches, ref_lat, ref_lon)
        else:
            return self._match_monolithic(query_patches, ref_lat, ref_lon)

    def _match_monolithic(
        self,
        query_patches: np.ndarray,
        ref_lat: float | None,
        ref_lon: float | None,
    ) -> dict | None:
        """Original monolithic matching against full feature map."""
        qh, qw, qd = query_patches.shape

        if (ref_lat is not None and ref_lon is not None
                and self.search_radius_m is not None):
            ref_px, ref_py = self.mosaic.latlon_to_pixel(ref_lat, ref_lon)
            r_feat = int(self.search_radius_m / self.mosaic.gsd_m / self.patch_px)

            fx_center = int(ref_px / self.patch_px)
            fy_center = int(ref_py / self.patch_px)

            fy0 = max(0, fy_center - r_feat)
            fx0 = max(0, fx_center - r_feat)
            fy1 = min(self.feat_h, fy_center + r_feat)
            fx1 = min(self.feat_w, fx_center + r_feat)

            if (fy1 - fy0) < qh or (fx1 - fx0) < qw:
                search_map = self.feat_map
                offset_fy, offset_fx = 0, 0
            else:
                search_map = self.feat_map[fy0:fy1, fx0:fx1]
                offset_fy, offset_fx = fy0, fx0
        else:
            search_map = self.feat_map
            offset_fy, offset_fx = 0, 0

        return self._correlate(query_patches, search_map, offset_fy, offset_fx)

    def _match_tiled(
        self,
        query_patches: np.ndarray,
        ref_lat: float | None,
        ref_lon: float | None,
    ) -> dict | None:
        """
        Tiled matching: assemble a local feature map from nearby tile patches,
        then run conv2d correlation. Only loads tiles within search radius.
        """
        qh, qw, qd = query_patches.shape

        # Determine which tiles to load
        if ref_lat is not None and ref_lon is not None:
            ref_px, ref_py = self.mosaic.latlon_to_pixel(ref_lat, ref_lon)
        else:
            # Fall back to mosaic center
            ref_px = self.mosaic.width / 2
            ref_py = self.mosaic.height / 2

        # Search radius in tiles (default 5km if not set)
        radius_m = self.search_radius_m if self.search_radius_m else 5000.0
        radius_tiles = max(2, int(radius_m / (TILE_PX * self.mosaic.gsd_m)) + 1)

        # Which tile is the ref position in?
        ref_tx = int(ref_px / TILE_PX) + self.mosaic.tx_min
        ref_ty = int(ref_py / TILE_PX) + self.mosaic.ty_min

        # Collect tiles in range
        tx_min = ref_tx - radius_tiles
        tx_max = ref_tx + radius_tiles
        ty_min = ref_ty - radius_tiles
        ty_max = ref_ty + radius_tiles

        nearby_tiles = {}
        for (tx, ty), patches in self.tile_patches.items():
            if tx_min <= tx <= tx_max and ty_min <= ty <= ty_max:
                nearby_tiles[(tx, ty)] = patches

        if not nearby_tiles:
            return None

        # Determine local feature map bounds
        local_tx_min = min(tx for tx, ty in nearby_tiles)
        local_tx_max = max(tx for tx, ty in nearby_tiles)
        local_ty_min = min(ty for tx, ty in nearby_tiles)
        local_ty_max = max(ty for tx, ty in nearby_tiles)

        n_cols = local_tx_max - local_tx_min + 1
        n_rows = local_ty_max - local_ty_min + 1

        # Build local feature map
        grid_size = self.grid_size
        input_size = 224  # DINOv2 input
        margin = (TILE_PX - input_size) / 2
        patch_stride = self.patch_px

        local_h = n_rows * TILE_PX // self.patch_px
        local_w = n_cols * TILE_PX // self.patch_px
        local_map = np.zeros((local_h, local_w, self.embed_dim), dtype=np.float32)
        coverage = np.zeros((local_h, local_w), dtype=np.float32)

        for (tx, ty), patches in nearby_tiles.items():
            tx_off = (tx - local_tx_min) * TILE_PX
            ty_off = (ty - local_ty_min) * TILE_PX

            for py in range(grid_size):
                for px in range(grid_size):
                    mx = tx_off + margin + (px + 0.5) * patch_stride
                    my = ty_off + margin + (py + 0.5) * patch_stride
                    fx = int(mx / self.patch_px)
                    fy = int(my / self.patch_px)
                    if 0 <= fx < local_w and 0 <= fy < local_h:
                        local_map[fy, fx] += patches[py, px]
                        coverage[fy, fx] += 1.0

        # Average overlaps and normalize
        mask = coverage > 0
        local_map[mask] /= coverage[mask, np.newaxis]
        norms = np.linalg.norm(local_map, axis=2, keepdims=True)
        norms[norms == 0] = 1.0
        local_map /= norms

        # Offset: local feature map origin in global feature map coords
        offset_fy = (local_ty_min - self.mosaic.ty_min) * TILE_PX // self.patch_px
        offset_fx = (local_tx_min - self.mosaic.tx_min) * TILE_PX // self.patch_px

        return self._correlate(query_patches, local_map, offset_fy, offset_fx)

    def _correlate(
        self,
        query_patches: np.ndarray,
        search_map: np.ndarray,
        offset_fy: int,
        offset_fx: int,
    ) -> dict | None:
        """Run conv2d correlation and return best match position."""
        import torch

        qh, qw, qd = query_patches.shape
        sh, sw, sd = search_map.shape

        if sh < qh or sw < qw:
            return None

        query_t = torch.from_numpy(query_patches).permute(2, 0, 1).unsqueeze(0).float()
        search_t = torch.from_numpy(search_map).permute(2, 0, 1).unsqueeze(0).float()

        with torch.no_grad():
            corr = torch.nn.functional.conv2d(search_t, query_t)

        corr = corr.squeeze(0).squeeze(0).numpy()
        if corr.ndim < 2:
            return None

        n_patches = qh * qw
        corr /= n_patches

        max_idx = np.unravel_index(np.argmax(corr), corr.shape)
        score = float(corr[max_idx])

        if score < self.min_score:
            return None

        peak_fy = max_idx[0] + offset_fy
        peak_fx = max_idx[1] + offset_fx

        center_fy = peak_fy + qh / 2
        center_fx = peak_fx + qw / 2

        center_px = center_fx * self.patch_px
        center_py = center_fy * self.patch_px

        lat, lon = self.mosaic.pixel_to_latlon(center_px, center_py)

        return {
            "lat_center": lat,
            "lon_center": lon,
            "score": score,
            "distance": float(1.0 - score),
            "pixel_x": float(center_px),
            "pixel_y": float(center_py),
            "tile_id": -1,
            "rank": 0,
        }
