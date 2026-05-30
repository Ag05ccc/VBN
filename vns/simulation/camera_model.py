"""
Synthetic downward-facing camera model.

Given a UAV state and the tile mosaic, produces a synthetic BEV camera frame
that simulates what a nadir-pointing camera would see at that altitude and
attitude.

Pipeline per frame
------------------
1. Compute ground footprint size from altitude + FOV.
2. Convert UAV lat/lon → mosaic centre pixel.
3. Extract an over-sized square crop (large enough for any rotation).
4. Rotate the crop by -heading so the output image is **north-up**
   (same orientation as the tile DB entries → best FAISS matching).
5. Centre-crop to the exact footprint size.
6. Apply a mild perspective warp for pitch/roll attitude effects.
7. Resize to output_size × output_size for DINOv2.
"""

from __future__ import annotations

import math
import logging
from dataclasses import dataclass

import numpy as np
import cv2
from PIL import Image

from .mosaic import TileMosaic

logger = logging.getLogger(__name__)


class CameraModel:
    """
    Parameters
    ----------
    fov_deg     : horizontal (and vertical — square sensor) field of view
    output_size : final image side length fed to DINOv2
    apply_attitude_warp : enable pitch/roll perspective distortion
    """

    def __init__(
        self,
        fov_deg: float = 90.0,
        output_size: int = 224,
        apply_attitude_warp: bool = True,
    ) -> None:
        self.fov_deg = fov_deg
        self.half_fov_rad = math.radians(fov_deg / 2)
        self.output_size = output_size
        self.apply_attitude_warp = apply_attitude_warp

    # ------------------------------------------------------------------
    # Public API

    def footprint_m(self, alt_m: float) -> float:
        """Ground footprint side length in metres at *alt_m* AGL."""
        return 2.0 * alt_m * math.tan(self.half_fov_rad)

    def render(
        self,
        mosaic: TileMosaic,
        lat: float,
        lon: float,
        alt_m: float,
        heading_deg: float,
        pitch_deg: float = 0.0,
        roll_deg: float = 0.0,
    ) -> Image.Image | None:
        """
        Render a synthetic camera frame.

        Returns None if the position falls outside the mosaic.
        """
        import math as _math
        if _math.isnan(lat) or _math.isnan(lon) or _math.isnan(alt_m) or alt_m < 1.0:
            return None

        cx, cy = mosaic.latlon_to_pixel(lat, lon)

        # Only reject if UAV center is completely outside the mosaic
        if (cx < 0 or cx > mosaic.width or cy < 0 or cy > mosaic.height):
            return None

        fp_m = self.footprint_m(alt_m)
        fp_px = fp_m / mosaic.gsd_m

        # 1. Extract over-sized crop (diagonal of footprint to handle any rotation)
        crop_px = int(fp_px * math.sqrt(2)) + 4
        crop_px = max(crop_px, 4)  # safety floor

        x0 = int(cx - crop_px / 2)
        y0 = int(cy - crop_px / 2)
        x1 = x0 + crop_px
        y1 = y0 + crop_px

        # Clamp
        x0c, y0c = max(0, x0), max(0, y0)
        x1c, y1c = min(mosaic.width, x1), min(mosaic.height, y1)

        patch = mosaic.image[y0c:y1c, x0c:x1c].copy()

        # Pad if clamped
        if patch.shape[0] != crop_px or patch.shape[1] != crop_px:
            padded = np.zeros((crop_px, crop_px, 3), dtype=np.uint8)
            dy, dx = y0c - y0, x0c - x0
            padded[dy:dy + patch.shape[0], dx:dx + patch.shape[1]] = patch
            patch = padded

        # 2. Rotate by -heading (north-up output)
        patch = _rotate_image(patch, -heading_deg)

        # 3. Centre-crop to exact footprint size
        fp_int = int(fp_px)
        center = patch.shape[0] // 2
        half = fp_int // 2
        patch = patch[
            max(0, center - half) : center + half,
            max(0, center - half) : center + half,
        ]

        if patch.shape[0] < 4 or patch.shape[1] < 4:
            return None

        # 4. Optional attitude warp (pitch / roll → perspective distortion)
        if self.apply_attitude_warp and (abs(pitch_deg) > 0.5 or abs(roll_deg) > 0.5):
            patch = _perspective_warp(patch, pitch_deg, roll_deg)

        # 5. Resize to DINOv2 input size
        out = cv2.resize(patch, (self.output_size, self.output_size),
                         interpolation=cv2.INTER_LINEAR)
        return Image.fromarray(out)

    def render_raw(
        self,
        mosaic: TileMosaic,
        lat: float,
        lon: float,
        alt_m: float,
        heading_deg: float = 0.0,
        pitch_deg: float = 0.0,
        roll_deg: float = 0.0,
    ) -> np.ndarray | None:
        """
        Render a camera crop at **native mosaic resolution** (no resize,
        no rotation).

        Returns a north-up RGB numpy array at the footprint's pixel size.
        No heading rotation is applied — the crop is axis-aligned with the
        mosaic, which is what template matching needs for pixel-accurate
        correlation.
        """
        import math as _math
        if _math.isnan(lat) or _math.isnan(lon) or _math.isnan(alt_m) or alt_m < 1.0:
            return None

        cx, cy = mosaic.latlon_to_pixel(lat, lon)

        if cx < 0 or cx > mosaic.width or cy < 0 or cy > mosaic.height:
            return None

        fp_m = self.footprint_m(alt_m)
        fp_px = fp_m / mosaic.gsd_m
        fp_int = int(fp_px)

        if fp_int < 4:
            return None

        # Direct axis-aligned crop — no rotation
        half = fp_int // 2
        x0 = int(cx) - half
        y0 = int(cy) - half
        x1 = x0 + fp_int
        y1 = y0 + fp_int

        x0c, y0c = max(0, x0), max(0, y0)
        x1c, y1c = min(mosaic.width, x1), min(mosaic.height, y1)

        patch = mosaic.image[y0c:y1c, x0c:x1c].copy()

        # Pad if clamped at edges
        if patch.shape[0] != fp_int or patch.shape[1] != fp_int:
            padded = np.zeros((fp_int, fp_int, 3), dtype=np.uint8)
            dy, dx = y0c - y0, x0c - x0
            padded[dy:dy + patch.shape[0], dx:dx + patch.shape[1]] = patch
            patch = padded

        return patch

    def render_tile_aligned(
        self,
        mosaic: TileMosaic,
        lat: float,
        lon: float,
    ) -> Image.Image | None:
        """
        Render a 256×256 crop at native mosaic resolution centered on (lat, lon).

        No resize, no rotation, no warp — identical pixel scale and format
        as the tiles stored in the FAISS index. This isolates the boundary
        misalignment problem from scale/transform issues.
        """
        import math as _math
        if _math.isnan(lat) or _math.isnan(lon):
            return None

        cx, cy = mosaic.latlon_to_pixel(lat, lon)

        if cx < 0 or cx > mosaic.width or cy < 0 or cy > mosaic.height:
            return None

        tile_px = 256
        half = tile_px // 2
        x0 = int(cx) - half
        y0 = int(cy) - half
        x1 = x0 + tile_px
        y1 = y0 + tile_px

        x0c, y0c = max(0, x0), max(0, y0)
        x1c, y1c = min(mosaic.width, x1), min(mosaic.height, y1)

        patch = mosaic.image[y0c:y1c, x0c:x1c].copy()

        if patch.shape[0] != tile_px or patch.shape[1] != tile_px:
            padded = np.zeros((tile_px, tile_px, 3), dtype=np.uint8)
            dy, dx = y0c - y0, x0c - x0
            padded[dy:dy + patch.shape[0], dx:dx + patch.shape[1]] = patch
            patch = padded

        return Image.fromarray(patch)


# ------------------------------------------------------------------
# Helpers

def _rotate_image(img: np.ndarray, angle_deg: float) -> np.ndarray:
    """Rotate image by angle_deg around its centre (nearest-pixel, no crop)."""
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle_deg, 1.0)
    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REFLECT_101)


def _perspective_warp(img: np.ndarray, pitch_deg: float, roll_deg: float) -> np.ndarray:
    """
    Apply a mild perspective warp simulating camera tilt.

    For small angles at cruise (pitch <5°, roll <15°) this is a subtle effect
    but is included for physical correctness.
    """
    h, w = img.shape[:2]
    pitch_rad = math.radians(pitch_deg)
    roll_rad  = math.radians(roll_deg)

    # Max displacement in pixels at the image edges
    dy = math.tan(pitch_rad) * h * 0.5  # pitch shifts top/bottom
    dx = math.tan(roll_rad)  * w * 0.5  # roll shifts left/right

    # Source corners (flat, north-up)
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])

    # Destination corners (warped)
    dst = np.float32([
        [0 + dx, 0 - dy],
        [w + dx, 0 + dy],
        [w - dx, h + dy],
        [0 - dx, h - dy],
    ])

    M = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(img, M, (w, h), flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REFLECT_101)
