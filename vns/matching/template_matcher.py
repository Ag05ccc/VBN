"""
Template matching on the mosaic image using OpenCV matchTemplate.

Instead of DINOv2 embeddings + FAISS, this directly slides the camera frame
over the satellite mosaic and finds the best pixel-level match.  Much more
accurate when camera and mosaic share the same image source (synthetic test),
and serves as a strong baseline / proof-of-concept.

Uses per-channel matching (B, G, R averaged) for better discrimination
than grayscale on urban grids where color provides useful signal.
"""

from __future__ import annotations

import logging
import math

import cv2
import numpy as np
from PIL import Image

from vns.simulation.mosaic import TileMosaic

logger = logging.getLogger(__name__)


class TemplateMatcher:
    """
    Pixel-level template matching against the tile mosaic.

    Parameters
    ----------
    mosaic          : the stitched satellite mosaic
    method          : OpenCV matching method (default: TM_CCOEFF_NORMED)
    search_radius_m : if set, only search within this radius of a reference
                      position (much faster than full-mosaic search)
    min_score       : minimum correlation score to accept a match
    """

    def __init__(
        self,
        mosaic: TileMosaic,
        method: int = cv2.TM_CCOEFF_NORMED,
        search_radius_m: float | None = None,
        min_score: float = 0.3,
    ) -> None:
        self.mosaic = mosaic
        self.method = method
        self.search_radius_m = search_radius_m
        self.min_score = min_score

        # Pre-convert mosaic to BGR for per-channel matching
        self._mosaic_bgr = cv2.cvtColor(mosaic.image, cv2.COLOR_RGB2BGR)

    def match(
        self,
        frame: Image.Image | np.ndarray,
        alt_m: float,
        fov_deg: float,
        ref_lat: float | None = None,
        ref_lon: float | None = None,
        raw: bool = False,
    ) -> dict | None:
        """
        Find the best match for a camera frame in the mosaic.

        Parameters
        ----------
        frame    : camera frame (PIL Image or numpy RGB array)
        alt_m    : flight altitude in metres
        fov_deg  : camera FOV in degrees
        ref_lat, ref_lon : reference position for search-radius constraint
        raw      : if True, frame is already at native mosaic resolution
                   (from render_raw) — skip resize

        Returns dict with keys: lat_center, lon_center, score, distance,
        pixel_x, pixel_y, tile_id, rank — or None if no match.
        """
        if isinstance(frame, Image.Image):
            frame_arr = np.array(frame)
        else:
            frame_arr = frame

        if raw:
            # Frame is already at mosaic pixel scale — use directly
            template_bgr = cv2.cvtColor(frame_arr, cv2.COLOR_RGB2BGR)
            fp_px = template_bgr.shape[0]
        else:
            # Compute expected footprint size and resize
            fp_m = 2.0 * alt_m * math.tan(math.radians(fov_deg / 2))
            fp_px = int(fp_m / self.mosaic.gsd_m)
            if fp_px < 8:
                return None
            template_bgr = cv2.cvtColor(frame_arr, cv2.COLOR_RGB2BGR)
            template_bgr = cv2.resize(template_bgr, (fp_px, fp_px),
                                      interpolation=cv2.INTER_LINEAR)

        if fp_px < 8:
            return None

        # Determine search region
        search_img, offset_x, offset_y = self._get_search_region(
            ref_lat, ref_lon, fp_px,
        )

        # Template must be smaller than search region
        if (template_bgr.shape[0] > search_img.shape[0] or
                template_bgr.shape[1] > search_img.shape[1]):
            return None

        # Per-channel matching — average the correlation maps
        channels_search = cv2.split(search_img)
        channels_templ = cv2.split(template_bgr)

        result_sum = None
        for ch_s, ch_t in zip(channels_search, channels_templ):
            r = cv2.matchTemplate(ch_s, ch_t, self.method)
            if result_sum is None:
                result_sum = r.astype(np.float64)
            else:
                result_sum += r
        result = (result_sum / 3.0).astype(np.float32)

        _, max_val, _, max_loc = cv2.minMaxLoc(result)
        score = float(max_val)

        if score < self.min_score:
            return None

        # max_loc is top-left of the match; compute center
        match_cx = max_loc[0] + fp_px / 2 + offset_x
        match_cy = max_loc[1] + fp_px / 2 + offset_y

        # Convert pixel -> lat/lon
        lat, lon = self.mosaic.pixel_to_latlon(match_cx, match_cy)

        return {
            "lat_center": lat,
            "lon_center": lon,
            "score": score,
            "distance": 1.0 - score,
            "pixel_x": float(match_cx),
            "pixel_y": float(match_cy),
            "tile_id": -1,
            "rank": 0,
        }

    def _get_search_region(
        self,
        ref_lat: float | None,
        ref_lon: float | None,
        fp_px: int,
    ) -> tuple[np.ndarray, int, int]:
        """Return (search_image_bgr, offset_x, offset_y)."""
        if (ref_lat is not None and ref_lon is not None
                and self.search_radius_m is not None):
            ref_px, ref_py = self.mosaic.latlon_to_pixel(ref_lat, ref_lon)
            r_px = int(self.search_radius_m / self.mosaic.gsd_m)

            x0 = max(0, int(ref_px) - r_px)
            y0 = max(0, int(ref_py) - r_px)
            x1 = min(self._mosaic_bgr.shape[1], int(ref_px) + r_px)
            y1 = min(self._mosaic_bgr.shape[0], int(ref_py) + r_px)

            if (x1 - x0) >= fp_px and (y1 - y0) >= fp_px:
                return self._mosaic_bgr[y0:y1, x0:x1], x0, y0

        return self._mosaic_bgr, 0, 0
