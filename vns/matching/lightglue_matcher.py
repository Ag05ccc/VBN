"""
SuperPoint + LightGlue keypoint matching for visual localization.

Unlike CLS/patch methods that compare global or grid features, this
extracts sparse keypoints (corners, edges, blobs) and matches them
geometrically. Handles boundary misalignment naturally because
keypoints don't care about crop boundaries.

Flow:
1. Extract SuperPoint keypoints from query camera frame
2. Extract SuperPoint keypoints from a local mosaic crop around ref position
3. Match keypoints with LightGlue
4. Estimate position from matched keypoints (homography or translation)
"""

from __future__ import annotations

import logging
import math
from typing import Optional

import cv2
import numpy as np
import torch

from vns.simulation.mosaic import TileMosaic

logger = logging.getLogger(__name__)


def gsd_crop_scale(
    alt_m: float | None,
    fov_deg: float,
    query_w: int,
    mosaic_gsd_m: float,
    *,
    min_scale: float = 0.25,
    max_scale: float = 4.0,
) -> tuple[float, bool]:
    """Scale factor to resample a mosaic crop to the camera's ground sampling.

    LightGlue/SuperPoint matches best when the query frame and the map crop have
    a similar metres-per-pixel. The camera GSD changes with altitude, while the
    mosaic crop is fixed at the tile GSD. This returns ``(scale, clamped)`` where
    ``scale = mosaic_gsd / camera_gsd``: resizing the crop by ``scale`` makes its
    per-pixel ground size equal to the camera's. ``scale > 1`` upsamples (low
    altitude / finer camera), ``scale < 1`` downsamples (high altitude).

    Returns ``(1.0, False)`` when inputs are unusable, so callers can apply the
    result unconditionally (``/ scale`` is then a no-op).
    """
    if alt_m is None or alt_m <= 0 or query_w <= 0 or mosaic_gsd_m <= 0:
        return 1.0, False
    half_fov = math.radians(fov_deg) / 2.0
    footprint_m = 2.0 * alt_m * math.tan(half_fov)
    camera_gsd_m = footprint_m / query_w
    if camera_gsd_m <= 0:
        return 1.0, False
    raw = mosaic_gsd_m / camera_gsd_m
    clamped = min(max_scale, max(min_scale, raw))
    return clamped, (clamped != raw)


class LightGlueMatcher:
    """
    Localize a camera frame on the mosaic using SuperPoint + LightGlue.

    Parameters
    ----------
    mosaic           : satellite tile mosaic
    device           : 'cuda' or 'cpu'
    max_keypoints    : max SuperPoint keypoints per image
    search_radius_m  : crop this radius around ref position for matching
    min_matches      : minimum matched keypoints to accept result
    """

    def __init__(
        self,
        mosaic: TileMosaic,
        device: str = "auto",
        max_keypoints: int = 1024,
        search_radius_m: float = 2000.0,
        min_matches: int = 10,
        match_gsd: bool = False,
        min_gsd_scale: float = 0.25,
        max_gsd_scale: float = 4.0,
    ) -> None:
        from lightglue import LightGlue, SuperPoint

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.mosaic = mosaic
        self.search_radius_m = search_radius_m
        self.min_matches = min_matches
        # When True, resample the map crop to the camera GSD before matching so
        # SuperPoint/LightGlue see comparable feature scales across altitudes.
        # Off by default: on synthetic (crop-from-mosaic) frames SuperPoint is
        # already scale-robust to ~2.5x, so resampling only adds blur. Intended
        # for real imagery / extreme scale gaps. See LAST_POINT_CHECKPOINT.md.
        self.match_gsd = match_gsd
        self.min_gsd_scale = min_gsd_scale
        self.max_gsd_scale = max_gsd_scale

        self.superpoint = SuperPoint(max_num_keypoints=max_keypoints).eval().to(device)
        self.lightglue = LightGlue(features="superpoint").eval().to(device)

        logger.info("LightGlueMatcher ready: device=%s, max_kp=%d, search_r=%.0fm, min_matches=%d",
                     device, max_keypoints, search_radius_m, min_matches)

    def _extract(self, image_gray: np.ndarray) -> dict:
        """Extract SuperPoint features from a grayscale image."""
        if image_gray.dtype != np.float32:
            image_gray = image_gray.astype(np.float32) / 255.0
        tensor = torch.from_numpy(image_gray)[None, None].to(self.device)  # (1, 1, H, W)
        with torch.no_grad():
            feats = self.superpoint.extract(tensor)
        return feats

    def match(
        self,
        query_image: np.ndarray,
        ref_lat: float,
        ref_lon: float,
        alt_m: float = 150.0,
        fov_deg: float = 60.0,
        heading_deg: float = 0.0,
        search_radius_m: float | None = None,
    ) -> Optional[dict]:
        """
        Match a query camera frame against the mosaic near (ref_lat, ref_lon).

        Parameters
        ----------
        query_image : RGB or grayscale camera frame (numpy array)
        ref_lat, ref_lon : approximate position to search around
        alt_m, fov_deg : for logging/debugging
        heading_deg : aircraft heading — used to de-rotate query back to north-up

        Returns dict with lat_center, lon_center, score, etc. or None.
        """
        # Convert query to grayscale
        if query_image.ndim == 3:
            query_gray = cv2.cvtColor(query_image, cv2.COLOR_RGB2GRAY)
            query_viz = query_image
        else:
            query_gray = query_image
            query_viz = query_image

        # De-rotate query to north-up (mosaic is always north-up)
        if abs(heading_deg) > 1.0:
            h, w = query_gray.shape[:2]
            M = cv2.getRotationMatrix2D((w / 2, h / 2), heading_deg, 1.0)
            query_gray = cv2.warpAffine(query_gray, M, (w, h),
                                         borderMode=cv2.BORDER_REFLECT_101)
            query_viz = cv2.warpAffine(query_viz, M, (w, h),
                                       borderMode=cv2.BORDER_REFLECT_101)

        # Crop mosaic around ref position
        ref_px, ref_py = self.mosaic.latlon_to_pixel(ref_lat, ref_lon)
        search_radius_m = self.search_radius_m if search_radius_m is None else search_radius_m
        r_px = int(search_radius_m / self.mosaic.gsd_m)

        # Mosaic crop bounds (in pixels)
        x0 = max(0, int(ref_px) - r_px)
        y0 = max(0, int(ref_py) - r_px)
        x1 = min(self.mosaic.width, int(ref_px) + r_px)
        y1 = min(self.mosaic.height, int(ref_py) + r_px)

        if x1 - x0 < 64 or y1 - y0 < 64:
            return None

        mosaic_crop = self.mosaic.image[y0:y1, x0:x1]
        mosaic_gray = cv2.cvtColor(mosaic_crop, cv2.COLOR_RGB2GRAY)

        # Dynamic GSD: resample the map crop to the camera's metres-per-pixel so
        # keypoint scales match. The matched crop-pixel coords are later divided
        # by gsd_scale to map back to the ORIGINAL crop (and full mosaic) space.
        qh, qw = query_gray.shape[:2]
        gsd_scale = 1.0
        gsd_clamped = False
        camera_gsd_m = None
        if self.match_gsd:
            gsd_scale, gsd_clamped = gsd_crop_scale(
                alt_m, fov_deg, qw, self.mosaic.gsd_m,
                min_scale=self.min_gsd_scale, max_scale=self.max_gsd_scale,
            )
            if alt_m and alt_m > 0:
                camera_gsd_m = (2.0 * alt_m * math.tan(math.radians(fov_deg) / 2.0)) / max(1, qw)
            if abs(gsd_scale - 1.0) <= 0.05:
                gsd_scale = 1.0
            else:
                new_w = max(16, int(round(mosaic_gray.shape[1] * gsd_scale)))
                new_h = max(16, int(round(mosaic_gray.shape[0] * gsd_scale)))
                interp = cv2.INTER_AREA if gsd_scale < 1.0 else cv2.INTER_LINEAR
                mosaic_gray = cv2.resize(mosaic_gray, (new_w, new_h), interpolation=interp)

        # Extract keypoints
        feats0 = self._extract(query_gray)
        feats1 = self._extract(mosaic_gray)

        n_kp0 = feats0["keypoints"].shape[1]
        n_kp1 = feats1["keypoints"].shape[1]

        if n_kp0 < 5 or n_kp1 < 5:
            return None

        # Match with LightGlue
        with torch.no_grad():
            matches_result = self.lightglue({"image0": feats0, "image1": feats1})

        matches = matches_result["matches"][0].cpu()  # (N, 2) indices
        valid = matches[:, 0] >= 0
        matches = matches[valid]

        n_matches = len(matches)
        if n_matches < self.min_matches:
            return None

        # Get matched keypoint coordinates
        kp0_all = feats0["keypoints"][0].cpu()
        kp1_all = feats1["keypoints"][0].cpu()
        kp0 = kp0_all[matches[:, 0]].numpy()
        kp1 = kp1_all[matches[:, 1]].numpy()

        # Get per-match scores (index into matching_scores using match indices)
        scores_raw = matches_result.get("matching_scores0")
        if scores_raw is not None:
            scores_raw = scores_raw[0].cpu()
            match_scores = scores_raw[matches[:, 0]].numpy()
        else:
            match_scores = np.ones(n_matches)

        # Estimate transform: query → mosaic crop
        # Use homography for perspective, or just translation for simple case
        if n_matches >= 8:
            H, inlier_mask = cv2.findHomography(kp0, kp1, cv2.RANSAC, 5.0)
            if H is None:
                return None
            n_inliers = int(inlier_mask.sum())
            if n_inliers < self.min_matches:
                return None
        else:
            # Simple translation estimate from median offset
            H = None
            n_inliers = n_matches

        # Query center in query coordinates
        qcx, qcy = qw / 2.0, qh / 2.0

        if H is not None:
            # Transform query center to mosaic crop coordinates
            pt = np.array([[[qcx, qcy]]], dtype=np.float32)
            transformed = cv2.perspectiveTransform(pt, H)
            mcx, mcy = transformed[0, 0]
        else:
            # Median translation
            offsets = kp1 - kp0
            mcx = qcx + np.median(offsets[:, 0])
            mcy = qcy + np.median(offsets[:, 1])

        # Resized-crop coords → original-crop coords → full mosaic coords.
        # (gsd_scale == 1.0 when GSD matching is off or already in-band.)
        mosaic_x = x0 + mcx / gsd_scale
        mosaic_y = y0 + mcy / gsd_scale

        # Mosaic coords → lat/lon
        lat, lon = self.mosaic.pixel_to_latlon(mosaic_x, mosaic_y)

        # Score: ratio of inliers to total keypoints
        score = n_inliers / max(n_kp0, 1)

        # Filter to inliers and sort by score (best first)
        if H is not None and inlier_mask is not None:
            inlier_idx = inlier_mask.ravel().astype(bool)
            kp0_inliers = kp0[inlier_idx]
            kp1_inliers = kp1[inlier_idx]
            inlier_scores = match_scores[inlier_idx]
        else:
            kp0_inliers = kp0
            kp1_inliers = kp1
            inlier_scores = match_scores

        # Sort by score descending (best matches first)
        sort_idx = np.argsort(-inlier_scores)
        kp0_inliers = kp0_inliers[sort_idx]
        kp1_inliers = kp1_inliers[sort_idx]
        inlier_scores = inlier_scores[sort_idx]

        # Map matched mosaic keypoints back to ORIGINAL crop pixels so the
        # side-by-side viz (which uses the unscaled crop) stays aligned.
        if gsd_scale != 1.0:
            kp1_inliers = kp1_inliers / gsd_scale

        # All query keypoints (for drawing on camera frame)
        all_kp0 = feats0["keypoints"][0].cpu().numpy()

        return {
            "lat_center": lat,
            "lon_center": lon,
            "score": score,
            "distance": float(1.0 - score),
            "n_matches": n_matches,
            "n_inliers": n_inliers,
            "n_kp_query": n_kp0,
            "n_kp_mosaic": n_kp1,
            "pixel_x": float(mosaic_x),
            "pixel_y": float(mosaic_y),
            "tile_id": -1,
            "rank": 0,
            # Visualization data
            "kp_query_all": all_kp0,           # all keypoints on query
            "kp_query_matched": kp0_inliers,   # matched inlier keypoints on query
            "kp_mosaic_matched": kp1_inliers,  # matched inlier keypoints on mosaic crop
            "query_viz_image": query_viz,       # same query image that keypoints were extracted from
            "mosaic_crop_origin": (x0, y0),    # mosaic pixel origin of the crop
            "mosaic_crop_size": (x1 - x0, y1 - y0),
            "search_radius_m": float(search_radius_m),
            # GSD matching telemetry
            "gsd_scale": float(gsd_scale),
            "gsd_clamped": bool(gsd_clamped),
            "camera_gsd_m": float(camera_gsd_m) if camera_gsd_m is not None else None,
            "mosaic_gsd_m": float(self.mosaic.gsd_m),
        }

    @staticmethod
    def draw_matches(
        query_img: np.ndarray,
        mosaic_crop: np.ndarray,
        result: dict,
        max_draw: int = 30,
        rotate_query_ccw: bool = True,
    ) -> np.ndarray:
        """
        Draw keypoint matches between query and mosaic crop side by side.

        Returns a BGR image ready for cv2.imshow.
        """
        query_for_draw = result.get("query_viz_image", query_img)
        # When the matcher returns its own query visualization image, keypoints
        # are already in that image's coordinate system. Keep it unrotated so
        # the drawn points land on the same pixels LightGlue actually matched.
        rotate_query_ccw = rotate_query_ccw and "query_viz_image" not in result

        # Resize both to same height
        qh, qw = query_for_draw.shape[:2]
        mh, mw = mosaic_crop.shape[:2]
        target_h = max(400, min(600, qh, mh))

        q_scale = target_h / qh
        m_scale = target_h / mh
        q_resized = cv2.resize(query_for_draw, (int(qw * q_scale), target_h))
        m_resized = cv2.resize(mosaic_crop, (int(mw * m_scale), target_h))

        # Convert to BGR if needed
        if q_resized.ndim == 2:
            q_resized = cv2.cvtColor(q_resized, cv2.COLOR_GRAY2BGR)
        elif q_resized.shape[2] == 3:
            q_resized = cv2.cvtColor(q_resized, cv2.COLOR_RGB2BGR)
        if m_resized.ndim == 2:
            m_resized = cv2.cvtColor(m_resized, cv2.COLOR_GRAY2BGR)
        elif m_resized.shape[2] == 3:
            m_resized = cv2.cvtColor(m_resized, cv2.COLOR_RGB2BGR)

        query_w_before_rotate = q_resized.shape[1]

        def query_point_xy(pt: np.ndarray) -> tuple[int, int]:
            x = int(pt[0] * q_scale)
            y = int(pt[1] * q_scale)
            if rotate_query_ccw:
                return y, query_w_before_rotate - 1 - x
            return x, y

        if rotate_query_ccw:
            q_resized = cv2.rotate(q_resized, cv2.ROTATE_90_COUNTERCLOCKWISE)

        qh_r, qw_r = q_resized.shape[:2]
        mh_r, mw_r = m_resized.shape[:2]
        canvas_h = max(qh_r, mh_r)
        q_y0 = (canvas_h - qh_r) // 2
        m_y0 = (canvas_h - mh_r) // 2

        # Side by side
        canvas = np.zeros((canvas_h, qw_r + mw_r, 3), dtype=np.uint8)
        canvas[q_y0:q_y0 + qh_r, :qw_r] = q_resized
        canvas[m_y0:m_y0 + mh_r, qw_r:] = m_resized

        # Draw all query keypoints (dim green dots)
        kp_all = result.get("kp_query_all")
        if kp_all is not None:
            for pt in kp_all:
                x, y = query_point_xy(pt)
                cv2.circle(canvas, (x, y + q_y0), 2, (0, 120, 0), -1)

        # Draw top N matched inlier keypoints and lines (pure green)
        kp_q = result.get("kp_query_matched")
        kp_m = result.get("kp_mosaic_matched")
        if kp_q is not None and kp_m is not None:
            n_draw = min(max_draw, len(kp_q))
            green = (0, 220, 0)
            for i in range(n_draw):
                qx, qy = query_point_xy(kp_q[i])
                qy += q_y0
                mx = int(kp_m[i][0] * m_scale) + qw_r
                my = int(kp_m[i][1] * m_scale) + m_y0

                cv2.circle(canvas, (qx, qy), 3, green, -1)
                cv2.circle(canvas, (mx, my), 3, green, -1)
                cv2.line(canvas, (qx, qy), (mx, my), green, 1, cv2.LINE_AA)

        # Vertical separator line
        cv2.line(canvas, (qw_r, 0), (qw_r, canvas_h), (255, 255, 255), 2)

        # Labels
        cv2.putText(canvas, "Camera Frame", (5, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.putText(canvas, "Mosaic Search Area", (qw_r + 5, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

        n_inliers = result.get("n_inliers", 0)
        n_matches = result.get("n_matches", 0)
        n_kp = result.get("n_kp_query", 0)
        score = result.get("score", 0)
        n_shown = min(max_draw, n_inliers) if kp_q is not None else 0
        cv2.putText(canvas, f"Keypoints: {n_kp}  Matches: {n_matches}  Inliers: {n_inliers}  Showing best {n_shown}",
                    (5, canvas_h - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        return canvas
