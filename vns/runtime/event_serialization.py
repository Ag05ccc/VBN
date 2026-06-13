"""Atlas/GUI serialization helpers for runtime localization events.

These are *pure* functions that turn matcher output and mosaic crops into the
JSON-/base64-friendly debug payload the Atlas GUI and saved run logs consume.
They were extracted verbatim from ``vns.runtime.test_flight`` so that the runtime
god-object shrinks toward "build modules + run loop + adapt events", with the
Atlas-presentation concern living on its own. ``test_flight`` re-imports them, so
its public surface (including ``test_flight._lightglue_match_viz_b64``, used by
tests) is unchanged.

Nothing here depends on ``TestFlightRunner`` state — every function is a pure
transform of dicts/arrays, which is exactly why the move is behavior-preserving.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from vns.runtime.events import encode_frame_b64

logger = logging.getLogger(__name__)


def matcher_debug(match: dict[str, Any] | None) -> dict[str, Any] | None:
    if not match or "n_matches" not in match:
        return None

    return {
        "type": "lightglue",
        "score": finite_float(match.get("score")),
        "n_matches": optional_int(match.get("n_matches")),
        "n_inliers": optional_int(match.get("n_inliers")),
        "n_kp_query": optional_int(match.get("n_kp_query")),
        "n_kp_mosaic": optional_int(match.get("n_kp_mosaic")),
        "query_keypoints": points(match.get("kp_query_matched"), limit=60),
        "mosaic_keypoints": points(match.get("kp_mosaic_matched"), limit=60),
        "mosaic_crop_origin": tuple2(match.get("mosaic_crop_origin")),
        "mosaic_crop_size": tuple2(match.get("mosaic_crop_size")),
        "search_radius_m": finite_float(match.get("search_radius_m")),
    }


def matcher_debug_from_output(debug: dict[str, Any]) -> dict[str, Any] | None:
    if not isinstance(debug, dict):
        return None
    out = {
        "type": debug.get("type", "lightglue"),
        "search_radius_m": finite_float(debug.get("search_radius_m")),
        "search_center_lat": finite_float(debug.get("search_center_lat")),
        "search_center_lon": finite_float(debug.get("search_center_lon")),
        "elapsed_since_last_good_s": finite_float(debug.get("elapsed_since_last_good_s")),
    }
    if "retrieval" in debug:
        out["retrieval"] = debug["retrieval"]
    if "query_preprocess" in debug:
        out["query_preprocess"] = debug["query_preprocess"]
    return out


def search_area_bounds(debug: dict[str, Any]) -> dict[str, Any] | None:
    lat = debug.get("search_center_lat")
    lon = debug.get("search_center_lon")
    radius_m = debug.get("search_radius_m")
    if lat is None or lon is None or radius_m is None:
        return None
    try:
        lat = float(lat)
        lon = float(lon)
        radius_m = float(radius_m)
    except (TypeError, ValueError):
        return None
    if radius_m <= 0:
        return None

    dlat = radius_m / 111_000.0
    cos_lat = max(0.01, abs(np.cos(np.radians(lat))))
    dlon = radius_m / (111_000.0 * cos_lat)
    lat_min = lat - dlat
    lat_max = lat + dlat
    lon_min = lon - dlon
    lon_max = lon + dlon
    return {
        "lat_min": lat_min,
        "lat_max": lat_max,
        "lon_min": lon_min,
        "lon_max": lon_max,
        "polygon": [
            {"lat": lat_max, "lon": lon_min},
            {"lat": lat_max, "lon": lon_max},
            {"lat": lat_min, "lon": lon_max},
            {"lat": lat_min, "lon": lon_min},
        ],
        "source": "dynamic_search_radius",
    }


def mosaic_crop_b64(
    image: Any,
    origin: Any,
    size: Any,
    *,
    image_format: str,
) -> str | None:
    """Encode the mosaic search-area crop so the GUI can show it beside the camera frame."""
    if image is None or origin is None or size is None:
        return None
    try:
        x0, y0 = int(origin[0]), int(origin[1])
        w, h = int(size[0]), int(size[1])
    except (TypeError, ValueError, IndexError):
        return None
    if w <= 0 or h <= 0:
        return None
    x0 = max(0, x0)
    y0 = max(0, y0)
    crop = image[y0:y0 + h, x0:x0 + w]  # numpy clamps the upper bound to the image edge
    if crop.size == 0:
        return None
    return encode_frame_b64(crop, image_format=image_format)


def mosaic_crop_bounds(mosaic: Any, origin: Any, size: Any) -> dict[str, Any] | None:
    if mosaic is None or origin is None or size is None:
        return None
    try:
        x0, y0 = float(origin[0]), float(origin[1])
        w, h = float(size[0]), float(size[1])
    except (TypeError, ValueError, IndexError):
        return None
    if w <= 0 or h <= 0 or not hasattr(mosaic, "pixel_to_latlon"):
        return None

    x1 = x0 + w
    y1 = y0 + h
    corners = [
        mosaic.pixel_to_latlon(x0, y0),
        mosaic.pixel_to_latlon(x1, y0),
        mosaic.pixel_to_latlon(x1, y1),
        mosaic.pixel_to_latlon(x0, y1),
    ]
    points_out = [{"lat": float(lat), "lon": float(lon)} for lat, lon in corners]
    lats = [point["lat"] for point in points_out]
    lons = [point["lon"] for point in points_out]
    return {
        "lat_min": min(lats),
        "lat_max": max(lats),
        "lon_min": min(lons),
        "lon_max": max(lons),
        "polygon": points_out,
    }


def lightglue_match_viz_b64(
    frame: Any,
    mosaic_image: Any,
    match: dict[str, Any],
    *,
    image_format: str,
) -> str | None:
    if frame is None or mosaic_image is None:
        return None
    origin = match.get("mosaic_crop_origin")
    size = match.get("mosaic_crop_size")
    if origin is None or size is None:
        return None
    try:
        x0, y0 = int(origin[0]), int(origin[1])
        w, h = int(size[0]), int(size[1])
    except (TypeError, ValueError, IndexError):
        return None
    if w <= 0 or h <= 0:
        return None

    x0 = max(0, x0)
    y0 = max(0, y0)
    mosaic_crop = mosaic_image[y0:y0 + h, x0:x0 + w]
    if mosaic_crop.size == 0:
        return None

    try:
        import cv2
        from vns.matching.lightglue_matcher import LightGlueMatcher

        query = np.asarray(frame)
        viz_bgr = LightGlueMatcher.draw_matches(query, mosaic_crop, match)
        viz_rgb = cv2.cvtColor(viz_bgr, cv2.COLOR_BGR2RGB)
    except Exception:
        logger.exception("Failed to build LightGlue match visualization")
        return None

    return encode_frame_b64(viz_rgb, image_format=image_format, quality=85)


def points(value: Any, *, limit: int) -> list[dict[str, float]]:
    if value is None:
        return []
    arr = np.asarray(value, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] < 2:
        return []
    return [
        {"x": float(point[0]), "y": float(point[1])}
        for point in arr[:limit]
        if np.isfinite(point[0]) and np.isfinite(point[1])
    ]


def tuple2(value: Any) -> list[float] | None:
    if value is None or len(value) < 2:
        return None
    return [float(value[0]), float(value[1])]


def optional_int(value: Any) -> int | None:
    if value is None:
        return None
    return int(value)


def finite_float(value: Any) -> float | None:
    if value is None:
        return None
    value = float(value)
    return value if np.isfinite(value) else None


__all__ = [
    "finite_float",
    "lightglue_match_viz_b64",
    "matcher_debug",
    "matcher_debug_from_output",
    "mosaic_crop_b64",
    "mosaic_crop_bounds",
    "optional_int",
    "points",
    "search_area_bounds",
    "tuple2",
]
