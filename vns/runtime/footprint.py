"""Camera footprint helpers for runtime/debug visualization."""

from __future__ import annotations

import math

from vns.core.geo import EARTH_RADIUS_M


def camera_footprint_polygon(
    *,
    lat: float,
    lon: float,
    alt_m: float,
    fov_deg: float,
    heading_deg: float = 0.0,
) -> list[dict[str, float]]:
    """
    Return a simple square ground footprint polygon.

    This first version intentionally ignores pitch/roll and lens distortion.
    It is good enough for debug overlays and can be replaced later with a more
    physical camera projection.
    """
    side_m = 2.0 * alt_m * math.tan(math.radians(fov_deg / 2.0))
    half = side_m / 2.0
    heading = math.radians(heading_deg)

    # Body coordinates are (right_m, forward_m).
    body_corners = [
        (-half, half),
        (half, half),
        (half, -half),
        (-half, -half),
    ]
    return [
        _offset_latlon(
            lat,
            lon,
            east_m=right_m * math.cos(heading) + forward_m * math.sin(heading),
            north_m=-right_m * math.sin(heading) + forward_m * math.cos(heading),
        )
        for right_m, forward_m in body_corners
    ]


def _offset_latlon(lat: float, lon: float, *, east_m: float, north_m: float) -> dict[str, float]:
    lat_rad = math.radians(lat)
    dlat = math.degrees(north_m / EARTH_RADIUS_M)
    cos_lat = max(1e-9, math.cos(lat_rad))
    dlon = math.degrees(east_m / (EARTH_RADIUS_M * cos_lat))
    return {"lat": lat + dlat, "lon": lon + dlon}
