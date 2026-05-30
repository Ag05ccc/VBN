"""Reusable waypoint route builders for simulation runs."""

from __future__ import annotations

import math
from typing import Callable

Waypoint = tuple[float, float]
RouteBuilder = Callable[..., list[Waypoint]]


def rectangular_route(
    lat_min: float, lat_max: float,
    lon_min: float, lon_max: float,
    margin: float = 0.1,
) -> list[Waypoint]:
    """
    Return a 4-corner clockwise rectangle route inside the AOI.

    *margin* shrinks the route inward as a fraction of the AOI extent.
    """
    lat_span = lat_max - lat_min
    lon_span = lon_max - lon_min
    m_lat = lat_span * margin
    m_lon = lon_span * margin

    sw = (lat_min + m_lat, lon_min + m_lon)
    nw = (lat_max - m_lat, lon_min + m_lon)
    ne = (lat_max - m_lat, lon_max - m_lon)
    se = (lat_min + m_lat, lon_max - m_lon)
    return [sw, nw, ne, se]


def diagonal_route(
    lat_min: float, lat_max: float,
    lon_min: float, lon_max: float,
    margin: float = 0.1,
) -> list[Waypoint]:
    """SW -> NE -> NW -> SE zigzag diagonal across the AOI."""
    lat_span = lat_max - lat_min
    lon_span = lon_max - lon_min
    m_lat = lat_span * margin
    m_lon = lon_span * margin

    sw = (lat_min + m_lat, lon_min + m_lon)
    nw = (lat_max - m_lat, lon_min + m_lon)
    ne = (lat_max - m_lat, lon_max - m_lon)
    se = (lat_min + m_lat, lon_max - m_lon)
    return [sw, ne, nw, se]


def lawnmower_route(
    lat_min: float, lat_max: float,
    lon_min: float, lon_max: float,
    margin: float = 0.1,
    n_legs: int = 5,
) -> list[Waypoint]:
    """Lawnmower/survey pattern with parallel north-south legs across the AOI."""
    lat_span = lat_max - lat_min
    lon_span = lon_max - lon_min
    m_lat = lat_span * margin
    m_lon = lon_span * margin

    lat_lo = lat_min + m_lat
    lat_hi = lat_max - m_lat
    lon_lo = lon_min + m_lon
    lon_hi = lon_max - m_lon

    wps: list[Waypoint] = []
    for i in range(n_legs):
        lon = lon_lo + (lon_hi - lon_lo) * i / max(n_legs - 1, 1)
        if i % 2 == 0:
            wps.append((lat_lo, lon))
            wps.append((lat_hi, lon))
        else:
            wps.append((lat_hi, lon))
            wps.append((lat_lo, lon))
    return wps


def figure8_route(
    lat_min: float, lat_max: float,
    lon_min: float, lon_max: float,
    margin: float = 0.15,
    n_points: int = 32,
) -> list[Waypoint]:
    """Figure-8 pattern for testing turns and revisiting areas."""
    lat_span = lat_max - lat_min
    lon_span = lon_max - lon_min
    m_lat = lat_span * margin
    m_lon = lon_span * margin

    center_lat = (lat_min + lat_max) / 2
    center_lon = (lon_min + lon_max) / 2
    r_lat = (lat_span / 2 - m_lat) * 0.8
    r_lon = (lon_span / 2 - m_lon) * 0.8

    wps: list[Waypoint] = []
    for i in range(n_points):
        t = 2 * math.pi * i / n_points
        lat = center_lat + r_lat * math.sin(t)
        lon = center_lon + r_lon * math.sin(2 * t) / 2
        wps.append((lat, lon))
    return wps


def cross_route(
    lat_min: float, lat_max: float,
    lon_min: float, lon_max: float,
    margin: float = 0.1,
) -> list[Waypoint]:
    """Cross pattern: center -> north -> center -> east -> center -> south -> center -> west."""
    lat_span = lat_max - lat_min
    lon_span = lon_max - lon_min
    m_lat = lat_span * margin
    m_lon = lon_span * margin

    c = ((lat_min + lat_max) / 2, (lon_min + lon_max) / 2)
    n = (lat_max - m_lat, c[1])
    s = (lat_min + m_lat, c[1])
    e = (c[0], lon_max - m_lon)
    w = (c[0], lon_min + m_lon)
    return [c, n, c, e, c, s, c, w]


ROUTE_BUILDERS: dict[str, RouteBuilder] = {
    "rectangle": rectangular_route,
    "diagonal": diagonal_route,
    "lawnmower": lawnmower_route,
    "figure8": figure8_route,
    "cross": cross_route,
}
