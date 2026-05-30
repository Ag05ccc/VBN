"""Core shared types and helpers for the VNS prototype."""

from .geo import (
    EARTH_RADIUS_M,
    bearing_deg,
    haversine_m,
    normalize_heading_error,
    route_length_m,
)
from .types import BoundingBox, GeoPoint, LocalizationRecord, MatchCandidate, MetricsSummary

__all__ = [
    "EARTH_RADIUS_M",
    "bearing_deg",
    "haversine_m",
    "normalize_heading_error",
    "route_length_m",
    "BoundingBox",
    "GeoPoint",
    "LocalizationRecord",
    "MatchCandidate",
    "MetricsSummary",
]
