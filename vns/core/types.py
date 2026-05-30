"""Small shared data objects used at module boundaries."""

from __future__ import annotations

from dataclasses import dataclass
from math import isnan
from typing import Any


@dataclass(frozen=True)
class GeoPoint:
    lat: float
    lon: float

    def as_tuple(self) -> tuple[float, float]:
        return self.lat, self.lon


@dataclass(frozen=True)
class BoundingBox:
    lat_min: float
    lat_max: float
    lon_min: float
    lon_max: float

    @classmethod
    def from_mapping(cls, data: dict[str, Any]) -> "BoundingBox":
        return cls(
            lat_min=float(data["lat_min"]),
            lat_max=float(data["lat_max"]),
            lon_min=float(data["lon_min"]),
            lon_max=float(data["lon_max"]),
        )

    def center(self) -> GeoPoint:
        return GeoPoint(
            lat=(self.lat_min + self.lat_max) / 2.0,
            lon=(self.lon_min + self.lon_max) / 2.0,
        )

    def as_dict(self) -> dict[str, float]:
        return {
            "lat_min": self.lat_min,
            "lat_max": self.lat_max,
            "lon_min": self.lon_min,
            "lon_max": self.lon_max,
        }


@dataclass(frozen=True)
class MatchCandidate:
    lat_center: float
    lon_center: float
    distance: float
    rank: int = 0
    tile_id: int = -1
    score: float | None = None
    pixel_x: float | None = None
    pixel_y: float | None = None

    @classmethod
    def from_mapping(cls, data: dict[str, Any]) -> "MatchCandidate":
        return cls(
            lat_center=float(data["lat_center"]),
            lon_center=float(data["lon_center"]),
            distance=float(data["distance"]),
            rank=int(data.get("rank", 0)),
            tile_id=int(data.get("tile_id", -1)),
            score=None if data.get("score") is None else float(data["score"]),
            pixel_x=None if data.get("pixel_x") is None else float(data["pixel_x"]),
            pixel_y=None if data.get("pixel_y") is None else float(data["pixel_y"]),
        )


@dataclass(frozen=True)
class LocalizationRecord:
    t_sec: float
    true_lat: float
    true_lon: float
    est_lat: float
    est_lon: float
    error_m: float
    status: str
    distance: float


@dataclass(frozen=True)
class MetricsSummary:
    total_frames: int
    valid_frames: int
    skipped_frames: int
    held_frames: int
    mean_error_m: float
    cep50_m: float
    cep90_m: float
    cep95_m: float
    max_error_m: float
    under_100m_pct: float
    under_300m_pct: float
    fps: float | None = None

    @property
    def valid_frame_rate(self) -> float:
        if self.total_frames == 0:
            return 0.0
        return self.valid_frames / self.total_frames

    @property
    def has_errors(self) -> bool:
        return not isnan(self.mean_error_m)
