"""Serializable runtime events for headless VBN runs and debug frontends."""

from __future__ import annotations

import base64
import io
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class PositionEstimate:
    lat: float
    lon: float
    alt_m: float | None = None
    heading_deg: float | None = None

    def to_dict(self) -> dict[str, float | None]:
        return asdict(self)


@dataclass(frozen=True)
class RuntimeCandidate:
    lat: float
    lon: float
    distance: float | None = None
    score: float | None = None
    tile_id: int | None = None
    rank: int | None = None

    @classmethod
    def from_match(cls, match: dict[str, Any]) -> "RuntimeCandidate":
        return cls(
            lat=float(match["lat_center"]),
            lon=float(match["lon_center"]),
            distance=None if match.get("distance") is None else float(match["distance"]),
            score=None if match.get("score") is None else float(match["score"]),
            tile_id=None if match.get("tile_id") is None else int(match["tile_id"]),
            rank=None if match.get("rank") is None else int(match["rank"]),
        )

    def to_dict(self) -> dict[str, float | int | None]:
        return asdict(self)


@dataclass(frozen=True)
class TestFlightEvent:
    frame_index: int
    total_frames: int
    t_sec: float
    matcher: str
    status: str
    true_position: PositionEstimate
    estimated_position: PositionEstimate | None
    footprint: list[dict[str, float]]
    error_m: float | None
    estimated_footprint: list[dict[str, float]] | None = None
    gate_radius_m: float | None = None
    candidates: list[RuntimeCandidate] = field(default_factory=list)
    camera_frame_b64: str | None = None
    camera_frame_format: str | None = None
    matcher_debug: dict[str, Any] | None = None
    # Slippy-map zoom of the tile mosaic; lets the viewer draw each candidate's
    # full tile footprint (candidate lat/lon are tile centers at this zoom).
    zoom: int | None = None
    # Predicted 1-sigma position uncertainty (metres) of the accepted fix, from
    # the geometric match evidence. None on held/skipped frames.
    uncertainty_m: float | None = None
    # Low-rate scheduler bookkeeping: did the expensive relocalizer run this frame,
    # and why (start/periodic/track_lost/uncertainty/coast). Defaults mean "ran".
    low_rate_ran: bool = True
    schedule_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "frame_index": self.frame_index,
            "total_frames": self.total_frames,
            "t_sec": self.t_sec,
            "matcher": self.matcher,
            "status": self.status,
            "true_position": self.true_position.to_dict(),
            "estimated_position": (
                None if self.estimated_position is None else self.estimated_position.to_dict()
            ),
            "footprint": self.footprint,
            "estimated_footprint": self.estimated_footprint,
            "error_m": self.error_m,
            "gate_radius_m": self.gate_radius_m,
            "candidates": [candidate.to_dict() for candidate in self.candidates],
            "camera_frame_b64": self.camera_frame_b64,
            "camera_frame_format": self.camera_frame_format,
            "matcher_debug": self.matcher_debug,
            "zoom": self.zoom,
            "uncertainty_m": self.uncertainty_m,
            "low_rate_ran": self.low_rate_ran,
            "schedule_reason": self.schedule_reason,
        }


TestFlightEvent.__test__ = False


def encode_frame_b64(frame: Any, *, image_format: str = "JPEG", quality: int = 80) -> str:
    """Encode a PIL/numpy frame for JSON transport."""
    if isinstance(frame, Image.Image):
        image = frame.convert("RGB")
    elif isinstance(frame, np.ndarray):
        image = Image.fromarray(frame).convert("RGB")
    else:
        raise TypeError(f"Unsupported frame type: {type(frame)!r}")

    buffer = io.BytesIO()
    save_kwargs: dict[str, Any] = {}
    if image_format.upper() in {"JPEG", "JPG"}:
        save_kwargs["quality"] = quality
    image.save(buffer, format=image_format, **save_kwargs)
    return base64.b64encode(buffer.getvalue()).decode("ascii")
