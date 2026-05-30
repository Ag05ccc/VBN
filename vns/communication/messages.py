"""Stable message objects for simulator/localizer/autopilot boundaries."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class NavigationState:
    """Vehicle state needed by camera rendering and localization."""

    t_sec: float
    lat: float
    lon: float
    alt_m: float
    heading_deg: float
    pitch_deg: float = 0.0
    roll_deg: float = 0.0
    vel_north_ms: float = 0.0
    vel_east_ms: float = 0.0
    vel_down_ms: float = 0.0
    source: str = "unknown"

    @classmethod
    def from_sim_state(cls, state: Any, source: str = "simulation") -> "NavigationState":
        """Create a boundary message from a simulator state object."""
        return cls(
            t_sec=float(state.t_sec),
            lat=float(state.lat),
            lon=float(state.lon),
            alt_m=float(state.alt_m),
            heading_deg=float(state.heading_deg),
            pitch_deg=float(getattr(state, "pitch_deg", 0.0)),
            roll_deg=float(getattr(state, "roll_deg", 0.0)),
            vel_north_ms=float(getattr(state, "vel_north_ms", 0.0)),
            vel_east_ms=float(getattr(state, "vel_east_ms", 0.0)),
            vel_down_ms=float(getattr(state, "vel_down_ms", 0.0)),
            source=source,
        )

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ImuSample:
    """A single inertial measurement decoded from autopilot telemetry.

    Specific force (accelerometer, body frame, m/s^2) and angular rate
    (gyroscope, body frame, rad/s). This is the canonical inertial sample the
    telemetry receiver PRODUCES from incoming MAVLink ``RAW_IMU`` /
    ``SCALED_IMU`` messages, and that the high_rate INS path (M2) consumes for
    dead-reckoning propagation.

    Units are SI to match the high_rate INS expectations:
    * ``accel_x/y/z`` -- specific force in m/s^2 (body x/y/z).
    * ``gyro_x/y/z``  -- angular rate in rad/s (body x/y/z).
    """

    t_sec: float
    accel_x: float
    accel_y: float
    accel_z: float
    gyro_x: float
    gyro_y: float
    gyro_z: float
    source: str = "autopilot"

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CameraFrameRequest:
    """Request to render or capture a camera frame for a navigation state."""

    state: NavigationState
    fov_deg: float
    output_size_px: int = 224
    attitude_warp: bool = True

    def as_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["state"] = self.state.as_dict()
        return data


@dataclass(frozen=True)
class LocalizerEstimate:
    """GPS-like position estimate produced by the visual localizer."""

    t_sec: float
    lat: float
    lon: float
    error_m: float | None = None
    confidence: float | None = None
    status: str = "unknown"
    source: str = "vns"

    @classmethod
    def from_match_record(cls, record: dict[str, Any], source: str = "vns") -> "LocalizerEstimate":
        """Create an estimate from a localization record dict."""
        return cls(
            t_sec=float(record["t_sec"]),
            lat=float(record["est_lat"]),
            lon=float(record["est_lon"]),
            error_m=None if record.get("error_m") is None else float(record["error_m"]),
            confidence=None if record.get("distance") is None else float(record["distance"]),
            status=str(record.get("status", "unknown")),
            source=source,
        )

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class AutopilotCommand:
    """Command/measurement payload intended for a future autopilot adapter."""

    t_sec: float
    command_type: str
    payload: dict[str, Any]

    @classmethod
    def gps_injection(cls, estimate: LocalizerEstimate) -> "AutopilotCommand":
        """Build a GPS injection command from a localizer estimate."""
        return cls(
            t_sec=estimate.t_sec,
            command_type="gps_injection",
            payload={
                "lat": estimate.lat,
                "lon": estimate.lon,
                "status": estimate.status,
                "source": estimate.source,
                "error_m": estimate.error_m,
                "confidence": estimate.confidence,
            },
        )

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)
