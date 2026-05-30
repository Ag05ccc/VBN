"""Constant-velocity motion model for the high-rate relative tracker.

This is the rate-first dead-reckoning core: between (or instead of) visual
frame-to-frame deltas it propagates position with a constant-velocity model
``dpos = vel * dt`` in the local NED frame, expands the visual search radius as
attitude (pitch/roll) grows — a tilted camera looks further from nadir, so the
ground footprint of a frame moves more per pixel — and lets a measurement's
covariance decay (grow) with age so a stale propagation is trusted less.

Everything here is pure NumPy/math: deterministic, side-effect-free and trivial
to unit-test. No torch, no IO, no GPU.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from vns.localization.fusion.measurements import Covariance

# Starting constants — calibrate later against real flight/sim error.
DEFAULT_BASE_SEARCH_RADIUS_M = 200.0
# How much an off-nadir attitude inflates the search radius. A camera pitched
# by ``theta`` looks ~``1/cos(theta)`` further along the ground, so we scale the
# radius by that secant (clamped to keep it finite near 90 deg).
MAX_ATTITUDE_SCALE = 6.0
# Per-second multiplicative growth of variance for an aging measurement.
DEFAULT_COVARIANCE_DECAY_PER_S = 0.5
MAX_COVARIANCE_AGE_SCALE = 25.0


@dataclass(frozen=True)
class MotionDelta:
    """A constant-velocity propagation step expressed in the NED frame."""

    delta_north_m: float
    delta_east_m: float
    delta_down_m: float
    dt_s: float


def propagate_constant_velocity(
    velocity_north_ms: float,
    velocity_east_ms: float,
    dt_s: float,
    velocity_down_ms: float = 0.0,
) -> MotionDelta:
    """Constant-velocity position delta ``dpos = vel * dt`` in NED metres.

    ``vel_north=10, dt=0.1 -> delta_north=1.0``.
    """
    dt = max(0.0, float(dt_s))
    return MotionDelta(
        delta_north_m=float(velocity_north_ms) * dt,
        delta_east_m=float(velocity_east_ms) * dt,
        delta_down_m=float(velocity_down_ms) * dt,
        dt_s=dt,
    )


def attitude_search_radius_m(
    base_radius_m: float = DEFAULT_BASE_SEARCH_RADIUS_M,
    *,
    pitch_deg: float = 0.0,
    roll_deg: float = 0.0,
) -> float:
    """Warp the visual search radius by camera attitude.

    At nadir (pitch=roll=0) the radius is unchanged. As the camera tilts the
    ground footprint shifts further per frame, so the radius is scaled by the
    secant of the combined off-nadir angle, clamped to ``MAX_ATTITUDE_SCALE``.
    Strictly increases with ``|pitch|`` (and ``|roll|``).
    """
    base = max(0.0, float(base_radius_m))
    tilt_deg = math.hypot(float(pitch_deg), float(roll_deg))
    tilt_deg = min(tilt_deg, 89.0)  # keep the secant finite
    scale = 1.0 / math.cos(math.radians(tilt_deg))
    scale = min(scale, MAX_ATTITUDE_SCALE)
    return base * scale


def decay_covariance(
    covariance: Covariance,
    age_s: float,
    *,
    decay_per_s: float = DEFAULT_COVARIANCE_DECAY_PER_S,
) -> Covariance:
    """Grow a covariance with measurement age (older -> less trustworthy).

    Scales every entry by ``1 + decay_per_s * age`` (clamped), so the variance
    monotonically increases with age and at ``age=0`` the covariance is
    returned unchanged.
    """
    age = max(0.0, float(age_s))
    rate = max(0.0, float(decay_per_s))
    scale = min(1.0 + rate * age, MAX_COVARIANCE_AGE_SCALE)
    return tuple(tuple(scale * float(v) for v in row) for row in covariance)
