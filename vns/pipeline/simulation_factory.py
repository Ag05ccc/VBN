"""Factory for mission routes and simulation runners."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

from vns.core.geo import route_length_m
from vns.simulation.jsbsim_runner import JSBSimRunner, KinematicRunner
from vns.simulation.routes import ROUTE_BUILDERS

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RouteOptions:
    route: str = "rectangle"
    legs: int = 5
    margin: float = 0.15
    prepend_aoi_center: bool = True


@dataclass(frozen=True)
class SimulationOptions:
    use_jsbsim: bool = False
    dt: float = 0.1
    record_hz: float = 2.0
    duration_s: float = 600.0
    alt_ft: float = 500.0
    cruise_ms: float = 36.0
    cruise_kts: float = 70.0
    waypoint_radius_m: float = 80.0
    default_duration_s: float = 600.0
    duration_margin: float = 1.3


@dataclass
class SimulationBundle:
    waypoints: list[tuple[float, float]]
    runner: Any
    record_every_n: int
    duration_s: float
    route_length_m: float


def build_simulation_bundle(
    aoi: dict[str, Any],
    route_options: RouteOptions,
    sim_options: SimulationOptions,
) -> SimulationBundle:
    """Build the route, runner, recording cadence, and simulation duration."""
    waypoints = build_waypoints(aoi, route_options)
    runner = build_runner(sim_options)
    record_every_n = max(1, int(1.0 / (sim_options.dt * sim_options.record_hz)))
    length_m = route_length_m(waypoints)
    duration_s = resolve_duration_s(length_m, sim_options)

    return SimulationBundle(
        waypoints=waypoints,
        runner=runner,
        record_every_n=record_every_n,
        duration_s=duration_s,
        route_length_m=length_m,
    )


def build_waypoints(
    aoi: dict[str, Any],
    options: RouteOptions,
) -> list[tuple[float, float]]:
    """Build a waypoint list from an AOI and route profile."""
    route_builder = ROUTE_BUILDERS[options.route]
    lat_min = float(aoi["lat_min"])
    lat_max = float(aoi["lat_max"])
    lon_min = float(aoi["lon_min"])
    lon_max = float(aoi["lon_max"])

    if options.route == "lawnmower":
        waypoints = route_builder(
            lat_min,
            lat_max,
            lon_min,
            lon_max,
            margin=options.margin,
            n_legs=options.legs,
        )
    else:
        waypoints = route_builder(
            lat_min,
            lat_max,
            lon_min,
            lon_max,
            margin=options.margin,
        )

    if options.prepend_aoi_center:
        center_lat = (lat_min + lat_max) / 2.0
        center_lon = (lon_min + lon_max) / 2.0
        waypoints = [(center_lat, center_lon)] + waypoints

    logger.info("Route: %d waypoints", len(waypoints))
    for i, (wlat, wlon) in enumerate(waypoints):
        logger.info("  WP%d: (%.5f, %.5f)", i, wlat, wlon)
    return waypoints


def build_runner(options: SimulationOptions) -> Any:
    """Create the selected UAV simulator runner."""
    if options.use_jsbsim:
        runner = JSBSimRunner(
            aircraft="c172p",
            dt=options.dt,
            cruise_kts=options.cruise_kts,
            alt_agl_ft=options.alt_ft,
            waypoint_radius_m=options.waypoint_radius_m,
        )
        logger.info("Using JSBSim full-physics runner (c172p)")
        return runner

    runner = KinematicRunner(
        dt=options.dt,
        cruise_ms=options.cruise_ms,
        alt_agl_m=options.alt_ft * 0.3048,
        waypoint_radius_m=options.waypoint_radius_m,
    )
    logger.info("Using KinematicRunner (stable altitude, realistic heading/attitude)")
    return runner


def resolve_duration_s(route_len_m: float, options: SimulationOptions) -> float:
    """Apply the current auto-duration rule for route simulations."""
    route_time_s = route_len_m / options.cruise_ms * options.duration_margin
    if options.duration_s == options.default_duration_s:
        duration_s = max(options.default_duration_s, route_time_s)
        logger.info(
            "Auto duration: %.0f s (route=%.0f km, est=%.0f s)",
            duration_s,
            route_len_m / 1000.0,
            route_time_s,
        )
        return duration_s
    return options.duration_s
