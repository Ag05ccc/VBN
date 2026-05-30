"""
JSBSim runner — fixed-wing UAV simulation over a waypoint route.

Uses the c172p model as a lightweight fixed-wing stand-in.
Outputs a stream of UAVState records at a configurable dt.

Autopilot
---------
- Heading hold: proportional bank-angle controller → aileron
- Altitude hold: proportional-derivative elevator controller
- Fixed throttle for cruise
- Waypoint sequencing: switches when within *waypoint_radius_m*
"""

from __future__ import annotations

import math
import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from vns.core.geo import (
    EARTH_RADIUS_M,
    bearing_deg,
    haversine_m,
    normalize_heading_error,
)
from vns.simulation.routes import (
    ROUTE_BUILDERS,
    cross_route,
    diagonal_route,
    figure8_route,
    lawnmower_route,
    rectangular_route,
)

logger = logging.getLogger(__name__)

# Conversion constants
FT_PER_M  = 3.28084
M_PER_FT  = 0.3048
MPS_PER_KT = 0.514444
FPS_PER_MPS = 3.28084

EARTH_R_M = EARTH_RADIUS_M


@dataclass
class UAVState:
    t_sec: float
    lat: float          # degrees
    lon: float          # degrees
    alt_m: float        # metres AGL
    heading_deg: float  # 0–360, true
    pitch_deg: float    # positive = nose up
    roll_deg: float     # positive = right wing down
    vel_north_ms: float # m/s northward
    vel_east_ms: float  # m/s eastward
    vel_down_ms: float  # m/s downward (positive down)


def _bearing_deg(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Initial bearing from point 1 to point 2 in degrees [0, 360)."""
    return bearing_deg(lat1, lon1, lat2, lon2)


def _norm_heading_error(error: float) -> float:
    """Normalise heading error to [-180, 180]."""
    return normalize_heading_error(error)


class JSBSimRunner:
    """
    Run a fixed-wing JSBSim simulation along a waypoint route.

    Parameters
    ----------
    aircraft        : JSBSim aircraft name (default: 'c172p')
    dt              : simulation timestep in seconds
    cruise_kts      : nominal airspeed
    alt_agl_ft      : target AGL altitude (feet)
    waypoint_radius_m : distance threshold to switch to next waypoint
    """

    def __init__(
        self,
        aircraft: str = "c172p",
        dt: float = 0.1,
        cruise_kts: float = 70.0,
        alt_agl_ft: float = 500.0,
        waypoint_radius_m: float = 80.0,
    ) -> None:
        self.aircraft         = aircraft
        self.dt               = dt
        self.cruise_kts       = cruise_kts
        self.alt_agl_ft       = alt_agl_ft
        self.waypoint_radius_m = waypoint_radius_m

        self._fdm       = None
        self._t         = 0.0
        self._alt_int   = 0.0   # altitude integral accumulator

    # ------------------------------------------------------------------
    # Initialise

    def _init_fdm(self, lat: float, lon: float, heading_deg: float) -> None:
        import jsbsim
        root = jsbsim.get_default_root_dir()
        fdm = jsbsim.FGFDMExec(root, None)
        fdm.set_debug_level(0)
        fdm.load_model(self.aircraft)

        # Initial conditions
        fdm["ic/lat-geod-deg"]  = lat
        fdm["ic/long-gc-deg"]   = lon
        fdm["ic/h-agl-ft"]      = self.alt_agl_ft
        fdm["ic/vt-kts"]        = self.cruise_kts
        fdm["ic/psi-true-deg"]  = heading_deg
        fdm["ic/gamma-deg"]     = 0.0
        fdm.run_ic()

        fdm.set_dt(self.dt)

        # Engine on
        fdm["propulsion/magnetos"]  = 3
        fdm["propulsion/starter"]   = 1
        fdm["fcs/mixture-cmd-norm"] = 0.87
        fdm["fcs/throttle-cmd-norm"] = 0.75

        # Stabilise for 5 seconds before recording
        for _ in range(int(5.0 / self.dt)):
            fdm["fcs/throttle-cmd-norm"] = 0.75
            fdm.run()

        self._fdm = fdm
        self._t = 0.0
        logger.info(
            "JSBSim initialised: aircraft=%s  alt=%.0f ft  speed=%.0f kts  heading=%.0f°",
            self.aircraft, self.alt_agl_ft, self.cruise_kts, heading_deg,
        )

    # ------------------------------------------------------------------
    # Autopilot

    def _apply_autopilot(self, target_heading_deg: float) -> None:
        fdm = self._fdm

        current_heading = math.degrees(fdm["attitude/heading-true-rad"])
        current_alt_ft  = fdm["position/h-agl-ft"]
        pitch_rad       = fdm["attitude/pitch-rad"]
        roll_rad        = fdm["attitude/roll-rad"]

        # ── Heading hold → bank → aileron
        heading_err    = _norm_heading_error(target_heading_deg - current_heading)
        bank_target    = max(-30.0, min(30.0, 2.5 * heading_err))   # desired bank
        roll_err       = bank_target - math.degrees(roll_rad)
        aileron_cmd    = max(-0.8, min(0.8, 0.04 * roll_err))

        # ── Altitude hold → elevator (PID on altitude + vertical rate)
        alt_err          = self.alt_agl_ft - current_alt_ft      # ft (+ = too low)
        vdown_fps        = self._fdm["velocities/v-down-fps"]     # + = descending
        self._alt_int    = max(-200, min(200, self._alt_int + alt_err * self.dt))
        elevator_cmd = max(-0.8, min(0.8,
            -0.030 * alt_err
            + 0.050 * vdown_fps
            - 0.008 * self._alt_int
            - 4.0   * math.degrees(pitch_rad) * 0.017))

        # Emergency pull-up: below 80% of target altitude
        if current_alt_ft < self.alt_agl_ft * 0.8:
            elevator_cmd = min(-0.6, elevator_cmd)

        # ── Rudder: coordinate the turn (simplified)
        rudder_cmd = 0.15 * aileron_cmd

        # ── Throttle: higher base + compensate for bank drag
        bank_drag_comp = max(0.0, abs(math.cos(roll_rad)) ** -1 - 1)
        throttle_cmd   = max(0.5, min(1.0, 0.82 + 0.4 * bank_drag_comp))

        fdm["fcs/aileron-cmd-norm"]  = aileron_cmd
        fdm["fcs/elevator-cmd-norm"] = elevator_cmd
        fdm["fcs/rudder-cmd-norm"]   = rudder_cmd
        fdm["fcs/throttle-cmd-norm"] = throttle_cmd

    # ------------------------------------------------------------------
    # State read-out

    def _read_state(self) -> UAVState:
        fdm = self._fdm
        return UAVState(
            t_sec       = self._t,
            lat         = fdm["position/lat-geod-deg"],
            lon         = fdm["position/long-gc-deg"],
            alt_m       = fdm["position/h-agl-ft"] * M_PER_FT,
            heading_deg = math.degrees(fdm["attitude/heading-true-rad"]) % 360,
            pitch_deg   = math.degrees(fdm["attitude/pitch-rad"]),
            roll_deg    = math.degrees(fdm["attitude/roll-rad"]),
            vel_north_ms = fdm["velocities/v-north-fps"] * M_PER_FT,
            vel_east_ms  = fdm["velocities/v-east-fps"]  * M_PER_FT,
            vel_down_ms  = fdm["velocities/v-down-fps"]  * M_PER_FT,
        )

    # ------------------------------------------------------------------
    # Main run

    def run_route(
        self,
        waypoints: list[tuple[float, float]],
        max_duration_s: float = 300.0,
        record_every_n: int = 1,
    ) -> list[UAVState]:
        """
        Fly the UAV through a list of (lat, lon) waypoints.

        Parameters
        ----------
        waypoints       : list of (lat, lon) targets
        max_duration_s  : hard stop after this many seconds
        record_every_n  : record state every N steps (1 = every step = dt Hz)

        Returns
        -------
        List of UAVState records along the trajectory.
        """
        if not waypoints:
            raise ValueError("Need at least one waypoint")

        # Init heading toward first waypoint from route start
        init_lat, init_lon = waypoints[0]
        initial_heading = (
            _bearing_deg(init_lat, init_lon, waypoints[1][0], waypoints[1][1])
            if len(waypoints) > 1 else 90.0
        )
        self._init_fdm(init_lat, init_lon, initial_heading)

        trajectory: list[UAVState] = []
        wp_idx = 1 % len(waypoints)

        max_steps = int(max_duration_s / self.dt)
        logger.info(
            "Flying route: %d waypoints, max %.0f s, dt=%.2f s",
            len(waypoints), max_duration_s, self.dt,
        )

        for i in range(max_steps):
            target_lat, target_lon = waypoints[wp_idx]
            state = self._read_state()

            # Stop if simulation diverged
            if math.isnan(state.lat) or math.isnan(state.alt_m) or state.alt_m < 10:
                logger.warning("Simulation diverged at t=%.1f s (alt=%.1f m). Stopping.",
                               self._t, state.alt_m)
                break

            # Compute bearing to current waypoint
            dist_m = haversine_m(state.lat, state.lon, target_lat, target_lon)
            if dist_m < self.waypoint_radius_m:
                logger.info("  t=%.1f  reached WP%d/%d", self._t, wp_idx, len(waypoints) - 1)
                if wp_idx >= len(waypoints) - 1:
                    logger.info("Route complete: all %d waypoints reached at t=%.1f s",
                                len(waypoints), self._t)
                    break
                wp_idx += 1
                target_lat, target_lon = waypoints[wp_idx]

            target_hdg = _bearing_deg(state.lat, state.lon, target_lat, target_lon)
            self._apply_autopilot(target_hdg)
            self._fdm.run()
            self._t += self.dt

            if i % record_every_n == 0:
                trajectory.append(self._read_state())

        logger.info(
            "Simulation complete: %d states recorded, %.1f s simulated",
            len(trajectory), self._t,
        )
        return trajectory


# ------------------------------------------------------------------
# Kinematic fixed-wing model (reliable altitude, same interface as JSBSimRunner)
# ------------------------------------------------------------------

class KinematicRunner:
    """
    Lightweight kinematic fixed-wing model.

    Produces realistic lat/lon/heading/attitude trajectories without
    JSBSim's full aerodynamics.  Altitude is held at target + small noise.
    Heading follows a bank-to-turn controller with realistic turn rates.

    Used when JSBSim trim is unavailable or the focus is on the vision
    pipeline rather than aerodynamic fidelity.
    """

    def __init__(
        self,
        dt: float = 0.1,
        cruise_ms: float = 36.0,       # ~70 kts
        alt_agl_m: float = 152.0,      # ~500 ft
        max_turn_rate_dps: float = 5.0, # deg/s (standard-rate-ish)
        waypoint_radius_m: float = 80.0,
        alt_noise_std_m: float = 3.0,
        rng_seed: int = 42,
    ) -> None:
        self.dt                = dt
        self.cruise_ms         = cruise_ms
        self.alt_agl_m         = alt_agl_m
        self.max_turn_rate_dps = max_turn_rate_dps
        self.waypoint_radius_m = waypoint_radius_m
        self.alt_noise_std_m   = alt_noise_std_m
        self._rng              = np.random.default_rng(rng_seed)

    def run_route(
        self,
        waypoints: list[tuple[float, float]],
        max_duration_s: float = 300.0,
        record_every_n: int = 1,
    ) -> list[UAVState]:
        import numpy as np

        lat, lon       = waypoints[0]
        heading        = _bearing_deg(lat, lon, waypoints[1][0], waypoints[1][1]) if len(waypoints) > 1 else 90.0
        t              = 0.0
        wp_idx         = 1 % len(waypoints)
        trajectory: list[UAVState] = []
        max_steps      = int(max_duration_s / self.dt)

        logger.info(
            "KinematicRunner: route=%d wps, dt=%.2fs, cruise=%.1fm/s, alt=%.0fm",
            len(waypoints), self.dt, self.cruise_ms, self.alt_agl_m,
        )

        for step in range(max_steps):
            tgt_lat, tgt_lon = waypoints[wp_idx]
            dist_m = haversine_m(lat, lon, tgt_lat, tgt_lon)
            if dist_m < self.waypoint_radius_m:
                logger.info("  t=%.1f  reached WP%d/%d", t, wp_idx, len(waypoints) - 1)
                if wp_idx >= len(waypoints) - 1:
                    logger.info("Route complete: all %d waypoints reached at t=%.1f s",
                                len(waypoints), t)
                    break
                wp_idx += 1
                tgt_lat, tgt_lon = waypoints[wp_idx]

            # Heading controller
            target_hdg   = _bearing_deg(lat, lon, tgt_lat, tgt_lon)
            hdg_err       = _norm_heading_error(target_hdg - heading)
            turn_rate     = max(-self.max_turn_rate_dps,
                                min(self.max_turn_rate_dps, 1.5 * hdg_err))
            heading       = (heading + turn_rate * self.dt) % 360

            # Bank angle from turn rate (coordinated turn)
            bank_rad = math.atan2(
                self.cruise_ms * math.radians(turn_rate), 9.81
            )
            pitch_deg  = float(self._rng.normal(0.5, 0.3))   # slight nose-up at cruise
            roll_deg   = math.degrees(bank_rad)

            # Position update (flat-earth approx, fine for ~2km AOI)
            heading_rad   = math.radians(heading)
            vel_n         = self.cruise_ms * math.cos(heading_rad)
            vel_e         = self.cruise_ms * math.sin(heading_rad)
            lat += math.degrees(vel_n * self.dt / EARTH_R_M)
            lon += math.degrees(vel_e * self.dt / (EARTH_R_M * math.cos(math.radians(lat))))

            # Altitude: hold target + Gaussian noise
            alt_m = self.alt_agl_m + float(self._rng.normal(0, self.alt_noise_std_m))

            if step % record_every_n == 0:
                trajectory.append(UAVState(
                    t_sec=t, lat=lat, lon=lon, alt_m=alt_m,
                    heading_deg=heading, pitch_deg=pitch_deg, roll_deg=roll_deg,
                    vel_north_ms=vel_n, vel_east_ms=vel_e, vel_down_ms=0.0,
                ))
            t += self.dt

        logger.info("Kinematic simulation complete: %d states, %.0f s", len(trajectory), t)
        return trajectory

