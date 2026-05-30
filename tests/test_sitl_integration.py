"""LIVE SITL integration test for the M4 MAVLink stack.

This is the real-wire counterpart to the mocked M4 unit tests
(``test_mavlink_*.py`` / ``test_telemetry_*.py``). It exercises the M4 RECEIVE
(``MAVLinkTelemetryReceiver`` + ``TelemetryRouter``) and SEND
(``AutopilotAdapter`` -> real ``GPS_INPUT`` wire packet) layers against a *live*
ArduPilot ArduPlane SITL instance over localhost TCP, using the REAL pymavlink
install in the project venv.

Lifecycle / robustness
----------------------
* A single session-scoped fixture (:func:`sitl`) spawns the SITL binary in the
  background, waits for a MAVLink heartbeat, and tears it down at the end of the
  session (terminate -> wait -> kill), leaving no orphan ``arduplane`` process.
* The whole module is *skippable*: if the SITL binary is missing, pymavlink is
  absent, or no heartbeat arrives within the timeout, every test is skipped with
  a clear reason. It therefore never FAILS in a no-SITL environment.

The autopilot's EKF needs several seconds after a cold start to fuse the sim GPS
and report a plausible global position, so the RECEIVE test polls for up to
~90 s for a fix near the configured ``--home`` point.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import signal
import socket
import subprocess
import time

import pytest

from vns.communication.autopilot_adapter import AutopilotAdapter, ConnectionConfig
from vns.communication.messages import (
    AutopilotCommand,
    ImuSample,
    LocalizerEstimate,
    NavigationState,
)
from vns.communication.telemetry_receiver import MAVLinkTelemetryReceiver
from vns.communication.telemetry_router import TelemetryRouter

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #

SITL_BINARY = "/home/gz/ardupilot/build/sitl/bin/arduplane"
SITL_DEFAULTS = "/home/gz/ardupilot/Tools/autotest/models/plane.parm"

# ArduPlane SITL serves MAVLink as a TCP SERVER here; M4/pymavlink connects as
# a CLIENT (tcp:..., NOT tcpin).
SITL_TCP_HOST = "127.0.0.1"
SITL_TCP_PORT = 5760
DEVICE = f"tcp:{SITL_TCP_HOST}:{SITL_TCP_PORT}"

# --home  lat,lon,alt(m),heading(deg)
HOME_LAT = -35.363261
HOME_LON = 149.165230
HOME_ALT_M = 584.0
HOME_HEADING_DEG = 353.0

# How long to wait for SITL to come up + emit a heartbeat before skipping.
HEARTBEAT_TIMEOUT_S = 30.0
# How long to wait for the EKF to converge to a plausible near-home fix.
POSITION_CONVERGE_TIMEOUT_S = 90.0

# Position tolerance (deg) for "near home" assertions during the receive test.
NEAR_HOME_TOL_DEG = 0.02  # ~2 km; generous so the test is not flaky on the EKF.


def _binary_available() -> bool:
    return os.path.isfile(SITL_BINARY) and os.access(SITL_BINARY, os.X_OK)


def _wait_port_open(host: str, port: int, timeout: float) -> bool:
    """Poll until a TCP connect to ``host:port`` succeeds, or timeout."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with socket.create_connection((host, port), timeout=1.0):
                return True
        except OSError:
            time.sleep(0.25)
    return False


def _request_data_streams(conn) -> None:
    """Ask the autopilot to stream all telemetry at a usable rate.

    SITL does not stream position/attitude/IMU on a fresh TCP client by default;
    we explicitly request MAV_DATA_STREAM_ALL.
    """
    from pymavlink import mavutil

    conn.mav.request_data_stream_send(
        conn.target_system,
        conn.target_component,
        mavutil.mavlink.MAV_DATA_STREAM_ALL,
        10,  # Hz
        1,  # start
    )


# --------------------------------------------------------------------------- #
# Session fixture: spawn + tear down SITL
# --------------------------------------------------------------------------- #


@pytest.fixture(scope="session")
def sitl():
    """Spawn ArduPlane SITL, yield the device string, terminate cleanly.

    Skips the whole test if pymavlink or the SITL binary is unavailable, or if
    no heartbeat arrives within :data:`HEARTBEAT_TIMEOUT_S`.
    """
    pytest.importorskip("pymavlink", reason="pymavlink not installed")
    from pymavlink import mavutil

    if not _binary_available():
        pytest.skip(f"ArduPlane SITL binary not found/executable at {SITL_BINARY}")

    log = open("/tmp/sitl_m4_test.log", "wb")
    cmd = [
        SITL_BINARY,
        "--model", "plane",
        "--home", f"{HOME_LAT},{HOME_LON},{HOME_ALT_M},{HOME_HEADING_DEG}",
        "--defaults", SITL_DEFAULTS,
    ]
    # Run from a scratch dir; SITL drops eeprom.bin / logs in cwd.
    workdir = "/tmp/sitl_m4_run"
    os.makedirs(workdir, exist_ok=True)
    # Fresh EEPROM each session keeps the run deterministic.
    cmd.append("--wipe")

    proc = subprocess.Popen(
        cmd,
        cwd=workdir,
        stdout=log,
        stderr=subprocess.STDOUT,
        # New process group so we can signal the whole tree on teardown.
        start_new_session=True,
    )

    try:
        if not _wait_port_open(SITL_TCP_HOST, SITL_TCP_PORT, HEARTBEAT_TIMEOUT_S):
            pytest.skip(
                f"SITL did not open {DEVICE} within {HEARTBEAT_TIMEOUT_S}s "
                f"(see /tmp/sitl_m4_test.log)"
            )

        # Confirm a real MAVLink heartbeat before handing the link to the tests.
        probe = mavutil.mavlink_connection(DEVICE)
        try:
            hb = probe.wait_heartbeat(timeout=HEARTBEAT_TIMEOUT_S)
        finally:
            probe.close()
        if hb is None:
            pytest.skip(
                f"No MAVLink heartbeat from SITL on {DEVICE} within "
                f"{HEARTBEAT_TIMEOUT_S}s"
            )

        yield DEVICE
    finally:
        _terminate(proc)
        log.close()


def _terminate(proc: subprocess.Popen) -> None:
    """Terminate the SITL process group cleanly: SIGTERM -> wait -> SIGKILL."""
    if proc.poll() is not None:
        return
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except (ProcessLookupError, PermissionError):
        proc.terminate()
    try:
        proc.wait(timeout=10)
        return
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        proc.kill()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        pass


# --------------------------------------------------------------------------- #
# Test 1: RECEIVE (core)
# --------------------------------------------------------------------------- #


def test_receive_decodes_navstate_and_imu_through_router(sitl):
    """RECEIVE path: live SITL -> receiver -> router -> recorder callbacks.

    Asserts at least one NavigationState near home (with finite attitude) and at
    least one ImuSample (with finite accel/gyro) are decoded from real telemetry
    and delivered through the router.
    """
    device = sitl
    cfg = ConnectionConfig(device=device)

    router = TelemetryRouter()
    nav_states: list[NavigationState] = []
    imu_samples: list[ImuSample] = []
    router.subscribe(nav_states.append, NavigationState)
    router.subscribe(imu_samples.append, ImuSample)

    rx = MAVLinkTelemetryReceiver(config=cfg, source="sitl").connect()
    try:
        # Kick the autopilot into streaming everything.
        _request_data_streams(rx._conn)  # noqa: SLF001 - integration-level access

        near_home_nav: NavigationState | None = None
        deadline = time.time() + POSITION_CONVERGE_TIMEOUT_S
        while time.time() < deadline:
            decoded = rx.poll(limit=200, blocking=True, timeout=2.0)
            router.publish_all(decoded)

            # Look for a NavigationState whose lat/lon are a plausible near-home
            # fix (the EKF reports lat/lon ~0 until it converges on the sim GPS).
            for ns in nav_states:
                if (
                    abs(ns.lat - HOME_LAT) < NEAR_HOME_TOL_DEG
                    and abs(ns.lon - HOME_LON) < NEAR_HOME_TOL_DEG
                ):
                    near_home_nav = ns
                    break
            if near_home_nav is not None and imu_samples:
                break

        assert nav_states, "no NavigationState decoded from live SITL telemetry"
        assert imu_samples, "no ImuSample decoded from live SITL telemetry"
        assert near_home_nav is not None, (
            "no NavigationState converged near home "
            f"({HOME_LAT}, {HOME_LON}); last seen "
            f"({nav_states[-1].lat:.5f}, {nav_states[-1].lon:.5f})"
        )

        # Attitude must be finite (radians decoded -> degrees in the receiver).
        assert math.isfinite(near_home_nav.roll_deg)
        assert math.isfinite(near_home_nav.pitch_deg)
        assert math.isfinite(near_home_nav.heading_deg)
        assert 0.0 <= near_home_nav.heading_deg < 360.0
        assert near_home_nav.source == "sitl"

        # Every decoded IMU sample must carry finite specific force / angular
        # rate (the decoder applies SI scaling to whatever the link sends).
        for s in imu_samples:
            for v in (
                s.accel_x, s.accel_y, s.accel_z,
                s.gyro_x, s.gyro_y, s.gyro_z,
            ):
                assert math.isfinite(v)

        # At least one IMU instance must sense ~1 g of specific force when
        # ~level. Note: SITL streams multiple IMU instances (RAW_IMU,
        # SCALED_IMU2, SCALED_IMU3) and the extra SCALED_IMU3 instance reports
        # all-zeros in this airframe config -- so we require *some* sample with
        # a plausible accel magnitude rather than every one.
        def _mag(s: ImuSample) -> float:
            return math.sqrt(s.accel_x**2 + s.accel_y**2 + s.accel_z**2)

        imu = max(imu_samples, key=_mag)
        accel_mag = _mag(imu)
        assert 5.0 < accel_mag < 15.0, (
            f"no IMU sample with plausible (~1g) accel magnitude; "
            f"best={accel_mag}"
        )

        print(
            "\n[SITL RECEIVE] NavigationState: "
            f"lat={near_home_nav.lat:.6f} lon={near_home_nav.lon:.6f} "
            f"alt={near_home_nav.alt_m:.1f}m roll={near_home_nav.roll_deg:.2f} "
            f"pitch={near_home_nav.pitch_deg:.2f} heading={near_home_nav.heading_deg:.2f} "
            f"v_n={near_home_nav.vel_north_ms:.2f} v_e={near_home_nav.vel_east_ms:.2f}"
        )
        print(
            "[SITL RECEIVE] ImuSample: "
            f"accel=({imu.accel_x:.3f},{imu.accel_y:.3f},{imu.accel_z:.3f}) m/s^2 "
            f"|a|={accel_mag:.3f} "
            f"gyro=({imu.gyro_x:.4f},{imu.gyro_y:.4f},{imu.gyro_z:.4f}) rad/s"
        )
        print(
            f"[SITL RECEIVE] router delivered: nav={len(nav_states)} imu={len(imu_samples)} "
            f"receiver decoded_count={rx.received_count}"
        )
        # Machine-readable marker for the Atlas Test Dashboard value extractor.
        print("VNS_RESULT " + json.dumps({
            "sitl_receive": True,
            "nav_states": len(nav_states),
            "imu_samples": len(imu_samples),
            "decoded_count": int(rx.received_count),
            "accel_mag": round(float(accel_mag), 3),
        }))
    finally:
        rx.close()


# --------------------------------------------------------------------------- #
# Test 2: SEND (core)
# --------------------------------------------------------------------------- #


def test_send_gps_input_on_the_wire(sitl):
    """SEND path: AutopilotAdapter emits a real GPS_INPUT packet, no exception."""
    device = sitl
    cfg = ConnectionConfig(device=device, raise_if_disconnected=True)

    adapter = AutopilotAdapter(config=cfg).connect()
    try:
        assert adapter.is_connected
        estimate = LocalizerEstimate(
            t_sec=time.time(),
            lat=HOME_LAT,
            lon=HOME_LON,
            error_m=8.0,
            confidence=0.9,
            status="accepted",
        )
        command = AutopilotCommand.gps_injection(estimate)

        packet = adapter.send(command)

        assert packet is not None, "send() returned None while connected"
        assert adapter.sent_count == 1
        # The marshalled packet carries the injected position on the wire.
        assert packet["lat"] == round(HOME_LAT * 1e7)
        assert packet["lon"] == round(HOME_LON * 1e7)
        assert packet["fix_type"] == 3  # 'accepted' -> 3D fix

        # A few more frames to prove it is safe/cheap to send repeatedly.
        for _ in range(4):
            adapter.send(command)
        assert adapter.sent_count == 5

        print(
            f"\n[SITL SEND] GPS_INPUT emitted on wire: lat_e7={packet['lat']} "
            f"lon_e7={packet['lon']} fix_type={packet['fix_type']} "
            f"sent_count={adapter.sent_count}"
        )
        # Machine-readable marker for the Atlas Test Dashboard value extractor.
        print("VNS_RESULT " + json.dumps({
            "sitl_send": True,
            "lat_e7": int(packet["lat"]),
            "lon_e7": int(packet["lon"]),
            "fix_type": int(packet["fix_type"]),
            "sent_count": int(adapter.sent_count),
        }))
    finally:
        adapter.disconnect()


# --------------------------------------------------------------------------- #
# Test 3: EKF consumes the injection (stretch)
# --------------------------------------------------------------------------- #


@pytest.mark.xfail(
    reason=(
        "Stretch: making ArduPlane consume MAV GPS_INPUT requires a GPS_TYPE=MAV "
        "reboot + EK3 source reconfiguration and is timing/param sensitive in a "
        "short test. Best-effort; xfail rather than block the core round-trip."
    ),
    strict=False,
)
def test_ekf_consumes_injected_gps(sitl):
    """STRETCH: switch GPS to MAV, inject an offset fix, watch position move.

    This reconfigures the autopilot to use the MAVLink-injected GPS_INPUT as its
    GPS source, then streams a position offset ~from home and checks the reported
    GLOBAL_POSITION_INT drifts toward the injected point. Lenient and best-effort
    (xfail) because EK3 source switching + reboot + convergence is heavy for a
    short integration test.
    """
    from pymavlink import mavutil

    device = sitl

    # --- baseline position before injection -------------------------------- #
    conn = mavutil.mavlink_connection(device)
    try:
        conn.wait_heartbeat(timeout=HEARTBEAT_TIMEOUT_S)
        _request_data_streams(conn)

        def _wait_pos(timeout: float):
            end = time.time() + timeout
            while time.time() < end:
                m = conn.recv_match(
                    type="GLOBAL_POSITION_INT", blocking=True, timeout=2
                )
                if m is not None and m.lat != 0:
                    return m.lat / 1e7, m.lon / 1e7
            return None

        baseline = _wait_pos(POSITION_CONVERGE_TIMEOUT_S)
        assert baseline is not None, "no baseline position from SITL"

        # --- reconfigure to consume MAV GPS ------------------------------- #
        def _set_param(name: str, value: float, ptype: int) -> None:
            conn.mav.param_set_send(
                conn.target_system, conn.target_component,
                name.encode("ascii"), float(value), ptype,
            )
            time.sleep(0.2)

        # GPS_TYPE=14 (MAV) on first GPS; EK3 source = GPS for horizontal pos.
        _set_param("GPS1_TYPE", 14, mavutil.mavlink.MAV_PARAM_TYPE_INT8)
        _set_param("GPS_TYPE", 14, mavutil.mavlink.MAV_PARAM_TYPE_INT8)
        _set_param("EK3_SRC1_POSXY", 3, mavutil.mavlink.MAV_PARAM_TYPE_INT8)
        _set_param("EK3_SRC1_VELXY", 3, mavutil.mavlink.MAV_PARAM_TYPE_INT8)
        _set_param("EK3_SRC1_POSZ", 3, mavutil.mavlink.MAV_PARAM_TYPE_INT8)

        # Reboot the autopilot so the GPS backend switch takes effect.
        conn.reboot_autopilot()
        conn.close()
        # Allow the binary to restart its MAVLink server.
        if not _wait_port_open(SITL_TCP_HOST, SITL_TCP_PORT, HEARTBEAT_TIMEOUT_S):
            pytest.skip("SITL did not come back after reboot for GPS reconfigure")
        conn = mavutil.mavlink_connection(device)
        conn.wait_heartbeat(timeout=HEARTBEAT_TIMEOUT_S)
        _request_data_streams(conn)

        # --- inject an offset fix and watch position track it -------------- #
        target_lat = HOME_LAT + 0.010  # ~1.1 km north
        target_lon = HOME_LON + 0.010
        adapter = AutopilotAdapter(
            config=ConnectionConfig(device=device)
        ).connect()
        try:
            from vns.localization.fusion.measurements import FusedNavigationState

            fused = FusedNavigationState(
                timestamp_s=0.0,
                lat=target_lat,
                lon=target_lon,
                alt_m=HOME_ALT_M,
                velocity_north_ms=0.0,
                velocity_east_ms=0.0,
                velocity_down_ms=0.0,
                heading_deg=HOME_HEADING_DEG,
                uncertainty_m=5.0,
                covariance=None,
                status="accepted",
            )

            best_d0 = best_d1 = None
            deadline = time.time() + POSITION_CONVERGE_TIMEOUT_S
            while time.time() < deadline:
                est = LocalizerEstimate(
                    t_sec=time.time(), lat=target_lat, lon=target_lon,
                    error_m=5.0, confidence=0.9, status="accepted",
                )
                adapter.send(AutopilotCommand.gps_injection(est), fused)
                m = conn.recv_match(
                    type="GLOBAL_POSITION_INT", blocking=True, timeout=1
                )
                if m is None or m.lat == 0:
                    continue
                lat = m.lat / 1e7
                lon = m.lon / 1e7
                d_target = math.hypot(lat - target_lat, lon - target_lon)
                d_home = math.hypot(lat - HOME_LAT, lon - HOME_LON)
                best_d1 = d_target
                if best_d0 is None:
                    best_d0 = math.hypot(
                        baseline[0] - target_lat, baseline[1] - target_lon
                    )
                # Converged "toward" target if closer to it than to home.
                if d_target < d_home:
                    print(
                        f"\n[SITL EKF] position moved toward injection: "
                        f"now=({lat:.6f},{lon:.6f}) target=({target_lat:.6f},"
                        f"{target_lon:.6f})"
                    )
                    break
            else:
                pytest.fail(
                    f"position did not track injection: d_target {best_d0}->{best_d1}"
                )

            assert d_target < d_home
        finally:
            adapter.disconnect()
    finally:
        conn.close()
