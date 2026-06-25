#!/usr/bin/env python3
"""
Interactive tile viewer — serves downloaded tiles on a Leaflet map.
Includes draw-to-download: select a region on the map and download tiles.

Usage:
    python scripts/tile_viewer.py
    python scripts/tile_viewer.py --port 8080
"""

import argparse
import http.server
import json
import logging
import math
import os
import platform
import sqlite3
import sys
import threading
import time
import webbrowser
from collections import deque
from pathlib import Path
from typing import Any
from urllib.parse import urlparse, parse_qs, quote

ATLAS_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ATLAS_ROOT.parent
SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ATLAS_ROOT))
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(SCRIPTS_DIR))

from test_runner_session import TestRunnerSession
from atlas.tiles.downloader import download_tiles
from atlas.tiles.database import TileDatabase
from atlas.tiles.utils import tile_count_for_bbox, meters_per_pixel
from vns.evaluation.metrics import summarize_errors
from vns.runtime.test_flight import TestFlightOptions, TestFlightRunner
from vns.core.config import list_config_profiles, load_config, resolve_config_path
from vns.core.geo import haversine_m

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)


class RecentLogHandler(logging.Handler):
    """Small in-memory log buffer for the Atlas backend page."""

    def __init__(self, capacity: int = 300) -> None:
        super().__init__()
        self.records = deque(maxlen=capacity)
        self.records_lock = threading.Lock()

    def emit(self, record: logging.LogRecord) -> None:
        try:
            item = {
                "time": time.strftime("%H:%M:%S", time.localtime(record.created)),
                "level": record.levelname,
                "logger": record.name,
                "thread": record.threadName,
                "message": record.getMessage(),
            }
        except Exception:
            return
        with self.records_lock:
            self.records.append(item)

    def recent(self, limit: int = 120) -> list[dict]:
        with self.records_lock:
            return list(self.records)[-limit:]


recent_log_handler = RecentLogHandler()
logging.getLogger().addHandler(recent_log_handler)

PROJECT_ROOT = Path(__file__).parent.parent
OUTPUT_DIR = PROJECT_ROOT / "data" / "tiles"
DB_PATH = PROJECT_ROOT / "data" / "tile_db.sqlite"
ROUTES_PATH = PROJECT_ROOT / "data" / "routes.json"
# Flight recordings (gitignored). One JSONL of event dicts + a manifest.json per
# run, replayed READ-ONLY by the /replay page (no matcher, no sim).
RECORDINGS_DIR = PROJECT_ROOT / "recordings"
# Frozen synthetic benchmark routes (sweep-1..N, sivri1, ...) shipped under
# data/benchmarks/. Surfaced read-only in the Test Flight route selector so the
# default "sweep-1" route is selectable without hand-drawing it.
BENCH_ROUTES_DIR = REPO_ROOT / "data" / "benchmarks" / "faiss_verify" / "routes"

# Track the current tile download for live progress reporting.
download_lock = threading.Lock()
download_state = {
    "active": False,
    "done": 0,
    "total": 0,
    "downloaded": 0,
    "total_in_db": 0,
    "elapsed": 0.0,
    "zoom": None,
    "finished": False,
    "error": None,
}


def _run_download(lat_min, lat_max, lon_min, lon_max, zoom):
    """Worker thread: download a bbox of tiles, updating download_state live."""
    import time
    t0 = time.time()

    def _on_progress(done, total):
        with download_lock:
            download_state["done"] = done
            download_state["total"] = total

    try:
        results = download_tiles(
            lat_min=lat_min, lat_max=lat_max,
            lon_min=lon_min, lon_max=lon_max,
            zoom=zoom,
            output_dir=OUTPUT_DIR,
            source="esri",
            image_format="png",
            delay=0.05,
            overwrite=False,
            progress_callback=_on_progress,
        )
        total_in_db = 0
        if results:
            db = TileDatabase(str(DB_PATH))
            db.insert_tiles(results)
            total_in_db = db.count()
        elapsed = time.time() - t0
        with download_lock:
            download_state["downloaded"] = len(results)
            download_state["total_in_db"] = total_in_db
            download_state["elapsed"] = elapsed
            download_state["finished"] = True
            download_state["active"] = False
        logger.info("API download done: %d tiles in %.1fs, DB total: %d",
                    len(results), elapsed, total_in_db)
    except Exception as exc:  # noqa: BLE001
        logger.exception("API download failed")
        with download_lock:
            download_state["error"] = str(exc)
            download_state["finished"] = True
            download_state["active"] = False


class AtlasTestFlightSession:
    """Small realtime bridge: Atlas commands a VBN runner and stores live events."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.status = "idle"
        self.events: list[dict] = []
        self.latest_event: dict | None = None
        self.error: str | None = None
        self.config: dict = {}
        self.thread: threading.Thread | None = None
        self.stop_requested = False
        self.started_at: float | None = None
        self.finished_at: float | None = None
        self.modules: dict[str, dict] = {}
        # Set = running, cleared = paused. The worker blocks on this between frames.
        self.resume_event = threading.Event()
        self.resume_event.set()
        # Recording: when on, each event dict is appended to a JSONL under
        # RECORDINGS_DIR and a manifest.json summarizes config + metrics.
        self.record = True
        self.record_dir: Path | None = None
        self.record_files: list[dict] = []  # per-route {route, jsonl, frames}
        # "Record all routes" queue: extra routes to run sequentially with the
        # same panel config after the current one finishes. Each entry is a
        # list[(lat, lon)]. Looped at the Atlas layer (the runner is single-route).
        self.route_queue: list[tuple[str, list[tuple[float, float]]]] = []
        self.current_route_name: str = "route"

    def start(self, payload: dict) -> tuple[dict, int]:
        selected_config = str(payload.get("config", "atlas_local"))
        record_all = bool(payload.get("record_all_routes", False))

        # "Record all routes": loop the saved routes sequentially with the
        # current panel config. The first route runs now; the rest are queued
        # and dispatched by the worker thread as each finishes.
        route_queue: list[tuple[str, list[tuple[float, float]]]] = []
        if record_all:
            saved = [
                r for r in routes_response()["routes"]
                if _parse_route_payload(r.get("points")) and len(_parse_route_payload(r.get("points"))) >= 2
            ]
            if not saved:
                return {"error": "No saved routes to record."}, 400
            for entry in saved:
                pts = _parse_route_payload(entry.get("points"))
                err = _route_config_aoi_error(selected_config, pts)
                if err is not None:
                    return {"error": f"Route '{entry['name']}': {err}"}, 400
                route_queue.append((str(entry["name"]), pts))
            route_name, route = route_queue.pop(0)
        else:
            route = _parse_route_payload(payload.get("route"))
            if len(route) < 2:
                return {"error": "Route must contain at least two waypoints."}, 400
            route_error = _route_config_aoi_error(selected_config, route)
            if route_error is not None:
                return {"error": route_error}, 400
            route_name = str(payload.get("route_name") or "route")

        tile_zoom = _parse_optional_int(payload.get("tile_zoom"))
        if tile_zoom is not None:
            available_zooms = _available_tile_zooms()
            if available_zooms and tile_zoom not in available_zooms:
                return {
                    "error": (
                        f"Tile zoom z{tile_zoom} is not available in the Atlas DB. "
                        f"Available: {', '.join('z' + str(z) for z in available_zooms)}"
                    )
                }, 400

        with self.lock:
            if self.status in {"starting", "running"}:
                return {"error": "A test flight is already running."}, 409

            self.status = "starting"
            self.events = []
            self.latest_event = None
            self.error = None
            self.stop_requested = False
            self.resume_event.set()
            self.started_at = time.time()
            self.finished_at = None
            self.record = bool(payload.get("record", True))
            self.record_files = []
            self.route_queue = route_queue
            self.current_route_name = route_name
            # One recording directory per Start; "record all routes" writes one
            # JSONL per route under it and lists them all in one manifest.
            if self.record:
                stamp = time.strftime("%Y%m%d_%H%M%S")
                slug = _slugify(selected_config)
                self.record_dir = RECORDINGS_DIR / f"{stamp}_{slug}"
            else:
                self.record_dir = None
            self.config = {
                "config": selected_config,
                "tile_zoom": tile_zoom,
                "matcher": str(payload.get("matcher", "template")),
                "duration_s": float(payload.get("duration_s", payload.get("duration", 45.0))),
                "dt": float(payload.get("dt", 0.1)),
                "record_hz": float(payload.get("record_hz", 1.0)),
                "alt_ft": float(payload.get("alt_ft", 500.0)),
                "fov_deg": float(payload.get("fov_deg", payload.get("fov", 60.0))),
                "search_radius_m": float(payload.get("search_radius_m", 800.0)),
                "max_search_radius_m": float(payload.get(
                    "max_search_radius_m",
                    payload.get("max_search_radius", payload.get("search_radius_m", 800.0)),
                )),
                "min_score": float(payload.get("min_score", 0.3)),
                "top_k": max(1, int(payload.get("top_k", 0) or 0)) if payload.get("top_k") else None,
                "speed": max(0.0, float(payload.get("speed", 1.0))),
                "include_frames": bool(payload.get("include_frames", True)),
                "include_match_debug": bool(payload.get("include_match_debug", False)),
                "lightglue_verify": bool(payload.get("lightglue_verify", False)),
                "show_lightglue_window": bool(payload.get("show_lightglue_window", False)),
                "lightglue_window_every_n": max(1, int(payload.get("lightglue_window_every_n", 1))),
                "lightglue_window_wait_ms": max(1, int(payload.get("lightglue_window_wait_ms", 50))),
                "route_until_complete": bool(payload.get("route_until_complete", False)),
                # Wired low-rate scheduler + fusion (consumed by iter_events).
                "use_fusion": bool(payload.get("use_fusion", False)),
                "low_rate_every_n": max(1, int(payload.get("low_rate_every_n", 1) or 1)),
                "fusion_gate_k": float(payload.get("fusion_gate_k", 3.0)),
                "low_rate_uncertainty_m": _parse_optional_float(payload.get("low_rate_uncertainty_m")),
                "low_rate_run_on_loss": bool(payload.get("low_rate_run_on_loss", True)),
                # Track-A runtime flags (all default OFF -> default run unchanged).
                # high_rate: drive fusion.predict() on coast frames from the visual
                # frame-to-frame tracker (needs use_fusion + low_rate_every_n>1).
                "high_rate": bool(payload.get("high_rate", False)),
                "high_rate_gsd_m": _parse_optional_float(payload.get("high_rate_gsd_m")),
                # high_rate backend: "patch" (DINOv3 grid) | "lightglue" (SuperPoint+
                # LightGlue keypoints). match_interval = frames between lightglue matches.
                "high_rate_backend": str(payload.get("high_rate_backend", "patch")),
                "high_rate_match_interval": int(payload.get("high_rate_match_interval", 5) or 5),
                # camera_realism: add sensor noise + motion blur to rendered frames.
                "camera_realism": bool(payload.get("camera_realism", False)),
                "route_points": len(route),
                # Recording bookkeeping (route-independent; reused for queued routes).
                "record": self.record,
                "record_all_routes": record_all,
                "route_name": route_name,
                "no_gate": bool(payload.get("no_gate", True)),
                "use_gpu": bool(payload.get("use_gpu", False)),
            }
            self.modules = {
                "atlas_session": _module_status("starting", "Received test-flight command"),
                "route": _module_status("ready", f"{len(route)} waypoints"),
                "test_flight_runner": _module_status("pending", "Waiting for worker thread"),
                "tile_database": _module_status("pending", ""),
                "tile_mosaic": _module_status("pending", ""),
                "camera_model": _module_status("pending", ""),
                "simulation_runner": _module_status("pending", ""),
                "matcher": _module_status("pending", self.config["matcher"]),
                "runtime_loop": _module_status("pending", ""),
            }

            self.thread = threading.Thread(
                target=self._run,
                args=(route, route_name, self.config["speed"]),
                daemon=True,
            )
            self.thread.start()

        logger.info(
            "Atlas test flight start: matcher=%s tile_zoom=%s route_points=%d record_hz=%.2f",
            self.config["matcher"],
            self.config["tile_zoom"] if self.config["tile_zoom"] is not None else "config",
            len(route),
            self.config["record_hz"],
        )
        return {"ok": True, "status": "starting", "config": self.config}, 202

    def stop(self) -> tuple[dict, int]:
        with self.lock:
            self.stop_requested = True
            if self.status in {"starting", "running", "paused"}:
                self.status = "stopping"
        self.resume_event.set()  # wake a paused worker so it observes the stop
        return {"ok": True, "status": self.status}, 200

    def pause(self) -> tuple[dict, int]:
        with self.lock:
            if self.status != "running":
                return {"error": f"Cannot pause while {self.status}."}, 409
            self.status = "paused"
        self.resume_event.clear()
        return {"ok": True, "status": "paused"}, 200

    def resume(self) -> tuple[dict, int]:
        with self.lock:
            if self.status != "paused":
                return {"error": f"Cannot resume while {self.status}."}, 409
            self.status = "running"
        self.resume_event.set()
        return {"ok": True, "status": "running"}, 200

    def state(self) -> dict:
        with self.lock:
            events = list(self.events)
            elapsed_s = None
            if self.started_at is not None:
                end = self.finished_at if self.finished_at is not None else time.time()
                elapsed_s = max(0.0, end - self.started_at)
            return {
                "status": self.status,
                "event_count": len(events),
                "latest_event": self.latest_event,
                "metrics": _metrics_from_event_dicts(events, elapsed_s=elapsed_s),
                "error": self.error,
                "config": self.config,
                "started_at": self.started_at,
                "finished_at": self.finished_at,
            }

    def backend_state(self) -> dict:
        with self.lock:
            events = list(self.events)
            elapsed_s = None
            if self.started_at is not None:
                end = self.finished_at if self.finished_at is not None else time.time()
                elapsed_s = max(0.0, end - self.started_at)
            return {
                "status": self.status,
                "event_count": len(events),
                "latest_event": _compact_event(self.latest_event),
                "metrics": _metrics_from_event_dicts(events, elapsed_s=elapsed_s),
                "error": self.error,
                "config": dict(self.config),
                "started_at": self.started_at,
                "finished_at": self.finished_at,
                "modules": dict(self.modules),
                "thread_alive": bool(self.thread and self.thread.is_alive()),
            }

    def events_since(self, index: int) -> dict:
        with self.lock:
            start = max(0, min(index, len(self.events)))
            return {
                "status": self.status,
                "events": self.events[start:],
                "next_index": len(self.events),
                "error": self.error,
            }

    def _options_for_route(self, route: list[tuple[float, float]]) -> TestFlightOptions:
        """Build a single-route runner options object from the stored config."""
        cfg = self.config
        return TestFlightOptions(
            config=cfg["config"],
            tile_zoom=cfg["tile_zoom"],
            matcher=cfg["matcher"],
            route_waypoints=tuple(route),
            duration_s=cfg["duration_s"],
            dt=cfg["dt"],
            record_hz=cfg["record_hz"],
            alt_ft=cfg["alt_ft"],
            fov_deg=cfg["fov_deg"],
            search_radius_m=cfg["search_radius_m"],
            max_search_radius_m=cfg["max_search_radius_m"],
            min_score=cfg["min_score"],
            top_k=cfg["top_k"],
            include_frames=cfg["include_frames"],
            include_match_debug=cfg["include_match_debug"],
            lightglue_verify=cfg["lightglue_verify"],
            show_lightglue_window=cfg["show_lightglue_window"],
            lightglue_window_every_n=cfg["lightglue_window_every_n"],
            lightglue_window_wait_ms=cfg["lightglue_window_wait_ms"],
            route_until_complete=cfg["route_until_complete"],
            use_fusion=cfg["use_fusion"],
            low_rate_every_n=cfg["low_rate_every_n"],
            fusion_gate_k=cfg["fusion_gate_k"],
            low_rate_uncertainty_m=cfg["low_rate_uncertainty_m"],
            low_rate_run_on_loss=cfg["low_rate_run_on_loss"],
            # Track-A runtime flags (default OFF). high_rate only fires on coast
            # frames (use_fusion + low_rate_every_n>1); camera_realism adds
            # sensor noise + motion blur to rendered frames.
            high_rate=bool(cfg.get("high_rate", False)),
            high_rate_gsd_m=cfg.get("high_rate_gsd_m"),
            high_rate_backend=str(cfg.get("high_rate_backend", "patch")),
            high_rate_match_interval=int(cfg.get("high_rate_match_interval", 5) or 5),
            camera_realism=bool(cfg.get("camera_realism", False)),
            no_gate=bool(cfg.get("no_gate", True)),
            use_gpu=bool(cfg.get("use_gpu", False)),
        )

    def _run(self, route: list[tuple[float, float]], route_name: str, speed: float) -> None:
        """Run one route now, then any queued routes ('record all routes').

        Recording writes one JSONL of event dicts per route under a single
        per-Start directory and a manifest.json summarizing every route.
        """
        try:
            if self.record and self.record_dir is not None:
                self.record_dir.mkdir(parents=True, exist_ok=True)

            # First route runs now; queued routes ('record all routes') follow
            # sequentially with the same config.
            with self.lock:
                pending = [(route_name, route)] + list(self.route_queue)
                self.route_queue = []
            for name, route_pts in pending:
                with self.lock:
                    self.current_route_name = name
                stopped = self._run_one_route(name, route_pts, speed)
                if stopped:
                    break

            with self.lock:
                if self.status not in {"stopped", "stopping"}:
                    self.status = "finished"
                elif self.status == "stopping":
                    self.status = "stopped"
                self.finished_at = time.time()
                self.modules["runtime_loop"] = _module_status(self.status, f"{len(self.events)} frames")
                self.modules["atlas_session"] = _module_status(self.status, "Test flight ended")

            if self.record and self.record_dir is not None:
                self._write_manifest()
            logger.info("Atlas test flight %s: frames=%d", self.status, len(self.events))
        except Exception as exc:
            logger.exception("Atlas test flight failed")
            with self.lock:
                self.status = "failed"
                self.error = str(exc)
                self.finished_at = time.time()
                self.modules["test_flight_runner"] = _module_status("failed", str(exc))
                self.modules["runtime_loop"] = _module_status("failed", str(exc))

    def _run_one_route(
        self, route_name: str, route: list[tuple[float, float]], speed: float
    ) -> bool:
        """Stream one route's events. Returns True if a stop was requested."""
        previous_t: float | None = None
        options = self._options_for_route(route)
        # Reset the live event buffer per route so the GUI shows the current run.
        with self.lock:
            self.events = []
            self.latest_event = None

        self._set_module("test_flight_runner", "initializing", "Constructing VBN runtime")
        # Hand the runner the grouped RunConfig. _options_for_route stays the flat
        # dict-driven builder (the ergonomic shim); grouping happens in one place.
        runner = TestFlightRunner(options.to_run_config())

        jsonl_path: Path | None = None
        jsonl_file = None
        frames_written = 0
        if self.record and self.record_dir is not None:
            jsonl_path = self.record_dir / f"{_slugify(route_name)}.jsonl"
            jsonl_file = jsonl_path.open("w", encoding="utf-8")

        with self.lock:
            self.status = "running"
            self.modules.update({
                "atlas_session": _module_status("running", f"Streaming '{route_name}'"),
                "test_flight_runner": _module_status("ready", "Runtime constructed"),
                "tile_database": _module_status("ready", str(runner.db.db_path)),
                "tile_mosaic": _module_status(
                    "ready",
                    f"z{runner.mosaic.zoom} {runner.mosaic.image.shape[1]}x{runner.mosaic.image.shape[0]}",
                ),
                "camera_model": _module_status(
                    "ready",
                    f"fov={options.fov_deg:g} output=224 attitude_warp={not options.no_attitude_warp}",
                ),
                "simulation_runner": _module_status(
                    "ready",
                    f"{type(runner.sim_bundle.runner).__name__}, {len(runner.sim_bundle.waypoints)} waypoints",
                ),
                "matcher": _module_status("ready", runner.matcher_bundle.mode),
                "runtime_loop": _module_status("running", "Waiting for first frame"),
            })

        stop = False
        try:
            for event in runner.iter_events():
                with self.lock:
                    if self.stop_requested:
                        self.status = "stopped"
                        stop = True
                        break

                # Block here while paused (no new frames computed) until resumed/stopped.
                while not self.resume_event.wait(timeout=0.2):
                    if self.stop_requested:
                        break
                with self.lock:
                    if self.stop_requested:
                        self.status = "stopped"
                        stop = True
                        break

                data = event.to_dict()
                if jsonl_file is not None:
                    jsonl_file.write(json.dumps(data) + "\n")
                    jsonl_file.flush()
                    frames_written += 1
                with self.lock:
                    self.events.append(data)
                    self.latest_event = data
                    self.modules["runtime_loop"] = _module_status(
                        "running",
                        f"frame {event.frame_index + 1}/{event.total_frames} status={event.status}",
                    )
                    self.modules["matcher"] = _module_status(
                        "running",
                        f"{event.matcher} status={event.status}",
                    )

                if previous_t is not None and speed > 0.0:
                    delay = max(0.0, (event.t_sec - previous_t) / speed)
                    time.sleep(min(delay, 2.0))
                previous_t = event.t_sec
        finally:
            if jsonl_file is not None:
                jsonl_file.close()

        if self.record and jsonl_path is not None:
            with self.lock:
                events_snapshot = list(self.events)
            self.record_files.append({
                "route": route_name,
                "jsonl": jsonl_path.name,
                "frames": frames_written,
                "metrics": _metrics_from_event_dicts(events_snapshot),
            })
        return stop

    def _write_manifest(self) -> None:
        """Write manifest.json summarizing the recorded run(s)."""
        if self.record_dir is None:
            return
        cfg = dict(self.config)
        first = self.record_files[0] if self.record_files else {}
        manifest = {
            "created_at": self.started_at,
            "created_iso": time.strftime(
                "%Y-%m-%d %H:%M:%S", time.localtime(self.started_at or time.time())
            ),
            "config": cfg,
            "matcher": cfg.get("matcher"),
            "dataset": cfg.get("config"),
            "use_fusion": bool(cfg.get("use_fusion")),
            "record_all_routes": bool(cfg.get("record_all_routes")),
            "routes": self.record_files,
            # Convenience top-level summary (first route) for the list view.
            "route": first.get("route"),
            "frames": first.get("frames"),
            "cep90_m": (first.get("metrics") or {}).get("cep90_m"),
        }
        manifest_path = self.record_dir / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        logger.info("Atlas recording saved: %s (%d route(s))", self.record_dir, len(self.record_files))

    def _set_module(self, name: str, status: str, detail: str) -> None:
        with self.lock:
            self.modules[name] = _module_status(status, detail)


def _module_status(status: str, detail: str) -> dict:
    return {
        "status": status,
        "detail": detail,
        "updated_at": time.time(),
    }


def _slugify(value: str) -> str:
    """Filesystem-safe slug for recording dir/file names."""
    cleaned = "".join(c if (c.isalnum() or c in "-_") else "-" for c in str(value).strip())
    cleaned = "-".join(part for part in cleaned.split("-") if part)
    return cleaned or "run"


def _parse_route_payload(data) -> list[tuple[float, float]]:
    if isinstance(data, dict):
        if "route" in data:
            return _parse_route_payload(data["route"])
        if "waypoints" in data:
            return _parse_route_payload(data["waypoints"])

    if not isinstance(data, list):
        return []

    route = []
    for item in data:
        if isinstance(item, dict):
            lat = item.get("lat")
            lon = item.get("lon", item.get("lng"))
        elif isinstance(item, (list, tuple)) and len(item) >= 2:
            lat, lon = item[0], item[1]
        else:
            continue
        try:
            route.append((float(lat), float(lon)))
        except (TypeError, ValueError):
            continue
    return route


def _parse_optional_int(value) -> int | None:
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _parse_optional_float(value) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _route_config_aoi_error(
    config_name: str,
    route: list[tuple[float, float]],
    *,
    margin_deg: float = 0.005,
) -> str | None:
    """Return an API-friendly error when the route is outside the selected dataset."""
    try:
        cfg = load_config(resolve_config_path(config_name))
    except Exception as exc:  # noqa: BLE001 - keep API response actionable
        return f"Could not load selected dataset config '{config_name}': {exc}"

    aoi = cfg.get("area_of_interest", {})
    required = ("lat_min", "lat_max", "lon_min", "lon_max")
    if not all(key in aoi for key in required):
        return None

    route_lats = [lat for lat, _ in route]
    route_lons = [lon for _, lon in route]
    route_bounds = (
        min(route_lats),
        max(route_lats),
        min(route_lons),
        max(route_lons),
    )
    aoi_bounds = (
        float(aoi["lat_min"]),
        float(aoi["lat_max"]),
        float(aoi["lon_min"]),
        float(aoi["lon_max"]),
    )
    outside = (
        route_bounds[0] < aoi_bounds[0] - margin_deg
        or route_bounds[1] > aoi_bounds[1] + margin_deg
        or route_bounds[2] < aoi_bounds[2] - margin_deg
        or route_bounds[3] > aoi_bounds[3] + margin_deg
    )
    if not outside:
        return None

    return (
        "Route is outside the selected dataset AOI. "
        f"dataset={config_name} "
        f"AOI lat={aoi_bounds[0]:.4f}..{aoi_bounds[1]:.4f} "
        f"lon={aoi_bounds[2]:.4f}..{aoi_bounds[3]:.4f}; "
        f"route lat={route_bounds[0]:.4f}..{route_bounds[1]:.4f} "
        f"lon={route_bounds[2]:.4f}..{route_bounds[3]:.4f}. "
        "Select a matching dataset or prepare an index for this route area."
    )


def _true_path_length_m(events: list[dict]) -> float:
    """Cumulative length (m) of the TRUE flight path flown so far: sum of
    haversine distances between consecutive events' true positions. Every event
    (low-rate, coast, held) carries a true_position, so this tracks the full
    distance travelled regardless of matcher status."""
    total = 0.0
    prev: tuple[float, float] | None = None
    for event in events:
        tp = event.get("true_position")
        if not tp or tp.get("lat") is None or tp.get("lon") is None:
            continue
        cur = (float(tp["lat"]), float(tp["lon"]))
        if prev is not None:
            total += haversine_m(prev[0], prev[1], cur[0], cur[1])
        prev = cur
    return total


def _metrics_from_event_dicts(events: list[dict], elapsed_s: float | None = None) -> dict:
    errors = [float(event["error_m"]) for event in events if event.get("error_m") is not None]
    skipped = sum(1 for event in events if str(event.get("status", "")).startswith("skipped"))
    held = sum(
        1
        for event in events
        if event.get("estimated_position") is None
        and not str(event.get("status", "")).startswith("skipped")
    )
    summary = summarize_errors(
        errors,
        total_frames=len(events),
        skipped_frames=skipped,
        held_frames=held,
        elapsed_s=elapsed_s,
    )

    def finite(value):
        if value is None or not math.isfinite(value):
            return None
        return float(value)

    return {
        "total_frames": summary.total_frames,
        "valid_frames": summary.valid_frames,
        "skipped_frames": summary.skipped_frames,
        "held_frames": summary.held_frames,
        "mean_error_m": finite(summary.mean_error_m),
        "cep50_m": finite(summary.cep50_m),
        "cep90_m": finite(summary.cep90_m),
        "cep95_m": finite(summary.cep95_m),
        "max_error_m": finite(summary.max_error_m),
        "under_100m_pct": summary.under_100m_pct,
        "under_300m_pct": summary.under_300m_pct,
        "fps": finite(summary.fps),
        "path_length_m": finite(_true_path_length_m(events)),
    }


def _compact_event(event: dict | None) -> dict | None:
    if not event:
        return None
    compact = {
        key: value
        for key, value in event.items()
        if key not in {"camera_frame_b64", "matcher_debug"}
    }
    debug = event.get("matcher_debug")
    if isinstance(debug, dict):
        compact["matcher_debug"] = {
            key: value
            for key, value in debug.items()
            if not key.endswith("_b64")
        }
    return compact


def _tile_db_summary() -> dict:
    if not DB_PATH.exists():
        return {
            "path": str(DB_PATH),
            "exists": False,
            "total_tiles": 0,
            "zoom_levels": [],
            "regions": 0,
            "size_mb": 0.0,
        }

    by_zoom = get_tile_bounds(str(DB_PATH))
    return {
        "path": str(DB_PATH),
        "exists": True,
        "total_tiles": sum(len(info["tiles"]) for info in by_zoom.values()),
        "zoom_levels": sorted(by_zoom.keys()),
        "regions": len(cluster_regions(by_zoom)),
        "size_mb": round(DB_PATH.stat().st_size / (1024 * 1024), 2),
    }


def _available_tile_zooms(path: Path | str = DB_PATH) -> list[int]:
    db_path = Path(path)
    if not db_path.exists():
        return []
    return sorted(get_tile_bounds(str(db_path)).keys())


def tile_zooms_response(path: Path | str = DB_PATH) -> dict:
    db_path = Path(path)
    if not db_path.exists():
        return {"zooms": []}
    by_zoom = get_tile_bounds(str(db_path))
    all_lats, all_lons = [], []
    for info in by_zoom.values():
        all_lats.extend([info["lat_min"], info["lat_max"]])
        all_lons.extend([info["lon_min"], info["lon_max"]])
    # Additive "bounds" field (existing callers only read zoom/count): lets the
    # Replay page frame the map on the downloaded-tile coverage instead of a
    # far-away default location.
    bounds = None
    if all_lats and all_lons:
        bounds = {
            "lat_min": min(all_lats), "lat_max": max(all_lats),
            "lon_min": min(all_lons), "lon_max": max(all_lons),
        }
    return {
        "zooms": [
            {"zoom": int(zoom), "count": len(info["tiles"])}
            for zoom, info in sorted(by_zoom.items())
        ],
        "bounds": bounds,
    }


def remove_tiles_response(payload: dict) -> tuple[dict, int]:
    """Delete already-downloaded tiles for one explicit region/zoom.

    Destructive: requires an explicit zoom + a bounding box AND confirm=true so a
    stray empty payload can never wipe the whole DB. Deletes matching rows from
    the tile DB and removes the backing image files on disk.
    """
    if not bool(payload.get("confirm", False)):
        return {"error": "Tile removal requires confirm=true."}, 400

    zoom = _parse_optional_int(payload.get("zoom"))
    if zoom is None:
        return {"error": "An explicit zoom is required for tile removal."}, 400

    try:
        lat_min = float(payload["lat_min"])
        lat_max = float(payload["lat_max"])
        lon_min = float(payload["lon_min"])
        lon_max = float(payload["lon_max"])
    except (KeyError, TypeError, ValueError):
        return {
            "error": "An explicit bounding box (lat_min/lat_max/lon_min/lon_max) is required.",
        }, 400

    if lat_min > lat_max:
        lat_min, lat_max = lat_max, lat_min
    if lon_min > lon_max:
        lon_min, lon_max = lon_max, lon_min

    if not DB_PATH.exists():
        return {"error": "Tile DB does not exist."}, 404

    try:
        conn = sqlite3.connect(str(DB_PATH))
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT id, image_path FROM tiles WHERE zoom=? AND "
            "lat_center BETWEEN ? AND ? AND lon_center BETWEEN ? AND ?",
            (zoom, lat_min, lat_max, lon_min, lon_max),
        ).fetchall()
        ids = [int(r["id"]) for r in rows]
        files_removed = 0
        for r in rows:
            for candidate in (
                Path(r["image_path"]),
                REPO_ROOT / r["image_path"],
                PROJECT_ROOT / r["image_path"],
            ):
                try:
                    if candidate.exists():
                        candidate.unlink()
                        files_removed += 1
                        break
                except OSError:
                    pass
        if ids:
            conn.executemany("DELETE FROM tiles WHERE id=?", [(i,) for i in ids])
            conn.commit()
        total_in_db = conn.execute("SELECT COUNT(*) FROM tiles").fetchone()[0]
        conn.close()
    except sqlite3.Error as exc:
        return {"error": f"Tile removal failed: {exc}"}, 500

    logger.info(
        "API tile remove: z%d [%.3f,%.3f]x[%.3f,%.3f] -> %d rows, %d files",
        zoom, lat_min, lat_max, lon_min, lon_max, len(ids), files_removed,
    )
    return {
        "ok": True,
        "removed_tiles": len(ids),
        "removed_files": files_removed,
        "zoom": zoom,
        "total_in_db": int(total_in_db),
    }, 200


def low_rate_query_response(payload: dict) -> tuple[dict, int]:
    """Run a low-rate descriptor query from Atlas."""
    try:
        from vns.cli.query_low_rate import query_image

        result = query_image(
            config=str(payload.get("config", "atlas_local_dinov3_vlad")),
            image_path=str(payload.get("image", "")),
            top_k=int(payload.get("top_k", 5)),
            device=payload.get("device") or None,
            use_gpu=bool(payload.get("use_gpu", False)),
        )
    except FileNotFoundError as exc:
        return {"error": str(exc)}, 404
    except Exception as exc:  # noqa: BLE001 - return API-friendly error
        logger.exception("Low-rate query failed")
        return {"error": str(exc)}, 500
    return result, 200


# ─── Replay: read-only access to recorded flights ──────────────────────────

def _safe_recording_dir(path: str) -> Path | None:
    """Resolve a recording directory inside RECORDINGS_DIR (no path traversal).

    ``path`` may be a recording dir name, a relative path under recordings/,
    or a path to a manifest.json inside one.
    """
    if not path:
        return None
    candidate = Path(path)
    if candidate.is_absolute():
        resolved = candidate
    else:
        resolved = (RECORDINGS_DIR / candidate)
    resolved = resolved.resolve()
    if resolved.name == "manifest.json":
        resolved = resolved.parent
    try:
        resolved.relative_to(RECORDINGS_DIR.resolve())
    except ValueError:
        return None
    if not resolved.is_dir():
        return None
    return resolved


def replay_list_response() -> dict:
    """List recorded flights (newest first) with manifest summaries."""
    recordings: list[dict] = []
    if RECORDINGS_DIR.exists():
        for manifest_path in sorted(RECORDINGS_DIR.glob("*/manifest.json")):
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            rel = manifest_path.parent.relative_to(RECORDINGS_DIR)
            routes = manifest.get("routes") or []
            recordings.append({
                "path": str(rel),
                "name": str(rel),
                "created_iso": manifest.get("created_iso"),
                "created_at": manifest.get("created_at"),
                "matcher": manifest.get("matcher"),
                "dataset": manifest.get("dataset"),
                "use_fusion": bool(manifest.get("use_fusion")),
                "route": manifest.get("route"),
                "frames": manifest.get("frames"),
                "cep90_m": manifest.get("cep90_m"),
                "n_routes": len(routes),
                "routes": [
                    {
                        "route": r.get("route"),
                        "jsonl": r.get("jsonl"),
                        "frames": r.get("frames"),
                        "cep90_m": (r.get("metrics") or {}).get("cep90_m"),
                    }
                    for r in routes
                ],
            })
    recordings.sort(key=lambda r: r.get("created_at") or 0, reverse=True)
    return {"recordings": recordings}


def _replay_jsonl_for(rec_dir: Path, route: str | None) -> Path | None:
    """Pick the JSONL file inside a recording dir for the requested route."""
    jsonls = sorted(rec_dir.glob("*.jsonl"))
    if not jsonls:
        return None
    if route:
        wanted = _slugify(route) + ".jsonl"
        for path in jsonls:
            if path.name == wanted:
                return path
    return jsonls[0]


def replay_load_response(path: str, route: str | None = None) -> tuple[dict, int]:
    """Return a recording's manifest + lightweight per-frame index (no images).

    The frame index gives the scrubber its error curve, schedule colors and
    seek targets without shipping every base64 frame up front; individual
    frames (with images) are fetched on demand via /api/replay/event/{i}.
    """
    rec_dir = _safe_recording_dir(path)
    if rec_dir is None:
        return {"error": "Recording not found."}, 404
    manifest: dict = {}
    manifest_path = rec_dir / "manifest.json"
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            manifest = {}

    jsonl_path = _replay_jsonl_for(rec_dir, route)
    if jsonl_path is None:
        return {"error": "Recording has no event data."}, 404

    frames: list[dict] = []
    first_false_lock = None
    first_track_lost = None
    try:
        with jsonl_path.open("r", encoding="utf-8") as f:
            for i, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue
                try:
                    ev = json.loads(line)
                except json.JSONDecodeError:
                    continue
                err = ev.get("error_m")
                status = str(ev.get("status", ""))
                frames.append({
                    "i": i,
                    "frame_index": ev.get("frame_index"),
                    "t_sec": ev.get("t_sec"),
                    "error_m": err,
                    "status": status,
                    "schedule_reason": ev.get("schedule_reason"),
                    "low_rate_ran": ev.get("low_rate_ran"),
                })
                if first_false_lock is None and err is not None and err > 200:
                    first_false_lock = i
                if first_track_lost is None and (
                    "lost" in status or status.startswith("held") or status == "coast_predicted"
                ):
                    first_track_lost = i
    except OSError as exc:
        return {"error": f"Could not read recording: {exc}"}, 500

    routes = manifest.get("routes") or []
    return {
        "path": str(rec_dir.relative_to(RECORDINGS_DIR.resolve())),
        "route": route,
        "jsonl": jsonl_path.name,
        "manifest": manifest,
        "routes": [
            {"route": r.get("route"), "jsonl": r.get("jsonl"), "frames": r.get("frames")}
            for r in routes
        ],
        "n_frames": len(frames),
        "frames": frames,
        "seek": {
            "first_false_lock": first_false_lock,
            "first_track_lost": first_track_lost,
        },
        "config": manifest.get("config", {}),
        "use_fusion": bool(manifest.get("use_fusion")),
    }, 200


def replay_event_response(path: str, index: int, route: str | None = None) -> tuple[dict, int]:
    """Return one full event dict (with images) from a recording's JSONL."""
    rec_dir = _safe_recording_dir(path)
    if rec_dir is None:
        return {"error": "Recording not found."}, 404
    jsonl_path = _replay_jsonl_for(rec_dir, route)
    if jsonl_path is None:
        return {"error": "Recording has no event data."}, 404
    if index < 0:
        return {"error": "Index out of range."}, 400
    try:
        with jsonl_path.open("r", encoding="utf-8") as f:
            for i, line in enumerate(f):
                if i == index:
                    line = line.strip()
                    if not line:
                        return {"error": "Empty event."}, 404
                    return {"event": json.loads(line), "index": index}, 200
    except (OSError, json.JSONDecodeError) as exc:
        return {"error": f"Could not read event: {exc}"}, 500
    return {"error": "Index out of range."}, 404


def backend_status() -> dict:
    route_library = load_route_library()
    return {
        "server": {
            "pid": os.getpid(),
            "cwd": str(REPO_ROOT),
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "threads": [
                {
                    "name": thread.name,
                    "ident": thread.ident,
                    "daemon": thread.daemon,
                    "alive": thread.is_alive(),
                }
                for thread in threading.enumerate()
            ],
        },
        "atlas": {
            "db": _tile_db_summary(),
            "routes": len(route_library["routes"]),
            "routes_path": str(ROUTES_PATH),
            "tiles_dir": str(OUTPUT_DIR),
        },
        "test_flight": test_flight_session.backend_state(),
        "logs": recent_log_handler.recent(),
    }


test_flight_session = AtlasTestFlightSession()
test_runner_session = TestRunnerSession()


def load_route_library(path: Path | str | None = None) -> dict:
    route_path = Path(path or ROUTES_PATH)
    if not route_path.exists():
        return {"routes": []}
    try:
        data = json.loads(route_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {"routes": []}
    routes = data.get("routes", []) if isinstance(data, dict) else []
    normalized = []
    for route in routes:
        entry = _normalize_route_entry(route)
        if entry:
            normalized.append(entry)
    return {"routes": normalized}


def save_route_library(data: dict, path: Path | str | None = None) -> None:
    route_path = Path(path or ROUTES_PATH)
    route_path.parent.mkdir(parents=True, exist_ok=True)
    route_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def save_named_route(name: str, points: list[tuple[float, float]]) -> dict:
    name = name.strip()
    if not name:
        raise ValueError("Route name is required.")
    if len(points) < 2:
        raise ValueError("Route must contain at least two waypoints.")

    library = load_route_library()
    route = {
        "name": name,
        "points": [{"lat": lat, "lon": lon} for lat, lon in points],
        "updated_at": time.time(),
    }
    routes = [entry for entry in library["routes"] if entry["name"] != name]
    routes.append(route)
    routes.sort(key=lambda item: item["name"].lower())
    library["routes"] = routes
    save_route_library(library)
    return route


def delete_named_route(name: str) -> bool:
    library = load_route_library()
    before = len(library["routes"])
    library["routes"] = [entry for entry in library["routes"] if entry["name"] != name]
    save_route_library(library)
    return len(library["routes"]) != before


def get_named_route(name: str) -> dict | None:
    for route in load_route_library()["routes"]:
        if route["name"] == name:
            return route
    return None


def find_route_by_name(name: str, regions: list[dict] | None = None) -> dict | None:
    for route in routes_response(regions)["routes"]:
        if route["name"] == name:
            return route
    return None


def default_route_from_regions(regions: list[dict]) -> dict | None:
    if not regions:
        return None

    region = max(regions, key=lambda r: (int(r["zoom"]), int(r["count"])))
    lat_min = float(region["lat_min"])
    lat_max = float(region["lat_max"])
    lon_min = float(region["lon_min"])
    lon_max = float(region["lon_max"])
    lat_span = max(0.0, lat_max - lat_min)
    lon_span = max(0.0, lon_max - lon_min)

    inset_lat = min(lat_span * 0.15, 0.01)
    inset_lon = min(lon_span * 0.15, 0.01)
    if lon_span >= lat_span:
        mid_lat = (lat_min + lat_max) / 2.0
        points = [
            {"lat": mid_lat, "lon": lon_min + inset_lon},
            {"lat": mid_lat, "lon": lon_max - inset_lon},
        ]
    else:
        mid_lon = (lon_min + lon_max) / 2.0
        points = [
            {"lat": lat_min + inset_lat, "lon": mid_lon},
            {"lat": lat_max - inset_lat, "lon": mid_lon},
        ]

    return {
        "name": "Default Line",
        "readonly": True,
        "points": points,
        "region": {
            "zoom": int(region["zoom"]),
            "count": int(region["count"]),
        },
    }


def load_benchmark_routes(directory: Path | str = BENCH_ROUTES_DIR) -> list[dict]:
    """Load frozen benchmark routes (sweep-*.json etc.) as read-only entries.

    These store waypoints as [lat, lon] pairs under a "waypoints" key, which
    ``_parse_route_payload`` already understands. Returned sorted so "sweep-1"
    comes before "sweep-10" (natural-ish: numeric suffix when present).
    """
    route_dir = Path(directory)
    if not route_dir.is_dir():
        return []
    entries = []
    for path in route_dir.glob("*.json"):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(data, dict):
            continue
        name = str(data.get("name") or path.stem).strip()
        points = _parse_route_payload(data.get("waypoints", data.get("points")))
        if not name or len(points) < 2:
            continue
        entries.append({
            "name": name,
            "readonly": True,
            "points": [{"lat": lat, "lon": lon} for lat, lon in points],
        })

    def _sort_key(entry: dict) -> tuple:
        name = entry["name"]
        head, _, tail = name.rpartition("-")
        if head and tail.isdigit():
            return (head, 0, int(tail))
        return (name, 1, 0)

    return sorted(entries, key=_sort_key)


def routes_response(regions: list[dict] | None = None) -> dict:
    if regions is None:
        regions = cluster_regions(get_tile_bounds(str(DB_PATH)))
    library = load_route_library()
    routes = []
    default_route = default_route_from_regions(regions)
    if default_route:
        routes.append(default_route)
    routes.extend(library["routes"])
    # Append frozen benchmark routes (sweep-1.., sivri1) the user can fly without
    # redrawing them. Skip any whose name a user-saved route already provides.
    existing = {r["name"] for r in routes}
    for bench in load_benchmark_routes():
        if bench["name"] not in existing:
            routes.append(bench)
            existing.add(bench["name"])
    return {"routes": routes}


def _normalize_route_entry(data) -> dict | None:
    if not isinstance(data, dict):
        return None
    name = str(data.get("name", "")).strip()
    points = _parse_route_payload(data.get("points"))
    if not name or len(points) < 2:
        return None
    return {
        "name": name,
        "points": [{"lat": lat, "lon": lon} for lat, lon in points],
        "updated_at": data.get("updated_at"),
    }


def get_tile_bounds(db_path: str) -> dict:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        "SELECT zoom, tx, ty, lat_center, lon_center, image_path FROM tiles ORDER BY zoom, tx, ty"
    ).fetchall()
    conn.close()

    by_zoom = {}
    for r in rows:
        z = r["zoom"]
        if z not in by_zoom:
            by_zoom[z] = {"tiles": [], "lat_min": 90, "lat_max": -90, "lon_min": 180, "lon_max": -180}
        by_zoom[z]["tiles"].append({
            "tx": r["tx"], "ty": r["ty"],
            "lat": r["lat_center"], "lon": r["lon_center"],
        })
        by_zoom[z]["lat_min"] = min(by_zoom[z]["lat_min"], r["lat_center"])
        by_zoom[z]["lat_max"] = max(by_zoom[z]["lat_max"], r["lat_center"])
        by_zoom[z]["lon_min"] = min(by_zoom[z]["lon_min"], r["lon_center"])
        by_zoom[z]["lon_max"] = max(by_zoom[z]["lon_max"], r["lon_center"])

    return by_zoom


def cluster_regions(by_zoom):
    regions = []
    for z, info in sorted(by_zoom.items()):
        tiles = info["tiles"]
        visited = [False] * len(tiles)
        for i, t in enumerate(tiles):
            if visited[i]:
                continue
            cluster = [t]
            visited[i] = True
            for j in range(i + 1, len(tiles)):
                if visited[j]:
                    continue
                if abs(t["lat"] - tiles[j]["lat"]) < 2 and abs(t["lon"] - tiles[j]["lon"]) < 2:
                    cluster.append(tiles[j])
                    visited[j] = True
            lats = [c["lat"] for c in cluster]
            lons = [c["lon"] for c in cluster]
            regions.append({
                "zoom": z, "count": len(cluster),
                "lat_min": min(lats), "lat_max": max(lats),
                "lon_min": min(lons), "lon_max": max(lons),
                "center": [(min(lats) + max(lats)) / 2, (min(lons) + max(lons)) / 2],
            })
    return regions


def resolve_tile_image_path(db_path: str, z: int, x: int, y: int) -> Path | None:
    standard_path = PROJECT_ROOT / "data" / "tiles" / str(z) / str(x) / f"{y}.png"
    if standard_path.exists():
        return standard_path

    db_file = Path(db_path)
    if not db_file.exists():
        return None

    try:
        db = TileDatabase(db_file)
        row = db.get_tile(z, x, y)
    except sqlite3.Error:
        return None

    if not row:
        return None

    raw_path = Path(row["image_path"])
    candidates = [
        raw_path,
        REPO_ROOT / raw_path,
        PROJECT_ROOT / raw_path,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def _tile_content_type(path: Path) -> str:
    if path.suffix.lower() in {".jpg", ".jpeg"}:
        return "image/jpeg"
    if path.suffix.lower() == ".webp":
        return "image/webp"
    return "image/png"


def _map_defaults(db_path: str) -> dict[str, Any]:
    by_zoom = get_tile_bounds(db_path)
    if not by_zoom:
        return {
            "center_lat": 20.0,
            "center_lon": 0.0,
            "min_tile_zoom": 1,
            "max_tile_zoom": 19,
        }

    all_lats, all_lons = [], []
    for info in by_zoom.values():
        all_lats.extend([info["lat_min"], info["lat_max"]])
        all_lons.extend([info["lon_min"], info["lon_max"]])
    return {
        "center_lat": sum(all_lats) / len(all_lats),
        "center_lon": sum(all_lons) / len(all_lons),
        "min_tile_zoom": min(by_zoom.keys()),
        "max_tile_zoom": max(by_zoom.keys()),
    }


def _nav_bar_html(active: str) -> str:
    """Shared top navigation bar across all Atlas pages.

    Returns a self-contained horizontal nav strip (inline styles only, so it is
    safe to embed in f-strings, .format() and .replace() templates alike). The
    link whose key matches ``active`` is highlighted. ``active`` values:
    "map", "dataset", "tests", "backend" (or "" / unknown for no highlight).
    """
    links = (
        ("map", "/", "Map"),
        ("dataset", "/dataset", "Dataset"),
        ("replay", "/replay", "Replay"),
        ("datatest", "/datatest", "DataTest"),
        ("architecture", "/architecture", "Architecture &amp; Docs"),
        ("tests", "/tests", "Test Dashboard"),
        ("backend", "/backend", "Backend Monitor"),
    )
    bar_style = (
        "display:flex;align-items:center;gap:4px;height:34px;padding:0 12px;"
        "background:#08121a;border-bottom:1px solid #16303d;font-size:12px;"
        "font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;"
        "position:relative;z-index:1200;"
    )
    brand_style = (
        "color:#00e5ff;font-weight:bold;letter-spacing:0.5px;margin-right:14px;"
        "text-transform:uppercase;"
    )
    base_link = (
        "color:#9fb3bd;text-decoration:none;padding:5px 12px;border-radius:4px;"
        "border:1px solid transparent;"
    )
    active_link = (
        "color:#08121a;background:#00e5ff;font-weight:bold;text-decoration:none;"
        "padding:5px 12px;border-radius:4px;border:1px solid #00e5ff;"
    )
    items = []
    for key, href, label in links:
        style = active_link if key == active else base_link
        items.append(f'<a href="{href}" style="{style}">{label}</a>')
    return (
        f'<nav style="{bar_style}">'
        f'<span style="{brand_style}">VNS Atlas</span>'
        + "".join(items)
        + "</nav>"
    )


def make_match_detail_html(db_path: str) -> str:
    defaults = _map_defaults(db_path)
    html = """<!DOCTYPE html>
<html>
<head>
<title>Atlas Match Detail</title>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" />
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>
  * { box-sizing: border-box; }
  body {
    margin: 0; background: #060a0d; color: #d7e3ea;
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 13px; overflow: hidden;
  }
  header {
    height: 44px; display: flex; align-items: center; justify-content: space-between;
    padding: 0 14px; background: #0b141b; border-bottom: 1px solid #16303d;
  }
  header h1 { margin: 0; color: #00e5ff; font-size: 16px; }
  header a { color: #8bc34a; text-decoration: none; }
  #layout {
    height: calc(100vh - 78px); display: grid;
    grid-template-columns: minmax(520px, 48vw) minmax(0, 1fr);
    min-height: 0;
  }
  #camera-side {
    min-width: 0; min-height: 0; display: grid;
    grid-template-rows: 34px minmax(0, 1fr) 34px 240px;
    border-right: 1px solid #16303d; background: #080d12;
  }
  #map-side {
    min-width: 0; min-height: 0; display: grid;
    grid-template-rows: minmax(0, 1fr) 170px;
    overflow: hidden;
  }
  .title {
    display: flex; align-items: center; justify-content: space-between;
    padding: 8px 10px; color: #00e5ff; border-bottom: 1px solid #16303d;
    background: #0d1820; font-weight: bold;
  }
  #camera-box, #crop-box {
    min-height: 0; display: flex; align-items: center; justify-content: center;
    background: #030507; border-bottom: 1px solid #16303d; overflow: hidden;
  }
  #match-box {
    min-height: 0; display: flex; align-items: center; justify-content: center;
    background: #030507; border-bottom: 1px solid #16303d; overflow: hidden; padding: 8px;
  }
  #match-img {
    max-width: 100%; max-height: 100%; object-fit: contain; image-rendering: auto;
  }
  #thumb-row {
    min-height: 0; display: grid; grid-template-columns: 1fr 1fr; gap: 8px;
    padding: 8px; background: #080a0c; overflow: hidden;
  }
  .thumb {
    min-width: 0; min-height: 0; display: flex; align-items: center; justify-content: center;
    border: 1px solid #16303d; background: #030507; overflow: hidden;
  }
  .thumb img { max-width: 100%; max-height: 100%; object-fit: contain; }
  #camera-thumb-img { transform: rotate(-90deg); transform-origin: center center; }
  #map { min-width: 0; min-height: 0; position: relative; z-index: 0; }
  #info {
    display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 10px;
    padding: 10px; border-top: 1px solid #16303d; background: #0b1117;
    overflow-y: auto; position: relative; z-index: 1; min-height: 170px;
  }
  .metric {
    min-width: 0; border-left: 2px solid #244553; padding-left: 9px;
    color: #8ea0aa; overflow-wrap: anywhere;
  }
  .metric b { display: block; color: #fff; margin-top: 3px; font-size: 14px; }
  .legend {
    position: absolute; z-index: 900; right: 10px; top: 88px;
    background: rgba(5, 8, 11, 0.88); border: 1px solid #16303d;
    padding: 8px 10px; border-radius: 6px;
  }
  .legend div { margin: 4px 0; }
  .swatch {
    display: inline-block; width: 12px; height: 12px; margin-right: 6px;
    vertical-align: -2px; border: 1px solid rgba(255,255,255,0.65);
  }
  #empty {
    color: #62727c; text-align: center; padding: 20px;
  }
  #match-empty {
    color: #62727c; text-align: center; padding: 20px;
  }
  @media (max-width: 900px) {
    body { overflow: auto; }
    #layout { height: auto; min-height: calc(100vh - 78px); grid-template-columns: 1fr; }
    #camera-side { min-height: 80vh; }
    #map-side { min-height: 80vh; }
    #camera-side { border-right: 0; }
    #info { grid-template-columns: 1fr 1fr; }
  }
</style>
</head>
<body>
__NAV__
<header>
  <h1>Atlas Match Detail</h1>
  <div><span id="status">waiting</span></div>
</header>
<div id="layout">
  <div id="camera-side">
    <div class="title"><span>Camera / Compared Map Matches</span><span id="frame-label">-</span></div>
    <div id="match-box"><div id="match-empty">waiting for LightGlue match lines</div><img id="match-img" alt="" style="display:none;"></div>
    <div class="title"><span>Reference Views</span><span id="crop-label">-</span></div>
    <div id="thumb-row">
      <div class="thumb"><div id="empty">camera waiting</div><img id="camera-thumb-img" alt="" style="display:none;"></div>
      <div class="thumb"><img id="crop-thumb-img" alt="" style="display:none;"></div>
    </div>
  </div>
  <div id="map-side">
    <div id="map"></div>
    <div id="info"></div>
  </div>
</div>
<div class="legend">
  <div><span class="swatch" style="background:#00e676;"></span>truth</div>
  <div><span class="swatch" style="background:#ff5252;"></span>VBN estimate</div>
  <div><span class="swatch" style="background:rgba(0,229,255,0.35);"></span>camera footprint</div>
  <div><span class="swatch" style="background:rgba(255,82,170,0.30);"></span>matched footprint</div>
  <div><span class="swatch" style="background:rgba(255,213,79,0.35);"></span>search/compare area</div>
</div>
<script>
var map = L.map('map').setView([__CENTER_LAT__, __CENTER_LON__], 14);
L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', {
  maxZoom: 19, attribution: '&copy; OSM'
}).addTo(map);
var customTiles = L.tileLayer('/tiles/{z}/{x}/{y}.png', {
  maxZoom: 19, minZoom: __MIN_TILE_ZOOM__, maxNativeZoom: __MAX_TILE_ZOOM__,
  tms: false, opacity: 0.95, attribution: 'VNS Tiles'
}).addTo(map);
customTiles.bringToFront();

var truthMarker = null;
var estimateMarker = null;
var footprintLayer = null;
var estimatedFootprintLayer = null;
var cropLayer = null;
var errorLine = null;

function markerIcon(color) {
  return L.divIcon({
    className: '',
    html: '<div style="width:15px;height:15px;border-radius:50%;background:' + color +
      ';border:2px solid #071014;box-shadow:0 0 0 2px rgba(255,255,255,0.7);"></div>',
    iconSize: [19, 19],
    iconAnchor: [9, 9]
  });
}

function meters(value) {
  if (value === null || value === undefined || !isFinite(value)) return '-';
  return value >= 1000 ? (value / 1000).toFixed(2) + ' km' : value.toFixed(1) + ' m';
}

function coord(pos) {
  if (!pos) return '-';
  return pos.lat.toFixed(6) + ', ' + pos.lon.toFixed(6);
}

function cropSizeText(debug) {
  if (!debug || !debug.mosaic_crop_size || debug.mosaic_crop_size.length < 2) return '-';
  return Math.round(debug.mosaic_crop_size[0]) + ' x ' + Math.round(debug.mosaic_crop_size[1]) + ' px';
}

function metric(label, value) {
  return '<div class="metric">' + label + '<b>' + value + '</b></div>';
}

function setImage(id, b64, format) {
  var img = document.getElementById(id);
  if (!b64) {
    img.style.display = 'none';
    return;
  }
  img.src = 'data:image/' + (format || 'jpeg').toLowerCase() + ';base64,' + b64;
  img.style.display = 'block';
}

function updateMap(ev) {
  if (ev.footprint && ev.footprint.length) {
    var footprint = ev.footprint.map(function(p) { return [p.lat, p.lon]; });
    if (footprintLayer) map.removeLayer(footprintLayer);
    footprintLayer = L.polygon(footprint, {
      color: '#00e5ff',
      weight: 2,
      opacity: 1.0,
      fillColor: '#00e5ff',
      fillOpacity: 0.16,
      interactive: true
    }).addTo(map).bringToFront().bindTooltip('camera footprint');
  }

  if (ev.true_position) {
    var truth = [ev.true_position.lat, ev.true_position.lon];
    if (!truthMarker) truthMarker = L.marker(truth, {icon: markerIcon('#00e676')}).addTo(map).bindTooltip('truth');
    else truthMarker.setLatLng(truth);
  }

  if (ev.estimated_position) {
    var est = [ev.estimated_position.lat, ev.estimated_position.lon];
    if (!estimateMarker) estimateMarker = L.marker(est, {icon: markerIcon('#ff5252')}).addTo(map).bindTooltip('VBN estimate');
    else estimateMarker.setLatLng(est);
    if (ev.true_position) {
      if (errorLine) map.removeLayer(errorLine);
      errorLine = L.polyline([[ev.true_position.lat, ev.true_position.lon], est], {
        color: '#ff5252', weight: 2, dashArray: '5,5'
      }).addTo(map);
    }
  }

  if (ev.estimated_footprint && ev.estimated_footprint.length) {
    var estimatedFootprint = ev.estimated_footprint.map(function(p) { return [p.lat, p.lon]; });
    if (estimatedFootprintLayer) map.removeLayer(estimatedFootprintLayer);
    estimatedFootprintLayer = L.polygon(estimatedFootprint, {
      color: '#ff52aa',
      weight: 2,
      opacity: 0.95,
      fillColor: '#ff52aa',
      fillOpacity: 0.14,
      interactive: true
    }).addTo(map).bringToFront().bindTooltip('matched camera footprint');
  }

  var debug = ev.matcher_debug || {};
  var bounds = debug.mosaic_crop_bounds;
  if (bounds && bounds.polygon && bounds.polygon.length) {
    var poly = bounds.polygon.map(function(p) { return [p.lat, p.lon]; });
    if (cropLayer) map.removeLayer(cropLayer);
    cropLayer = L.polygon(poly, {
      color: '#ffd54f',
      weight: 2,
      opacity: 1.0,
      fillColor: '#ffd54f',
      fillOpacity: 0.18,
      interactive: true
    }).addTo(map).bringToBack().bindTooltip('search/compare area ' + cropSizeText(debug));
    if (footprintLayer) footprintLayer.bringToFront();
  }

  var fit = [];
  if (ev.true_position) fit.push([ev.true_position.lat, ev.true_position.lon]);
  if (ev.estimated_position) fit.push([ev.estimated_position.lat, ev.estimated_position.lon]);
  if (ev.footprint) ev.footprint.forEach(function(p) { fit.push([p.lat, p.lon]); });
  if (ev.estimated_footprint) ev.estimated_footprint.forEach(function(p) { fit.push([p.lat, p.lon]); });
  if (bounds && bounds.polygon) bounds.polygon.forEach(function(p) { fit.push([p.lat, p.lon]); });
  if (fit.length) map.fitBounds(fit, {padding: [40, 40], maxZoom: 17});
}

function updateInfo(state, ev) {
  var debug = ev.matcher_debug || {};
  document.getElementById('info').innerHTML =
    metric('Status', state.status || '-') +
    metric('Frame', (ev.frame_index + 1) + ' / ' + ev.total_frames + ' @ ' + ev.t_sec.toFixed(1) + 's') +
    metric('Camera sees', coord(ev.true_position)) +
    metric('Compared area', debug.mosaic_crop_bounds ? cropSizeText(debug) + ' shown in yellow' : '-') +
    metric('Truth', coord(ev.true_position)) +
    metric('VBN estimate', coord(ev.estimated_position)) +
    metric('Matched footprint', ev.estimated_footprint ? 'shown in pink' : '-') +
    metric('Error', meters(ev.error_m)) +
    metric('Matcher status', ev.matcher + ' / ' + ev.status) +
    metric('Matches', debug.n_matches === undefined ? '-' : debug.n_matches) +
    metric('Inliers', debug.n_inliers === undefined ? '-' : debug.n_inliers);
}

function update(state) {
  document.getElementById('status').textContent = state.status || 'idle';
  var ev = state.latest_event;
  if (!ev) return;
  document.getElementById('frame-label').textContent = '#' + (ev.frame_index + 1);
  setImage('camera-thumb-img', ev.camera_frame_b64, ev.camera_frame_format);
  document.getElementById('empty').style.display = ev.camera_frame_b64 ? 'none' : 'block';
  var debug = ev.matcher_debug || {};
  setImage('crop-thumb-img', debug.mosaic_crop_b64, debug.mosaic_crop_format);
  setImage('match-img', debug.match_viz_b64, debug.match_viz_format);
  document.getElementById('match-empty').style.display = debug.match_viz_b64 ? 'none' : 'block';
  document.getElementById('crop-label').textContent = debug.mosaic_crop_bounds ? cropSizeText(debug) : '-';
  updateMap(ev);
  updateInfo(state, ev);
}

function poll() {
  fetch('/api/test-flight/state')
    .then(function(r) { return r.json(); })
    .then(update)
    .catch(function(err) { document.getElementById('status').textContent = 'poll error: ' + err; });
}

function isTypingTarget(target) {
  if (!target) return false;
  var tag = (target.tagName || '').toLowerCase();
  return tag === 'input' || tag === 'textarea' || tag === 'select' || target.isContentEditable;
}

function togglePauseFromDetail() {
  var statusText = document.getElementById('status').textContent || '';
  var endpoint = statusText === 'paused' ? '/api/test-flight/resume' : '/api/test-flight/pause';
  fetch(endpoint, { method: 'POST' })
    .then(function(r) { return r.json().then(function(d) { return { ok: r.ok, data: d }; }); })
    .then(function(res) {
      if (!res.ok) return;
      poll();
    });
}

document.addEventListener('keydown', function(e) {
  if (e.code !== 'Space') return;
  if (isTypingTarget(e.target)) return;
  var statusText = document.getElementById('status').textContent || '';
  if (['running', 'paused'].indexOf(statusText) < 0) return;
  e.preventDefault();
  togglePauseFromDetail();
});

poll();
setInterval(poll, 500);
setTimeout(function() { map.invalidateSize(); }, 100);
</script>
</body>
</html>"""
    return (
        html
        .replace("__NAV__", _nav_bar_html("map"))
        .replace("__CENTER_LAT__", f"{defaults['center_lat']:.8f}")
        .replace("__CENTER_LON__", f"{defaults['center_lon']:.8f}")
        .replace("__MIN_TILE_ZOOM__", str(defaults["min_tile_zoom"]))
        .replace("__MAX_TILE_ZOOM__", str(defaults["max_tile_zoom"]))
    )


def make_backend_html() -> str:
    return ("""<!DOCTYPE html>
<html>
<head>
<title>Atlas Backend Monitor</title>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<style>
  * { box-sizing: border-box; }
  body {
    margin: 0; background: #070b10; color: #d7e3ea;
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 13px;
  }
  header {
    height: 48px; display: flex; align-items: center; justify-content: space-between;
    padding: 0 16px; border-bottom: 1px solid #16303d; background: #0b141b;
  }
  header h1 { margin: 0; font-size: 16px; color: #00e5ff; }
  header a { color: #8bc34a; text-decoration: none; }
  main {
    display: grid; grid-template-columns: 1.1fr 1fr; gap: 12px;
    padding: 12px; min-height: calc(100vh - 48px);
  }
  section {
    border: 1px solid #16303d; background: #0b1117; border-radius: 6px;
    min-height: 120px; overflow: hidden;
  }
  section h2 {
    margin: 0; padding: 9px 11px; font-size: 13px; color: #00e5ff;
    border-bottom: 1px solid #16303d; background: #0d1820;
  }
  .content { padding: 10px 11px; }
  .grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px; }
  .stat { color: #8ea0aa; margin: 4px 0; overflow-wrap: anywhere; }
  .stat b { color: #fff; }
  .module {
    display: grid; grid-template-columns: 150px 88px 1fr; gap: 8px;
    padding: 7px 0; border-bottom: 1px solid #142631;
  }
  .module:last-child { border-bottom: 0; }
  .pill {
    display: inline-block; width: fit-content; min-width: 70px; text-align: center;
    padding: 2px 7px; border-radius: 999px; border: 1px solid #344b57; color: #d7e3ea;
  }
  .ready, .running, .finished { border-color: #2e7d32; color: #8bc34a; }
  .starting, .initializing, .pending { border-color: #8a6d1b; color: #ffd54f; }
  .failed, .error { border-color: #8b2b2b; color: #ff6e6e; }
  .stopped, .stopping { border-color: #555; color: #bbb; }
  pre {
    margin: 0; padding: 10px 11px; white-space: pre-wrap; overflow-wrap: anywhere;
    color: #cfe1e8;
  }
  #logs {
    height: 520px; overflow-y: auto; background: #060a0e;
    font-size: 12px; line-height: 1.35;
  }
  .log {
    display: grid; grid-template-columns: 68px 60px minmax(90px, 145px) minmax(0, 1fr);
    gap: 8px; align-items: start;
    padding: 6px 8px; border-bottom: 1px solid #111d25;
    min-height: 28px;
  }
  .log span {
    min-width: 0; overflow-wrap: anywhere; word-break: break-word;
  }
  .log-message {
    white-space: pre-wrap;
  }
  .INFO { color: #8bc34a; }
  .WARNING { color: #ffd54f; }
  .ERROR, .CRITICAL { color: #ff6e6e; }
  @media (max-width: 900px) {
    main { grid-template-columns: 1fr; }
    .grid { grid-template-columns: 1fr; }
    .module { grid-template-columns: 1fr; }
    .log { grid-template-columns: 1fr; }
  }
</style>
</head>
<body>
__NAV__
<header>
  <h1>Atlas Backend Monitor</h1>
  <div><span id="refresh-state">refreshing</span></div>
</header>
<main>
  <div>
    <section>
      <h2>Runtime</h2>
      <div class="content grid" id="runtime"></div>
    </section>
    <section style="margin-top:12px;">
      <h2>Modules</h2>
      <div class="content" id="modules"></div>
    </section>
    <section style="margin-top:12px;">
      <h2>Latest Event</h2>
      <pre id="event">waiting</pre>
    </section>
  </div>
  <div>
    <section>
      <h2>Server / Data</h2>
      <div class="content grid" id="server"></div>
    </section>
    <section style="margin-top:12px;">
      <h2>Logs</h2>
      <div id="logs"></div>
    </section>
  </div>
</main>
<script>
function fmt(value) {
  if (value === null || value === undefined || value === '') return '-';
  if (typeof value === 'number') return Number.isInteger(value) ? String(value) : value.toFixed(2);
  if (Array.isArray(value)) return value.join(', ');
  return String(value);
}

function stat(label, value) {
  return '<div class="stat">' + label + ': <b>' + fmt(value) + '</b></div>';
}

function update(data) {
  var tf = data.test_flight || {};
  var metrics = tf.metrics || {};
  var atlas = data.atlas || {};
  var db = atlas.db || {};
  var server = data.server || {};

  document.getElementById('runtime').innerHTML =
    stat('Status', tf.status) +
    stat('Thread alive', tf.thread_alive) +
    stat('Frames', tf.event_count) +
    stat('Matcher', (tf.config || {}).matcher) +
    stat('Tile zoom', (tf.config || {}).tile_zoom === null ? 'config' : (tf.config || {}).tile_zoom) +
    stat('Mean error', metrics.mean_error_m === null ? '-' : metrics.mean_error_m + ' m') +
    stat('CEP90', metrics.cep90_m === null ? '-' : metrics.cep90_m + ' m') +
    stat('Valid frames', metrics.valid_frames) +
    stat('FPS', metrics.fps);

  document.getElementById('server').innerHTML =
    stat('PID', server.pid) +
    stat('Python', server.python) +
    stat('Threads', (server.threads || []).length) +
    stat('Platform', server.platform) +
    stat('Tile DB', db.path) +
    stat('Tiles', db.total_tiles) +
    stat('Zooms', db.zoom_levels || []) +
    stat('Regions', db.regions) +
    stat('Saved routes', atlas.routes);

  var modules = tf.modules || {};
  var moduleHtml = Object.keys(modules).sort().map(function(name) {
    var m = modules[name] || {};
    return '<div class="module"><b>' + name + '</b><span class="pill ' +
      (m.status || '') + '">' + fmt(m.status) + '</span><span>' + fmt(m.detail) + '</span></div>';
  }).join('');
  document.getElementById('modules').innerHTML = moduleHtml || '<div class="stat">No active modules yet.</div>';

  document.getElementById('event').textContent = JSON.stringify(tf.latest_event || {}, null, 2);

  var logHtml = (data.logs || []).map(function(row) {
    return '<div class="log"><span>' + row.time + '</span><span class="' + row.level + '">' +
      row.level + '</span><span>' + row.logger + '</span><span class="log-message">' +
      row.message + '</span></div>';
  }).join('');
  var logs = document.getElementById('logs');
  logs.innerHTML = logHtml || '<div class="content stat">No logs yet.</div>';
  logs.scrollTop = logs.scrollHeight;
}

function poll() {
  fetch('/api/backend/status')
    .then(function(r) { return r.json(); })
    .then(function(data) {
      update(data);
      document.getElementById('refresh-state').textContent = new Date().toLocaleTimeString();
    })
    .catch(function(err) {
      document.getElementById('refresh-state').textContent = 'error: ' + err;
    });
}

poll();
setInterval(poll, 1000);
</script>
</body>
</html>""").replace("__NAV__", _nav_bar_html("backend"))


def make_tests_html() -> str:
    """Atlas Test Dashboard: 'Run All Tests' page with per-module result cards."""
    return ("""<!DOCTYPE html>
<html>
<head>
<title>Atlas Test Dashboard</title>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<style>
  * { box-sizing: border-box; }
  body {
    margin: 0; background: #070b10; color: #d7e3ea;
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 13px;
  }
  header {
    height: 48px; display: flex; align-items: center; justify-content: space-between;
    padding: 0 16px; border-bottom: 1px solid #16303d; background: #0b141b;
  }
  header h1 { margin: 0; font-size: 16px; color: #00e5ff; }
  header a { color: #8bc34a; text-decoration: none; }
  main { padding: 12px; }
  .toolbar {
    display: flex; flex-wrap: wrap; align-items: center; gap: 10px;
    padding: 10px 12px; border: 1px solid #16303d; background: #0b1117;
    border-radius: 6px; margin-bottom: 12px;
  }
  button {
    font: inherit; cursor: pointer; padding: 7px 13px; border-radius: 5px;
    border: 1px solid #2e7d32; background: #0d1f12; color: #8bc34a;
  }
  button:hover { background: #123018; }
  button.secondary { border-color: #344b57; color: #d7e3ea; background: #0d1820; }
  button.secondary:hover { background: #122430; }
  button.danger { border-color: #8b2b2b; color: #ff6e6e; background: #1c0e0e; }
  button:disabled { opacity: 0.45; cursor: not-allowed; }
  .chip {
    display: inline-block; padding: 3px 9px; border-radius: 999px;
    border: 1px solid #344b57; color: #bbb; font-size: 12px;
  }
  .chip.ok { border-color: #2e7d32; color: #8bc34a; }
  .chip.no { border-color: #8a6d1b; color: #ffd54f; }
  .summary { margin-left: auto; color: #8ea0aa; }
  .summary b { color: #fff; }
  .summary .pass { color: #8bc34a; }
  .summary .fail { color: #ff6e6e; }
  .summary .skip { color: #ffd54f; }
  #progress-wrap { padding: 0 2px 12px 2px; }
  #phase { color: #8ea0aa; margin-bottom: 6px; }
  #phase b { color: #00e5ff; }
  .bar {
    height: 6px; border-radius: 3px; background: #102029; overflow: hidden;
    position: relative; display: none;
  }
  .bar.active { display: block; }
  .bar::after {
    content: ''; position: absolute; left: -40%; top: 0; height: 100%; width: 40%;
    background: linear-gradient(90deg, transparent, #00e5ff, transparent);
    animation: slide 1.1s linear infinite;
  }
  @keyframes slide { from { left: -40%; } to { left: 100%; } }
  #grid {
    display: grid; grid-template-columns: repeat(auto-fill, minmax(300px, 1fr));
    gap: 10px;
  }
  .card {
    border: 1px solid #16303d; border-left-width: 4px; background: #0b1117;
    border-radius: 6px; overflow: hidden;
  }
  .card.green { border-left-color: #2e7d32; }
  .card.red { border-left-color: #8b2b2b; }
  .card.yellow { border-left-color: #8a6d1b; }
  .card.gray { border-left-color: #555; }
  .card h3 {
    margin: 0; padding: 8px 11px; font-size: 13px; color: #d7e3ea;
    border-bottom: 1px solid #142631; background: #0d1820;
    display: flex; justify-content: space-between; align-items: center;
  }
  .dot {
    display: inline-block; width: 9px; height: 9px; border-radius: 50%;
    margin-right: 7px; vertical-align: middle;
  }
  .green .dot { background: #8bc34a; }
  .red .dot { background: #ff6e6e; }
  .yellow .dot { background: #ffd54f; }
  .gray .dot { background: #888; }
  .counts { font-size: 12px; color: #8ea0aa; }
  .counts .p { color: #8bc34a; }
  .counts .f { color: #ff6e6e; }
  .counts .s { color: #ffd54f; }
  .card .body { padding: 8px 11px; }
  .kv { color: #8ea0aa; margin: 2px 0; overflow-wrap: anywhere; }
  .kv b { color: #cfe1e8; }
  .values { display: flex; flex-wrap: wrap; gap: 5px; margin: 4px 0; }
  .vtag {
    background: #0d1f12; border: 1px solid #1d3a22; color: #a5d6a7;
    border-radius: 4px; padding: 2px 6px; font-size: 11px;
  }
  .trace {
    margin: 6px 0 0 0; padding: 7px 8px; background: #160a0a; color: #ffb4b4;
    border: 1px solid #3a1414; border-radius: 4px; white-space: pre-wrap;
    overflow-wrap: anywhere; font-size: 11px; max-height: 240px; overflow-y: auto;
  }
  .skipline { color: #ffd54f; font-size: 11px; margin: 3px 0; overflow-wrap: anywhere; }
  .fname { color: #ff8a8a; font-size: 11px; margin-top: 6px; }
  section.logs {
    margin-top: 14px; border: 1px solid #16303d; background: #0b1117; border-radius: 6px;
    overflow: hidden;
  }
  section.logs h2 {
    margin: 0; padding: 9px 11px; font-size: 13px; color: #00e5ff;
    border-bottom: 1px solid #16303d; background: #0d1820;
  }
  #logs {
    height: 280px; overflow-y: auto; background: #060a0e; padding: 8px 10px;
    font-size: 12px; line-height: 1.4; white-space: pre-wrap; overflow-wrap: anywhere;
  }
  .empty { color: #5a6b74; padding: 24px; text-align: center; }
  @media (max-width: 700px) {
    #grid { grid-template-columns: 1fr; }
    .summary { margin-left: 0; width: 100%; }
  }
</style>
</head>
<body>
__NAV__
<header>
  <h1>Atlas Test Dashboard</h1>
  <div><span id="refresh-state">idle</span></div>
</header>
<main>
  <div class="toolbar">
    <button id="btn-all" onclick="runTests('all')">Run All Tests</button>
    <button id="btn-fast" class="secondary" onclick="runTests('fast')">Run Fast</button>
    <button id="btn-sitl" class="secondary" onclick="runTests('sitl')">Run SITL only</button>
    <button id="btn-stop" class="danger" onclick="stopTests()" disabled>Stop</button>
    <span id="sitl-chip" class="chip">SITL: checking</span>
    <span class="summary" id="summary">no run yet</span>
  </div>

  <div id="progress-wrap">
    <div id="phase">Phase: <b>idle</b></div>
    <div id="bar" class="bar"></div>
  </div>

  <div id="grid"><div class="empty">No results yet. Click "Run All Tests" to start.</div></div>

  <section class="logs">
    <h2>Live log</h2>
    <div id="logs">waiting</div>
  </section>
</main>
<script>
var POLL_MS = 750;
var pollTimer = null;

function fmtVal(v) {
  if (v === true) return 'yes';
  if (v === false) return 'no';
  if (typeof v === 'number') return Number.isInteger(v) ? String(v) : v.toFixed(3);
  return String(v);
}

function esc(s) {
  return String(s === null || s === undefined ? '' : s)
    .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
}

function runTests(mode) {
  setButtons(true);
  fetch('/api/tests/run', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ mode: mode })
  }).then(function(r) { return r.json(); })
    .then(function(data) {
      if (data.error) { alert(data.error); setButtons(false); return; }
      document.getElementById('grid').innerHTML =
        '<div class="empty">Running ' + esc(mode) + ' suite&hellip;</div>';
      startPolling();
    })
    .catch(function(err) { alert('start failed: ' + err); setButtons(false); });
}

function stopTests() {
  fetch('/api/tests/stop', { method: 'POST' })
    .then(function() { poll(); });
}

function setButtons(running) {
  document.getElementById('btn-all').disabled = running;
  document.getElementById('btn-fast').disabled = running;
  document.getElementById('btn-sitl').disabled = running;
  document.getElementById('btn-stop').disabled = !running;
}

function startPolling() {
  if (pollTimer) clearInterval(pollTimer);
  poll();
  pollTimer = setInterval(poll, POLL_MS);
}

function renderCard(card) {
  var color = card.color || 'gray';
  var counts = '<span class="counts">' +
    '<span class="p">' + card.passed + ' pass</span> &middot; ' +
    '<span class="f">' + card.failed + ' fail</span> &middot; ' +
    '<span class="s">' + card.skipped + ' skip</span></span>';
  var html = '<div class="card ' + color + '"><h3><span><span class="dot"></span>' +
    esc(card.module) + '</span>' + counts + '</h3><div class="body">';

  var vkeys = Object.keys(card.values || {});
  if (vkeys.length) {
    html += '<div class="values">';
    vkeys.forEach(function(k) {
      html += '<span class="vtag">' + esc(k) + ' = ' + esc(fmtVal(card.values[k])) + '</span>';
    });
    html += '</div>';
  }

  (card.failures || []).forEach(function(f) {
    html += '<div class="fname">' + esc(f.test) + '</div>';
    if (f.message) html += '<div class="kv"><b>' + esc(f.message) + '</b></div>';
    if (f.traceback) html += '<pre class="trace">' + esc(f.traceback) + '</pre>';
  });

  (card.skips || []).forEach(function(s) {
    html += '<div class="skipline">SKIP ' + esc(s.test) +
      (s.reason ? ' &mdash; ' + esc(s.reason) : '') + '</div>';
  });

  if (!vkeys.length && !(card.failures || []).length && !(card.skips || []).length) {
    html += '<div class="kv">' + (card.passed ? 'all passing' : 'no detail') + '</div>';
  }

  html += '</div></div>';
  return html;
}

function update(data) {
  var s = data.summary || {};
  document.getElementById('summary').innerHTML =
    'status <b>' + esc(data.status) + '</b> &middot; ' +
    '<span class="pass">' + (s.passed || 0) + ' passed</span> &middot; ' +
    '<span class="fail">' + (s.failed || 0) + ' failed</span> &middot; ' +
    '<span class="skip">' + (s.skipped || 0) + ' skipped</span> &middot; ' +
    (s.elapsed || 0) + 's';

  document.getElementById('phase').innerHTML = 'Phase: <b>' + esc(data.phase || '-') + '</b>' +
    (data.error ? ' &middot; <span style="color:#ff6e6e">' + esc(data.error) + '</span>' : '');

  var running = data.status === 'running';
  var bar = document.getElementById('bar');
  if (running) bar.classList.add('active'); else bar.classList.remove('active');
  setButtons(running);

  var grid = document.getElementById('grid');
  var modules = data.modules || [];
  if (modules.length) {
    grid.innerHTML = modules.map(renderCard).join('');
  } else if (!running) {
    grid.innerHTML = '<div class="empty">No results yet. Click "Run All Tests" to start.</div>';
  }

  var logs = document.getElementById('logs');
  logs.textContent = (data.logs || []).join('\\n') || 'waiting';
  logs.scrollTop = logs.scrollHeight;

  if (!running && pollTimer) {
    clearInterval(pollTimer);
    pollTimer = null;
  }
  document.getElementById('refresh-state').textContent = new Date().toLocaleTimeString();
}

function poll() {
  fetch('/api/tests/progress')
    .then(function(r) { return r.json(); })
    .then(update)
    .catch(function(err) {
      document.getElementById('refresh-state').textContent = 'error: ' + err;
    });
}

function loadSitl() {
  fetch('/api/tests/sitl-status')
    .then(function(r) { return r.json(); })
    .then(function(d) {
      var chip = document.getElementById('sitl-chip');
      chip.textContent = 'SITL: ' + (d.available ? 'available' : 'unavailable');
      chip.title = d.reason || '';
      chip.className = 'chip ' + (d.available ? 'ok' : 'no');
      document.getElementById('btn-sitl').disabled = !d.available;
    })
    .catch(function() {});
}

loadSitl();
poll();
// If a run is already in flight when the page loads, keep polling live.
fetch('/api/tests/progress').then(function(r){return r.json();}).then(function(d){
  if (d.status === 'running') startPolling();
});
</script>
</body>
</html>""").replace("__NAV__", _nav_bar_html("tests"))


def make_dataset_html(db_path: str) -> str:
    """Dataset page: download new tiles, inspect coverage, remove tiles.

    Owns the data/map controls that used to live on the Map page (#info,
    #download-panel, #download-progress, #download-status, #regions) plus a
    destructive tile-removal control guarded by an explicit selection + confirm.
    """
    by_zoom = get_tile_bounds(db_path)
    if not by_zoom:
        center_lat, center_lon, total = 20, 0, 0
        regions = []
        min_tile_zoom, max_tile_zoom = 1, 19
    else:
        all_lats, all_lons = [], []
        for info in by_zoom.values():
            all_lats.extend([info["lat_min"], info["lat_max"]])
            all_lons.extend([info["lon_min"], info["lon_max"]])
        center_lat = sum(all_lats) / len(all_lats)
        center_lon = sum(all_lons) / len(all_lons)
        total = sum(len(info["tiles"]) for info in by_zoom.values())
        regions = cluster_regions(by_zoom)
        min_tile_zoom = min(by_zoom.keys())
        max_tile_zoom = max(by_zoom.keys())

    return f"""<!DOCTYPE html>
<html>
<head>
<title>VNS Dataset — {total:,} tiles</title>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" />
<link rel="stylesheet" href="https://unpkg.com/leaflet-draw@1.0.4/dist/leaflet.draw.css" />
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<script src="https://unpkg.com/leaflet-draw@1.0.4/dist/leaflet.draw.js"></script>
<style>
  /* Single source of truth for the fixed nav-bar height (34px strip + 1px
     border). Every map/overlay/Leaflet-control top offset is derived from this
     so nothing can sit under the bar. */
  :root {{ --nav-h: 35px; }}
  body {{ margin: 0; padding: 0; font-family: monospace; }}
  #map {{ position: absolute; top: var(--nav-h); left: 0; right: 0; bottom: 0; }}

  .panel {{
    position: absolute; z-index: 1000;
    background: rgba(0,0,0,0.88); color: #ddd; padding: 12px 16px;
    border-radius: 8px; font-size: 12px; border: 1px solid #555;
  }}

  /* Leaflet zoom (+/-) + layers controls sit at #map's top edge; nudge them
     down a touch so they never touch the nav border. */
  .leaflet-top {{ margin-top: 8px; }}

  #info {{ top: calc(var(--nav-h) + 54px); right: 10px; max-width: 280px; }}
  #info h3 {{ margin: 0 0 8px 0; color: #0f0; font-size: 15px; }}
  #info .stat {{ color: #aaa; margin: 2px 0; }}
  #info .stat b {{ color: #fff; }}
  #info a {{ color: #00e5ff; text-decoration: none; }}

  #regions {{ bottom: 10px; left: 10px; max-height: 200px; overflow-y: auto; }}
  #regions button {{
    display: block; width: 100%; text-align: left; margin: 2px 0;
    background: #222; color: #0f0; border: 1px solid #444;
    padding: 4px 8px; cursor: pointer; font-family: monospace; font-size: 11px;
    border-radius: 3px;
  }}
  #regions button:hover {{ background: #333; border-color: #0f0; }}

  #download-panel {{
    top: calc(var(--nav-h) + 44px); left: 50%; transform: translateX(-50%);
    display: none; text-align: center; min-width: 400px;
    border-color: #f80;
  }}
  #download-panel h3 {{ margin: 0 0 10px 0; color: #f80; }}
  #download-panel .row {{ margin: 4px 0; text-align: left; }}
  #download-panel label {{ color: #aaa; display: inline-block; width: 100px; }}
  #download-panel select, #download-panel input {{
    background: #222; color: #fff; border: 1px solid #555;
    padding: 3px 6px; font-family: monospace; border-radius: 3px;
  }}
  #download-panel .btn {{
    margin: 8px 4px 0; padding: 6px 20px; border: none; border-radius: 4px;
    cursor: pointer; font-family: monospace; font-size: 13px; font-weight: bold;
  }}
  .btn-download {{ background: #0a0; color: #000; }}
  .btn-download:hover {{ background: #0c0; }}
  .btn-cancel {{ background: #555; color: #fff; }}
  .btn-cancel:hover {{ background: #777; }}
  .btn-download:disabled {{ background: #333; color: #666; cursor: not-allowed; }}
  .btn-remove {{ background: #b53a3a; color: #fff; }}
  .btn-remove:hover {{ background: #d04545; }}
  .btn-remove:disabled {{ background: #333; color: #666; cursor: not-allowed; }}

  #download-status {{
    position: absolute; bottom: 10px; right: 10px; z-index: 1000;
    display: none;
  }}
  #download-status .item {{
    background: rgba(0,0,0,0.88); color: #0f0; padding: 8px 14px;
    border-radius: 6px; margin-top: 4px; border: 1px solid #0a0;
    font-family: monospace; font-size: 12px;
  }}
  #download-status .item.error {{ border-color: #f00; color: #f44; }}
  #download-status .item.done {{ border-color: #0f0; }}
  #download-progress {{
    position: absolute; bottom: 10px; right: 10px; z-index: 1100;
    display: none; background: rgba(0,0,0,0.92); color: #0f0;
    padding: 12px 16px; border-radius: 8px; border: 1px solid #0a0;
    font-family: monospace; font-size: 12px; min-width: 250px;
    box-shadow: 0 2px 12px rgba(0,0,0,0.5);
  }}
  #download-progress .dp-title {{ margin-bottom: 8px; font-size: 13px; }}
  #download-progress .dp-bar {{
    background: #0a2a0a; height: 16px; border-radius: 8px;
    overflow: hidden; border: 1px solid #0a0;
  }}
  #download-progress .dp-fill {{
    background: linear-gradient(90deg, #0a0, #0f8);
    height: 100%; width: 0%; transition: width 0.3s ease;
  }}
  #download-progress .dp-stats {{ margin-top: 6px; color: #9f9; }}
  #download-progress.error {{ border-color: #f33; color: #f66; }}
  #download-progress .btn {{ margin-top: 10px; }}
  .leaflet-draw.leaflet-control {{ margin-top: 8px; }}
  .spinner {{ display: inline-block; animation: spin 1s linear infinite; }}
  @keyframes spin {{ to {{ transform: rotate(360deg); }} }}

  /* Shifted right of the top-left Leaflet zoom (+/-) control so the
     'Remove selected tiles' button no longer sits on the zoom-out (-). */
  #remove-panel {{
    top: calc(var(--nav-h) + 44px); left: 52px; width: 300px; border-color: #b53a3a;
  }}
  #remove-panel h3 {{ margin: 0 0 8px 0; color: #ff6f6f; font-size: 15px; }}
  #remove-panel .row {{ margin: 5px 0; }}
  #remove-panel label {{ color: #aaa; display: inline-block; width: 92px; }}
  #remove-panel select, #remove-panel input {{
    background: #222; color: #fff; border: 1px solid #555;
    padding: 3px 6px; font-family: monospace; border-radius: 3px;
  }}
  #remove-panel .warn {{ color: #ffb37a; margin: 6px 0; }}
  #remove-panel #remove-target {{ color: #fff; word-break: break-word; }}
  #remove-status {{ color: #aaa; min-height: 14px; margin-top: 6px; }}
</style>
</head>
<body>
<div style="position:fixed;top:0;left:0;right:0;z-index:1300;">{_nav_bar_html("dataset")}</div>
<div id="map"></div>

<div id="info" class="panel">
  <h3>Tile Dataset</h3>
  <div class="stat">Total tiles: <b id="total-count">{total:,}</b></div>
  <div class="stat">Zoom levels: <b>{', '.join(str(z) for z in sorted(by_zoom.keys())) if by_zoom else 'none'}</b></div>
  <div class="stat">Regions: <b id="region-count">{len(regions)}</b></div>
  <div class="stat" style="margin-top:8px; color:#f80;">
    Draw a rectangle on the map to<br>download new tiles for that area.
  </div>
</div>

<div id="download-panel" class="panel">
  <h3>Download Tiles</h3>
  <div class="row"><label>Bounds:</label> <span id="dl-bounds"></span></div>
  <div class="row"><label>Distance:</label> <span id="dl-distance"></span></div>
  <div class="row">
    <label>Zoom:</label>
    <select id="dl-zoom">
      <option value="8">8 (~480 m/px, overview)</option>
      <option value="9">9 (~240 m/px)</option>
      <option value="10">10 (~120 m/px)</option>
      <option value="11">11 (~60 m/px)</option>
      <option value="12">12 (~30 m/px)</option>
      <option value="13">13 (~15 m/px)</option>
      <option value="14" selected>14 (~7.5 m/px)</option>
      <option value="15">15 (~3.7 m/px)</option>
      <option value="16">16 (~1.9 m/px)</option>
      <option value="17">17 (~0.9 m/px)</option>
    </select>
  </div>
  <div class="row"><label>Est. tiles:</label> <b id="dl-tile-count">-</b></div>
  <div class="row"><label>Est. size:</label> <span id="dl-size">-</span></div>
  <div class="row"><label>Est. time:</label> <span id="dl-time">-</span></div>
  <div>
    <button class="btn btn-download" id="dl-go" onclick="startDownload()">Download</button>
    <button class="btn btn-cancel" onclick="cancelSelection()">Cancel</button>
  </div>
</div>

<div id="download-status"></div>

<div id="download-progress">
  <div class="dp-title"><span class="spinner" id="dp-spinner">&#9881;</span> <span id="dp-label">Downloading…</span></div>
  <div class="dp-bar"><div class="dp-fill" id="dp-fill"></div></div>
  <div class="dp-stats" id="dp-stats">0 / 0</div>
  <button class="btn" id="dp-close" onclick="closeProgress()" style="display:none;">Close</button>
</div>

<div id="remove-panel" class="panel">
  <h3>Remove Tiles (kaldır)</h3>
  <div class="warn">Deletes downloaded tiles for ONE zoom inside ONE drawn rectangle. Destructive — needs a selection + confirm.</div>
  <div class="row">
    <label>Zoom</label>
    <select id="rm-zoom"></select>
  </div>
  <div class="row">Selection: <span id="remove-target">draw a rectangle first</span></div>
  <button class="btn btn-remove" id="rm-go" onclick="removeTiles()" disabled>Remove selected tiles</button>
  <div id="remove-status"></div>
</div>

<div id="regions" class="panel">
  <b>Regions:</b>
</div>

<script>
var map = L.map('map').setView([{center_lat}, {center_lon}], 3);

var osm = L.tileLayer('https://{{s}}.tile.openstreetmap.org/{{z}}/{{x}}/{{y}}.png', {{
  maxZoom: 19, attribution: '&copy; OSM'
}});
var esriSat = L.tileLayer(
  'https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{{z}}/{{y}}/{{x}}',
  {{ maxZoom: 19, attribution: 'Tiles &copy; Esri World Imagery' }}
);
var customTiles = L.tileLayer('/tiles/{{z}}/{{x}}/{{y}}.png', {{
  maxZoom: 19, minZoom: {min_tile_zoom}, maxNativeZoom: {max_tile_zoom},
  tms: false, opacity: 1.0, attribution: 'VNS Tiles'
}});

esriSat.addTo(map);
customTiles.addTo(map);
customTiles.bringToFront();

L.control.layers(
  {{ "Satellite (Esri)": esriSat, "Map (OSM)": osm }},
  {{ "Downloaded tiles": customTiles }},
  {{ collapsed: true, position: 'topright' }}
).addTo(map);
map.on('baselayerchange', function() {{
  if (map.hasLayer(customTiles)) customTiles.bringToFront();
}});

var drawnItems = new L.FeatureGroup();
map.addLayer(drawnItems);
var drawControl = new L.Control.Draw({{
  draw: {{
    rectangle: {{ shapeOptions: {{ color: '#f80', weight: 2, fillOpacity: 0.1 }} }},
    polyline: false, polygon: false, circle: false, marker: false, circlemarker: false
  }},
  edit: {{ featureGroup: drawnItems }}
}});
map.addControl(drawControl);

var selectedBounds = null;

map.on(L.Draw.Event.CREATED, function(e) {{
  if (e.layerType === 'rectangle') {{
    drawnItems.clearLayers();
    drawnItems.addLayer(e.layer);
    selectedBounds = e.layer.getBounds();
    showDownloadPanel(selectedBounds);
    updateRemoveTarget();
  }}
}});

function showDownloadPanel(bounds) {{
  var panel = document.getElementById('download-panel');
  var sw = bounds.getSouthWest();
  var ne = bounds.getNorthEast();
  document.getElementById('dl-bounds').textContent =
    sw.lat.toFixed(3) + ', ' + sw.lng.toFixed(3) + '  to  ' +
    ne.lat.toFixed(3) + ', ' + ne.lng.toFixed(3);
  var distLat = (ne.lat - sw.lat) * 111;
  var distLon = (ne.lng - sw.lng) * 111 * Math.cos((sw.lat + ne.lat) / 2 * Math.PI / 180);
  var maxDist = Math.max(distLat, distLon);
  document.getElementById('dl-distance').textContent = maxDist.toFixed(0) + ' km';
  updateTileEstimate();
  panel.style.display = 'block';
}}

document.getElementById('dl-zoom').addEventListener('change', updateTileEstimate);

function updateTileEstimate() {{
  if (!selectedBounds) return;
  var zoom = parseInt(document.getElementById('dl-zoom').value);
  var sw = selectedBounds.getSouthWest();
  var ne = selectedBounds.getNorthEast();
  var n = Math.pow(2, zoom);
  var x1 = Math.floor((sw.lng + 180) / 360 * n);
  var x2 = Math.floor((ne.lng + 180) / 360 * n);
  var y1 = Math.floor((1 - Math.log(Math.tan(ne.lat * Math.PI/180) + 1/Math.cos(ne.lat * Math.PI/180)) / Math.PI) / 2 * n);
  var y2 = Math.floor((1 - Math.log(Math.tan(sw.lat * Math.PI/180) + 1/Math.cos(sw.lat * Math.PI/180)) / Math.PI) / 2 * n);
  var count = (Math.abs(x2 - x1) + 1) * (Math.abs(y2 - y1) + 1);
  document.getElementById('dl-tile-count').textContent = count.toLocaleString();
  var sizeBytes = count * 30 * 1024;
  var sizeStr = sizeBytes < 1024*1024 ? (sizeBytes/1024).toFixed(0) + ' KB' :
                sizeBytes < 1024*1024*1024 ? (sizeBytes/1024/1024).toFixed(1) + ' MB' :
                (sizeBytes/1024/1024/1024).toFixed(2) + ' GB';
  document.getElementById('dl-size').textContent = '~' + sizeStr;
  var timeSec = count * 0.1;
  var timeStr = timeSec < 60 ? timeSec.toFixed(0) + 's' :
                timeSec < 3600 ? (timeSec/60).toFixed(1) + ' min' :
                (timeSec/3600).toFixed(1) + ' hr';
  document.getElementById('dl-time').textContent = '~' + timeStr;
  var btn = document.getElementById('dl-go');
  if (count > 50000) {{
    btn.disabled = true;
    btn.textContent = 'Too many tiles (max 50K)';
  }} else {{
    btn.disabled = false;
    btn.textContent = 'Download ' + count.toLocaleString() + ' tiles';
  }}
}}

function cancelSelection() {{
  document.getElementById('download-panel').style.display = 'none';
  drawnItems.clearLayers();
  selectedBounds = null;
  updateRemoveTarget();
}}

var dlPollTimer = null;

function closeProgress() {{
  var box = document.getElementById('download-progress');
  box.style.display = 'none';
  box.className = '';
}}

function pollDownloadProgress() {{
  fetch('/api/download/progress')
    .then(function(r) {{ return r.json(); }})
    .then(function(s) {{
      var box = document.getElementById('download-progress');
      var fill = document.getElementById('dp-fill');
      var stats = document.getElementById('dp-stats');
      var label = document.getElementById('dp-label');
      var pct = s.total > 0 ? Math.floor(100 * s.done / s.total) : 0;
      fill.style.width = pct + '%';
      stats.textContent = s.done.toLocaleString() + ' / ' + s.total.toLocaleString() +
        ' tiles (' + pct + '%)';
      if (s.finished) {{
        if (dlPollTimer) {{ clearInterval(dlPollTimer); dlPollTimer = null; }}
        document.getElementById('dp-spinner').style.display = 'none';
        document.getElementById('dp-close').style.display = 'inline-block';
        if (s.error) {{
          box.className = 'error';
          label.textContent = 'Error: ' + s.error;
        }} else {{
          fill.style.width = '100%';
          label.textContent = 'Download complete';
          stats.textContent = s.downloaded.toLocaleString() + ' new tiles  •  ' +
            s.total_in_db.toLocaleString() + ' total in DB  •  ' + s.elapsed.toFixed(1) + 's';
          customTiles.setUrl('/tiles/{{z}}/{{x}}/{{y}}.png?' + Date.now());
          document.getElementById('total-count').textContent = s.total_in_db.toLocaleString();
          refreshRemoveZoomOptions();
        }}
      }}
    }})
    .catch(function(err) {{
      var stats = document.getElementById('dp-stats');
      if (stats) stats.textContent = 'Polling error: ' + err;
    }});
}}

function startDownload() {{
  if (!selectedBounds) return;
  var sw = selectedBounds.getSouthWest();
  var ne = selectedBounds.getNorthEast();
  var zoom = parseInt(document.getElementById('dl-zoom').value);
  var params = new URLSearchParams({{
    lat_min: sw.lat, lat_max: ne.lat, lon_min: sw.lng, lon_max: ne.lng, zoom: zoom
  }});
  document.getElementById('download-panel').style.display = 'none';
  var box = document.getElementById('download-progress');
  box.className = '';
  box.style.display = 'block';
  document.getElementById('dp-spinner').style.display = 'inline-block';
  document.getElementById('dp-close').style.display = 'none';
  document.getElementById('dp-label').textContent = 'Downloading z' + zoom + ' …';
  document.getElementById('dp-fill').style.width = '0%';
  document.getElementById('dp-stats').textContent = 'Starting…';
  fetch('/api/download?' + params.toString())
    .then(function(r) {{ return r.json().then(function(d) {{ return {{ok: r.ok, data: d}}; }}); }})
    .then(function(res) {{
      if (!res.ok || res.data.error) {{
        box.className = 'error';
        document.getElementById('dp-spinner').style.display = 'none';
        document.getElementById('dp-close').style.display = 'inline-block';
        document.getElementById('dp-label').textContent =
          'Error: ' + (res.data.error || 'start failed');
        return;
      }}
      if (dlPollTimer) clearInterval(dlPollTimer);
      dlPollTimer = setInterval(pollDownloadProgress, 600);
      pollDownloadProgress();
    }})
    .catch(function(err) {{
      box.className = 'error';
      document.getElementById('dp-spinner').style.display = 'none';
      document.getElementById('dp-close').style.display = 'inline-block';
      document.getElementById('dp-label').textContent = 'Network error: ' + err;
    }});
}}

// ---- Tile removal (kaldır): explicit zoom + drawn rect + confirm ----
function refreshRemoveZoomOptions() {{
  var select = document.getElementById('rm-zoom');
  if (!select) return;
  var previous = select.value;
  fetch('/api/tile-zooms')
    .then(function(r) {{ return r.json(); }})
    .then(function(data) {{
      var zooms = data.zooms || [];
      select.innerHTML = '';
      if (!zooms.length) {{
        var empty = document.createElement('option');
        empty.value = '';
        empty.textContent = 'No downloaded tiles';
        select.appendChild(empty);
      }} else {{
        zooms.forEach(function(item) {{
          var option = document.createElement('option');
          option.value = String(item.zoom);
          option.textContent = 'z' + item.zoom + ' (' + item.count.toLocaleString() + ' tiles)';
          select.appendChild(option);
        }});
        var values = zooms.map(function(item) {{ return String(item.zoom); }});
        if (previous && values.indexOf(previous) >= 0) select.value = previous;
      }}
      updateRemoveTarget();
    }});
}}

function updateRemoveTarget() {{
  var target = document.getElementById('remove-target');
  var btn = document.getElementById('rm-go');
  if (!selectedBounds) {{
    target.textContent = 'draw a rectangle first';
    btn.disabled = true;
    return;
  }}
  var sw = selectedBounds.getSouthWest();
  var ne = selectedBounds.getNorthEast();
  target.textContent = sw.lat.toFixed(3) + ', ' + sw.lng.toFixed(3) + ' to ' +
    ne.lat.toFixed(3) + ', ' + ne.lng.toFixed(3);
  btn.disabled = false;
}}

function removeTiles() {{
  if (!selectedBounds) {{ alert('Draw a rectangle to select tiles to remove.'); return; }}
  var zoom = document.getElementById('rm-zoom').value;
  if (!zoom) {{ alert('Select a zoom level to remove.'); return; }}
  var sw = selectedBounds.getSouthWest();
  var ne = selectedBounds.getNorthEast();
  if (!confirm('Permanently delete z' + zoom + ' tiles inside the drawn rectangle from the local DB? This cannot be undone.')) return;
  var status = document.getElementById('remove-status');
  status.textContent = 'removing…';
  fetch('/api/tiles/remove', {{
    method: 'POST',
    headers: {{ 'Content-Type': 'application/json' }},
    body: JSON.stringify({{
      confirm: true, zoom: Number(zoom),
      lat_min: sw.lat, lat_max: ne.lat, lon_min: sw.lng, lon_max: ne.lng
    }})
  }})
    .then(function(r) {{ return r.json().then(function(d) {{ return {{ ok: r.ok, data: d }}; }}); }})
    .then(function(res) {{
      if (!res.ok || res.data.error) {{
        status.textContent = 'error: ' + (res.data.error || 'remove failed');
        return;
      }}
      status.textContent = 'removed ' + res.data.removed_tiles + ' tiles (' +
        res.data.removed_files + ' files) — ' + res.data.total_in_db + ' left in DB';
      document.getElementById('total-count').textContent = Number(res.data.total_in_db).toLocaleString();
      customTiles.setUrl('/tiles/{{z}}/{{x}}/{{y}}.png?' + Date.now());
      refreshRemoveZoomOptions();
    }})
    .catch(function(err) {{ status.textContent = 'error: ' + err; }});
}}

// ---- Coverage regions ----
var regions = {json.dumps(regions)};
var regionsDiv = document.getElementById('regions');

function boxesOverlap(a, b) {{
  var pad = 0.02;
  return !(a.lat_max + pad < b.lat_min || b.lat_max + pad < a.lat_min ||
           a.lon_max + pad < b.lon_min || b.lon_max + pad < a.lon_min);
}}

var footprints = regions.map(function(r) {{
  return {{
    lat_min: r.lat_min, lat_max: r.lat_max,
    lon_min: r.lon_min, lon_max: r.lon_max,
    zooms: [r.zoom], tiles: r.count, center: r.center.slice()
  }};
}});

var mergedSomething = true;
while (mergedSomething) {{
  mergedSomething = false;
  for (var i = 0; i < footprints.length && !mergedSomething; i++) {{
    for (var j = i + 1; j < footprints.length; j++) {{
      if (boxesOverlap(footprints[i], footprints[j])) {{
        var a = footprints[i], b = footprints[j];
        a.lat_min = Math.min(a.lat_min, b.lat_min);
        a.lat_max = Math.max(a.lat_max, b.lat_max);
        a.lon_min = Math.min(a.lon_min, b.lon_min);
        a.lon_max = Math.max(a.lon_max, b.lon_max);
        a.tiles += b.tiles;
        b.zooms.forEach(function(z) {{ if (a.zooms.indexOf(z) < 0) a.zooms.push(z); }});
        a.center = [(a.lat_min + a.lat_max) / 2, (a.lon_min + a.lon_max) / 2];
        footprints.splice(j, 1);
        mergedSomething = true;
        break;
      }}
    }}
  }}
}}

function zoomLabel(zooms) {{
  zooms.sort(function(x, y) {{ return x - y; }});
  if (zooms.length === 1) return 'z' + zooms[0];
  var contiguous = true;
  for (var k = 1; k < zooms.length; k++) {{
    if (zooms[k] !== zooms[k - 1] + 1) {{ contiguous = false; break; }}
  }}
  return contiguous ? ('z' + zooms[0] + '-' + zooms[zooms.length - 1])
                    : ('z' + zooms.join(', z'));
}}

footprints.forEach(function(f) {{
  var bounds = [[f.lat_min - 0.01, f.lon_min - 0.01],
                [f.lat_max + 0.01, f.lon_max + 0.01]];
  L.rectangle(bounds, {{
    color: '#ff5252', weight: 2, opacity: 0.9,
    fillColor: '#ff5252', fillOpacity: 0.06, dashArray: '6,4'
  }}).addTo(map);
  var distKm = Math.round(Math.max(
    (f.lat_max - f.lat_min) * 111,
    (f.lon_max - f.lon_min) * 111 * Math.cos(f.center[0] * Math.PI / 180)
  ));
  var btn = document.createElement('button');
  btn.textContent = zoomLabel(f.zooms) + ' | ' + f.tiles.toLocaleString() + ' tiles | ~'
    + distKm + 'km | ' + f.center[0].toFixed(1) + ', ' + f.center[1].toFixed(1);
  btn.onclick = function() {{ map.fitBounds(bounds, {{padding: [50, 50]}}); }};
  regionsDiv.appendChild(btn);
}});

var regionCountEl = document.getElementById('region-count');
if (regionCountEl) regionCountEl.textContent = footprints.length;

if (regions.length > 0) {{
  var allBounds = [];
  regions.forEach(function(r) {{
    allBounds.push([r.lat_min, r.lon_min]);
    allBounds.push([r.lat_max, r.lon_max]);
  }});
  map.fitBounds(allBounds, {{padding: [50, 50]}});
}}

refreshRemoveZoomOptions();
</script>
</body>
</html>"""


def make_replay_html(db_path: str) -> str:
    """Replay page: scrub recorded flights READ-ONLY (no matcher, no sim).

    Loads a recording's JSONL via /api/replay/*, drives the SAME render
    functions used live (camera + map footprints/candidates, FAISS table,
    LightGlue verify table) over the stored event array, and adds the three
    chosen panels: Fusion State Inspector, Schedule Timeline strip, A-B Compare.
    """
    defaults = _map_defaults(db_path)
    html = REPLAY_HTML_TEMPLATE
    return (
        html
        .replace("__NAV__", _nav_bar_html("replay"))
        .replace("__CENTER_LAT__", f"{defaults['center_lat']:.8f}")
        .replace("__CENTER_LON__", f"{defaults['center_lon']:.8f}")
        .replace("__MIN_TILE_ZOOM__", str(defaults["min_tile_zoom"]))
        .replace("__MAX_TILE_ZOOM__", str(defaults["max_tile_zoom"]))
    )


REPLAY_HTML_TEMPLATE = r"""<!DOCTYPE html>
<html>
<head>
<title>Atlas Replay</title>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" />
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>
  * { box-sizing: border-box; }
  body {
    margin: 0; background: #060a0d; color: #d7e3ea;
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 13px;
  }
  #wrap { display: grid; grid-template-columns: 340px 1fr; height: calc(100vh - 34px); min-height: 0; }
  #side {
    border-right: 1px solid #16303d; background: #0b1117; overflow-y: auto;
    padding: 10px; min-height: 0;
  }
  #main { position: relative; min-width: 0; min-height: 0; display: grid;
    grid-template-rows: minmax(0, 1fr) auto; }
  #map { min-height: 0; }
  h3 { color: #00e5ff; font-size: 14px; margin: 0 0 8px; }
  h4 { color: #8bc34a; font-size: 12px; margin: 12px 0 4px; }
  .rec {
    border: 1px solid #16303d; border-radius: 5px; padding: 7px 9px; margin: 6px 0;
    background: #0d1820; cursor: pointer;
  }
  .rec:hover { border-color: #00e5ff; }
  .rec.active { border-color: #00e5ff; background: #0e2530; }
  .rec .t { color: #cfe1e8; font-weight: bold; }
  .rec .m { color: #8ea0aa; font-size: 11px; margin-top: 2px; }
  .rec .cep { color: #ffd54f; }
  button {
    font: inherit; cursor: pointer; padding: 5px 11px; border-radius: 4px;
    border: 1px solid #344b57; background: #0d1820; color: #d7e3ea;
  }
  button:hover { background: #122430; }
  button.primary { border-color: #00bcd4; color: #001417; background: #00bcd4; }
  button:disabled { opacity: 0.4; cursor: not-allowed; }
  select { font: inherit; background: #222; color: #fff; border: 1px solid #555; border-radius: 3px; padding: 3px 6px; }
  .metric { color: #8ea0aa; margin: 3px 0; }
  .metric b { color: #fff; }
  .panelbox { border: 1px solid #16303d; border-radius: 5px; padding: 8px 10px; margin: 8px 0; background: #0b1117; }
  .panelbox.fusion { border-color: #00e5ff; }
  .panelbox.compare { border-color: #ff52aa; }
  #transport {
    border-top: 1px solid #16303d; background: #0b141b; padding: 8px 10px;
  }
  #transport .controls { display: flex; flex-wrap: wrap; align-items: center; gap: 6px; margin-bottom: 6px; }
  #frame-label { color: #00e5ff; margin-left: auto; }
  #schedule-strip { width: 100%; height: 14px; display: block; background: #10141c; border-radius: 3px; }
  #replay-error-canvas { width: 100%; height: 90px; display: block; background: #10141c; border-radius: 3px; margin-top: 3px; }
  #scrubber { width: 100%; margin: 6px 0 0; }
  .overlay-panel {
    position: absolute; z-index: 600; background: rgba(5,8,11,0.92);
    border: 1px solid #16303d; border-radius: 6px; padding: 8px 10px; font-size: 12px;
    max-width: 280px;
  }
  #camera-panel { left: 10px; top: 10px; width: 250px; border-color: #00bcd4; }
  #camera-frame { display: block; width: 224px; height: 224px; object-fit: contain;
    background: #111; border: 1px solid #444; margin: 0 auto; }
  #camera-wrap { position: relative; width: 224px; height: 224px; margin: 0 auto;
    transform: rotate(-90deg); transform-origin: center center; }
  #camera-empty { color: #777; text-align: center; padding: 72px 0; border: 1px solid #333; }
  #faiss-panel { right: 10px; top: 10px; width: 270px; border-color: #ffd54f; }
  #faiss-panel h3 { color: #ffd54f; }
  #lightglue-panel { right: 10px; top: 270px; width: 300px; border-color: #8bc34a; }
  #lightglue-panel h3 { color: #8bc34a; }
  #match-viz { display: block; width: 100%; margin-top: 6px; border: 1px solid #444; border-radius: 4px; background: #111; }
  table { width: 100%; border-collapse: collapse; margin-top: 6px; font-size: 11px; }
  th, td { text-align: right; border-bottom: 1px solid #333; padding: 2px 2px; }
  th:first-child, td:first-child { text-align: left; }
  .pill { display: inline-block; padding: 1px 7px; border-radius: 9px; font-size: 11px; border: 1px solid #2a3a44; }
  .pill.fused { color: #00e5ff; border-color: #00e5ff; }
  .pill.coast { color: #ffd54f; border-color: #ffd54f; }
  .pill.seeded { color: #ce93d8; border-color: #ce93d8; }
  .muted { color: #7a8699; }
</style>
</head>
<body>
__NAV__
<div id="wrap">
  <div id="side">
    <h3>Recordings</h3>
    <button onclick="loadList()">Refresh</button>
    <div id="rec-list"><div class="muted">loading…</div></div>

    <div class="panelbox" id="loaded-box" style="display:none;">
      <h4>Loaded</h4>
      <div class="metric">Route: <b id="ld-route">-</b></div>
      <div class="metric">Frames: <b id="ld-frames">-</b></div>
      <div class="metric">Matcher: <b id="ld-matcher">-</b></div>
      <div class="metric">Dataset: <b id="ld-dataset">-</b></div>
      <div class="row" id="ld-route-select-row" style="margin-top:5px;display:none;">
        <label class="muted">Route&nbsp;</label>
        <select id="ld-route-select" onchange="onRouteChange()"></select>
      </div>
    </div>

    <div class="panelbox fusion" id="fusion-panel" style="display:none;">
      <h4 style="color:#00e5ff;">Fusion State Inspector</h4>
      <div class="metric">Fused lat/lon: <b id="fi-latlon">-</b></div>
      <div class="metric">sigma N / E: <b id="fi-sigma">-</b></div>
      <div class="metric">Last correction: <b id="fi-corr">-</b></div>
      <div class="metric">Source: <b id="fi-source">-</b></div>
    </div>

    <div class="panelbox compare">
      <h4 style="color:#ff52aa;">A-B Compare</h4>
      <div class="metric muted">Overlay a second recording's error curve.</div>
      <div class="metric"><select id="cmp-select"></select></div>
      <button onclick="loadCompare()">Load B</button>
      <button onclick="clearCompare()">Clear</button>
      <div class="metric" style="margin-top:6px;">A CEP90: <b id="cmp-a-cep">-</b> <span style="color:#00e5ff;">&#9632;</span></div>
      <div class="metric">B CEP90: <b id="cmp-b-cep">-</b> <span style="color:#ff52aa;">&#9632;</span></div>
    </div>
  </div>

  <div id="main">
    <div id="map"></div>

    <div class="overlay-panel" id="camera-panel">
      <h3>Camera Frame</h3>
      <div id="camera-wrap" style="display:none;">
        <img id="camera-frame" alt="">
      </div>
      <div id="camera-empty">no frame loaded</div>
    </div>

    <div class="overlay-panel" id="faiss-panel">
      <h3>FAISS Retrieval</h3>
      <div id="faiss-results"><div class="muted">no flight data</div></div>
    </div>

    <div class="overlay-panel" id="lightglue-panel">
      <h3>LightGlue Matches</h3>
      <div class="metric">Status: <b id="lightglue-status">off</b></div>
      <div class="metric">Matches / inliers: <b id="lightglue-mi">-</b></div>
      <div class="metric">Score: <b id="lightglue-score">-</b></div>
      <div id="lightglue-verify"></div>
      <div id="match-wrap" style="display:none;"><img id="match-viz" alt=""></div>
    </div>

    <div id="transport">
      <div class="controls">
        <button id="btn-first" onclick="seekTo(0)">|&#9664;</button>
        <button id="btn-back" onclick="step(-1)">&#9664; Step</button>
        <button id="btn-play" class="primary" onclick="togglePlay()">Play</button>
        <button id="btn-fwd" onclick="step(1)">Step &#9654;</button>
        <button id="btn-last" onclick="seekTo(nFrames-1)">&#9654;|</button>
        <label class="muted">Speed</label>
        <select id="speed-select">
          <option value="0.5">0.5x</option>
          <option value="1" selected>1x</option>
          <option value="2">2x</option>
          <option value="4">4x</option>
        </select>
        <label class="muted"><input type="checkbox" id="loop-segment"> Loop segment</label>
        <button id="btn-seek-fl" onclick="seekSpecial('first_false_lock')" title="first false-lock >200m">&#9888; false-lock</button>
        <button id="btn-seek-tl" onclick="seekSpecial('first_track_lost')" title="first track lost / held">&#9888; track-lost</button>
        <span id="status-pill"></span>
        <span id="frame-label">no recording loaded</span>
      </div>
      <div class="muted" style="font-size:11px;">Schedule timeline (color = schedule_reason)</div>
      <canvas id="schedule-strip" height="14"></canvas>
      <canvas id="replay-error-canvas" height="90"></canvas>
      <input type="range" id="scrubber" min="0" max="0" value="0" step="1"
        oninput="onScrub(this.value)">
    </div>
  </div>
</div>

<script>
var map = L.map('map').setView([__CENTER_LAT__, __CENTER_LON__], 14);
L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}',
  { maxZoom: 19, attribution: 'Tiles &copy; Esri' }).addTo(map);
// Estimate-source legend: HIGH (high_rate coast) vs LOW (low_rate fix).
var estLegend = L.control({ position: 'bottomleft' });
estLegend.onAdd = function() {
  var d = L.DomUtil.create('div', 'est-legend');
  d.style.cssText = 'background:rgba(7,16,20,0.82);color:#e8eef2;padding:6px 9px;' +
    'border-radius:6px;font:12px sans-serif;line-height:1.5;box-shadow:0 1px 4px rgba(0,0,0,0.5);';
  d.innerHTML =
    '<div><span style="color:#f44336;">&#9679;</span> HIGH (high_rate)</div>' +
    '<div><span style="color:#00c853;">&#9632;</span> LOW (low_rate)</div>' +
    '<div><span style="color:#ff4da6;">&#9648;</span> final output (footprint)</div>';
  return d;
};
estLegend.addTo(map);
var customTiles = L.tileLayer('/tiles/{z}/{x}/{y}.png', {
  maxZoom: 19, minZoom: __MIN_TILE_ZOOM__, maxNativeZoom: __MAX_TILE_ZOOM__,
  tms: false, opacity: 0.95, attribution: 'VNS Tiles'
}).addTo(map);
customTiles.bringToFront();

// ---- Replay state ----
var loadedPath = null;        // recording dir (relative)
var loadedRoute = null;       // route name for multi-route recordings
var frameIndex = [];          // lightweight per-frame {i,error_m,status,schedule_reason,...}
var nFrames = 0;
var curIndex = 0;
var playing = false;
var playTimer = null;
var seekTargets = {};
var useFusion = false;
var eventCache = {};          // index -> full event dict (lazy)
var compareSeries = null;     // [{i,error_m}] from a second recording
var listCache = [];
var centerOnFirstFrame = false;  // one-shot: pan to a freshly loaded recording

// ---- Live render layers (read-only) ----
var trueMarker = null, estimatedMarker = null;
var footprintLayer = null, estimatedFootprintLayer = null, compareAreaLayer = null;
var errorLine = null;
var candidateLayer = L.layerGroup().addTo(map);

function fmtMeters(v) {
  if (v === null || v === undefined || !isFinite(v)) return '-';
  if (v >= 1000) return (v / 1000).toFixed(2) + ' km';
  return v.toFixed(1) + ' m';
}
function coord(p) { return p ? (p.lat.toFixed(6) + ', ' + p.lon.toFixed(6)) : '-'; }
function cropSizeText(d) {
  if (!d || !d.mosaic_crop_size || d.mosaic_crop_size.length < 2) return '-';
  return Math.round(d.mosaic_crop_size[0]) + ' x ' + Math.round(d.mosaic_crop_size[1]) + ' px';
}
function markerIcon(color) {
  return L.divIcon({ className: '',
    html: '<div style="width:14px;height:14px;border-radius:50%;background:' + color +
      ';border:2px solid #111;box-shadow:0 0 0 2px rgba(255,255,255,0.75);"></div>',
    iconSize: [18, 18], iconAnchor: [9, 9] });
}
// Square marker for the low-rate estimate (distinct from the round high-rate one).
function squareIcon(color) {
  return L.divIcon({ className: '',
    html: '<div style="width:13px;height:13px;background:' + color +
      ';border:2px solid #111;box-shadow:0 0 0 2px rgba(255,255,255,0.75);"></div>',
    iconSize: [18, 18], iconAnchor: [9, 9] });
}
// Who produced this estimate? 'high' = high_rate coast prediction; 'low' = low_rate fix.
var EST_SOURCE_COLORS = { high: '#f44336', low: '#00c853' };
function estimateSource(ev) {
  if (ev.status === 'coast_predicted' || ev.low_rate_ran === false ||
      ev.schedule_reason === 'coast') {
    return 'high';
  }
  return 'low';
}
function tileBounds(lat, lon, z) {
  var n = Math.pow(2, z);
  var xt = Math.floor((lon + 180) / 360 * n);
  var latRad = lat * Math.PI / 180;
  var yt = Math.floor((1 - Math.asinh(Math.tan(latRad)) / Math.PI) / 2 * n);
  function lonAt(x) { return x / n * 360 - 180; }
  function latAt(y) { return Math.atan(Math.sinh(Math.PI * (1 - 2 * y / n))) * 180 / Math.PI; }
  return { north: latAt(yt), south: latAt(yt + 1), west: lonAt(xt), east: lonAt(xt + 1) };
}
function haversineM(lat1, lon1, lat2, lon2) {
  var R = 6371000, d = Math.PI / 180;
  var dLat = (lat2 - lat1) * d, dLon = (lon2 - lon1) * d;
  var a = Math.sin(dLat / 2) * Math.sin(dLat / 2) +
          Math.cos(lat1 * d) * Math.cos(lat2 * d) * Math.sin(dLon / 2) * Math.sin(dLon / 2);
  return 2 * R * Math.asin(Math.sqrt(a));
}
function selectedCandidateIndex(ev) {
  var est = ev.estimated_position, cands = ev.candidates || [];
  if (!est || !cands.length) return -1;
  var best = -1, bestD = Infinity;
  cands.forEach(function(c, i) {
    var dd = haversineM(est.lat, est.lon, c.lat, c.lon);
    if (dd < bestD) { bestD = dd; best = i; }
  });
  return best;
}

// SAME FAISS panel render as the live Map page (read-only on a loaded event).
function renderFaissPanel(ev) {
  var el = document.getElementById('faiss-results');
  if (!el) return;
  var cands = ev.candidates || [];
  if (!cands.length) { el.innerHTML = '<div class="muted">no candidates</div>'; return; }
  var truth = ev.true_position;
  var selIdx = selectedCandidateIndex(ev);
  var minErr = Infinity, minIdx = -1;
  var errs = cands.map(function(c, i) {
    if (!truth) return null;
    var e = haversineM(truth.lat, truth.lon, c.lat, c.lon);
    if (e < minErr) { minErr = e; minIdx = i; }
    return e;
  });
  var html = '<div class="muted" style="margin-bottom:4px;">top-' + cands.length +
    ' @ z' + (ev.zoom == null ? '?' : ev.zoom) + '  (green = selected, &#10003; = closest)</div>';
  html += '<table><thead><tr><th>rk</th><th>tile</th><th>dist</th><th>score</th><th>err</th></tr></thead><tbody>';
  cands.forEach(function(c, i) {
    var rowStyle = (i === selIdx) ? ' style="color:#00e676;font-weight:600;"' : '';
    html += '<tr' + rowStyle + '><td>' + c.rank + ((i === minIdx) ? ' &#10003;' : '') + '</td>' +
      '<td>' + (c.tile_id == null ? '-' : c.tile_id) + '</td>' +
      '<td>' + (c.distance == null ? '-' : Number(c.distance).toFixed(4)) + '</td>' +
      '<td>' + (c.score == null ? '-' : Number(c.score).toFixed(3)) + '</td>' +
      '<td>' + (errs[i] == null ? '-' : errs[i].toFixed(0)) + '</td></tr>';
  });
  html += '</tbody></table>';
  el.innerHTML = html;
}

// SAME LightGlue verify table render as the live Map page.
function renderVerifyTable(debug) {
  var el = document.getElementById('lightglue-verify');
  if (!el) return;
  var v = debug && debug.verify;
  var checks = v && v.checks;
  if (!checks || !checks.length) { el.innerHTML = ''; return; }
  var html = '<div class="muted" style="margin-top:6px;">verify: ' +
    (v.accepted || 0) + '/' + (v.checked || checks.length) + ' accepted</div>';
  html += '<table><thead><tr><th>rk</th><th>tile</th><th>inl</th><th>score</th><th>status</th></tr></thead><tbody>';
  checks.forEach(function(c) {
    var ok = c.accepted, col = ok ? '#00e676' : '#ff7043';
    var reason = (c.reason === 'weak_geometry') ? 'weak' : (c.reason === 'no_match' ? 'no match' : c.reason);
    html += '<tr style="color:' + col + ';"><td>' + c.rank + '</td>' +
      '<td>' + (c.source_id == null ? '-' : c.source_id) + '</td>' +
      '<td>' + c.n_inliers + '</td><td>' + Number(c.score).toFixed(3) + '</td>' +
      '<td>' + (ok ? '&#10003;' : '&#10007; ' + reason) + '</td></tr>';
  });
  html += '</tbody></table>';
  el.innerHTML = html;
}

function showMatchViz(debug) {
  var wrap = document.getElementById('match-wrap'), img = document.getElementById('match-viz');
  if (!debug || !debug.match_viz_b64) { wrap.style.display = 'none'; return; }
  img.src = 'data:image/' + (debug.match_viz_format || 'jpeg') + ';base64,' + debug.match_viz_b64;
  wrap.style.display = 'block';
}

// SAME event render as the live Map page (markers, footprints, candidates,
// camera frame, FAISS + LightGlue panels) — operating on a loaded event.
function drawFlightEvent(ev) {
  // First event after loading a recording: center the map on the flight so the
  // operator lands over their data (B1).
  if (centerOnFirstFrame) {
    centerOnFirstFrame = false;
    var p0 = ev.true_position || ev.estimated_position;
    if (p0) map.setView([p0.lat, p0.lon], Math.max(map.getZoom(), 14));
  }
  if (ev.footprint && ev.footprint.length) {
    var footprint = ev.footprint.map(function(p) { return [p.lat, p.lon]; });
    if (footprintLayer) map.removeLayer(footprintLayer);
    footprintLayer = L.polygon(footprint, { color: '#00e5ff', weight: 2, fillColor: '#00e5ff', fillOpacity: 0.12 })
      .addTo(map).bindTooltip('camera footprint');
  }
  var debug = ev.matcher_debug || {};
  var bounds = debug.mosaic_crop_bounds;
  if (bounds && bounds.polygon && bounds.polygon.length) {
    var comparePoly = bounds.polygon.map(function(p) { return [p.lat, p.lon]; });
    if (compareAreaLayer) map.removeLayer(compareAreaLayer);
    compareAreaLayer = L.polygon(comparePoly, { color: '#ffd54f', weight: 2, fillColor: '#ffd54f', fillOpacity: 0.14 })
      .addTo(map).bindTooltip('search/compare area ' + cropSizeText(debug));
    if (footprintLayer) footprintLayer.bringToFront();
  }
  if (ev.true_position) {
    var t = [ev.true_position.lat, ev.true_position.lon];
    if (!trueMarker) trueMarker = L.marker(t, { icon: markerIcon('#00e676') }).addTo(map).bindTooltip('truth');
    else trueMarker.setLatLng(t);
  }
  if (ev.estimated_position) {
    var e = [ev.estimated_position.lat, ev.estimated_position.lon];
    // Style the estimate marker by SOURCE: HIGH (high_rate coast) = red
    // circle; LOW (low_rate fix) = green square. Recreate each frame so the
    // shape can switch with the source.
    var estSrc = estimateSource(ev);
    var estCol = EST_SOURCE_COLORS[estSrc];
    if (estimatedMarker) map.removeLayer(estimatedMarker);
    if (estSrc === 'high') {
      estimatedMarker = L.circleMarker(e, { radius: 7, color: '#111', weight: 2,
        fillColor: estCol, fillOpacity: 0.95 }).addTo(map).bindTooltip('HIGH (high_rate coast)');
    } else {
      estimatedMarker = L.marker(e, { icon: squareIcon(estCol) }).addTo(map).bindTooltip('LOW (low_rate fix)');
    }
    if (ev.true_position) {
      if (errorLine) map.removeLayer(errorLine);
      errorLine = L.polyline([[ev.true_position.lat, ev.true_position.lon], e],
        { color: estCol, weight: 2, dashArray: '5,5' }).addTo(map);
    }
  } else if (estimatedMarker) {
    map.removeLayer(estimatedMarker); estimatedMarker = null;
    if (errorLine) { map.removeLayer(errorLine); errorLine = null; }
  }
  if (ev.estimated_footprint && ev.estimated_footprint.length) {
    // The estimated footprint is the final/output footprint: ALWAYS pink,
    // regardless of which module (high_rate/low_rate) produced the frame.
    var efCol = '#ff4da6';
    var ef = ev.estimated_footprint.map(function(p) { return [p.lat, p.lon]; });
    if (estimatedFootprintLayer) map.removeLayer(estimatedFootprintLayer);
    estimatedFootprintLayer = L.polygon(ef, { color: efCol, weight: 2, fillColor: efCol, fillOpacity: 0.12 })
      .addTo(map).bindTooltip('matched camera footprint');
  } else if (estimatedFootprintLayer) {
    map.removeLayer(estimatedFootprintLayer); estimatedFootprintLayer = null;
  }
  candidateLayer.clearLayers();
  var candZoom = ev.zoom, selIdx = selectedCandidateIndex(ev);
  (ev.candidates || []).slice(0, 5).forEach(function(c, i) {
    var isBest = (i === selIdx), col = isBest ? '#00e676' : '#c9a227';
    var tip = (isBest ? 'SELECTED · ' : '') + 'rank ' + c.rank +
      ' | score ' + (c.score == null ? '-' : c.score.toFixed(3)) +
      (c.tile_id == null ? '' : ' | tile ' + c.tile_id);
    if (candZoom != null) {
      var b = tileBounds(c.lat, c.lon, candZoom);
      L.rectangle([[b.south, b.west], [b.north, b.east]],
        { color: col, weight: isBest ? 2 : 1, fillColor: col, fillOpacity: isBest ? 0.20 : 0.07 })
        .addTo(candidateLayer).bindTooltip(tip);
    }
    L.circleMarker([c.lat, c.lon], { radius: 3, color: col, fillColor: col, fillOpacity: 0.9, weight: 1 })
      .addTo(candidateLayer).bindTooltip(tip);
  });

  // Camera frame.
  if (ev.camera_frame_b64) {
    var fmt = (ev.camera_frame_format || 'JPEG').toLowerCase();
    document.getElementById('camera-frame').src = 'data:image/' + fmt + ';base64,' + ev.camera_frame_b64;
    document.getElementById('camera-wrap').style.display = 'block';
    document.getElementById('camera-empty').style.display = 'none';
  } else {
    document.getElementById('camera-wrap').style.display = 'none';
    document.getElementById('camera-empty').style.display = 'block';
  }

  // LightGlue panel.
  if (ev.matcher_debug) {
    document.getElementById('lightglue-status').textContent = 'on';
    document.getElementById('lightglue-mi').textContent =
      (debug.n_matches == null ? '-' : debug.n_matches) + ' / ' + (debug.n_inliers == null ? '-' : debug.n_inliers);
    document.getElementById('lightglue-score').textContent =
      (debug.score == null) ? '-' : Number(debug.score).toFixed(3);
  } else {
    document.getElementById('lightglue-status').textContent = 'matcher is ' + (ev.matcher || '-');
    document.getElementById('lightglue-mi').textContent = '-';
    document.getElementById('lightglue-score').textContent = '-';
  }
  renderFaissPanel(ev);
  renderVerifyTable(ev.matcher_debug);
  showMatchViz(ev.matcher_debug);
  renderFusionInspector(ev);
}

// ---- Panel (a): Fusion State Inspector ----
function fusionSource(ev) {
  if (ev.status === 'seeded') return 'seeded';
  if (ev.low_rate_ran === false || ev.status === 'coast_predicted') return 'coast';
  return 'low_rate';
}
function renderFusionInspector(ev) {
  var panel = document.getElementById('fusion-panel');
  if (!useFusion) { panel.style.display = 'none'; return; }
  panel.style.display = 'block';
  var est = ev.estimated_position;
  document.getElementById('fi-latlon').textContent = coord(est);
  // Recorded events carry a single 1-sigma uncertainty_m (isotropic); show it
  // for both N/E since per-axis sigma is not separately serialized.
  var s = (ev.uncertainty_m == null) ? '-' : fmtMeters(ev.uncertainty_m);
  document.getElementById('fi-sigma').textContent = s + ' / ' + s;
  var src = fusionSource(ev);
  // Last correction = most recent frame at/under cur where low_rate actually ran.
  var lastCorr = '-';
  for (var k = curIndex; k >= 0; k--) {
    var f = frameIndex[k];
    if (f && f.low_rate_ran !== false && String(f.status) !== 'coast_predicted' && String(f.status) !== 'seeded') {
      lastCorr = '#' + ((f.frame_index == null ? f.i : f.frame_index) + 1); break;
    }
  }
  document.getElementById('fi-corr').textContent = lastCorr;
  var srcEl = document.getElementById('fi-source');
  srcEl.innerHTML = '<span class="pill ' + (src === 'low_rate' ? 'fused' : src) + '">' + src + '</span>';
}

// ---- Panel (b): Schedule Timeline strip ----
var SCHED_COLORS = {
  every_frame: '#3a4a55', periodic: '#00bcd4', start: '#8bc34a',
  track_lost: '#ff7043', uncertainty: '#ce93d8', coast: '#ffd54f', seeded: '#9c27b0'
};
function schedColor(f) {
  if (f.low_rate_ran === false || String(f.status) === 'coast_predicted') return SCHED_COLORS.coast;
  var r = f.schedule_reason || 'every_frame';
  return SCHED_COLORS[r] || '#3a4a55';
}
function drawScheduleStrip() {
  var c = document.getElementById('schedule-strip');
  c.width = c.clientWidth || 600;
  var ctx = c.getContext('2d'), W = c.width, H = c.height;
  ctx.clearRect(0, 0, W, H);
  if (!nFrames) return;
  var bw = W / nFrames;
  frameIndex.forEach(function(f, i) {
    ctx.fillStyle = schedColor(f);
    ctx.fillRect(i * bw, 0, Math.max(1, bw), H);
  });
  // current-frame cursor
  ctx.fillStyle = '#fff';
  ctx.fillRect(curIndex * bw, 0, Math.max(1, bw), H);
}

// ---- Error curve (annotates the scrubber) + A-B overlay ----
function drawErrorCurve() {
  var c = document.getElementById('replay-error-canvas');
  c.width = c.clientWidth || 600;
  var ctx = c.getContext('2d'), W = c.width, H = c.height;
  var padL = 30, padB = 4, padT = 4, padR = 4;
  ctx.clearRect(0, 0, W, H);
  ctx.fillStyle = '#10141c'; ctx.fillRect(0, 0, W, H);
  if (!nFrames) return;
  var maxE = 1;
  frameIndex.forEach(function(f) { if (f.error_m != null && f.error_m > maxE) maxE = f.error_m; });
  if (compareSeries) compareSeries.forEach(function(f) { if (f.error_m != null && f.error_m > maxE) maxE = f.error_m; });
  var pw = W - padL - padR, ph = H - padT - padB;
  ctx.strokeStyle = '#33405a'; ctx.beginPath();
  ctx.moveTo(padL, padT); ctx.lineTo(padL, H - padB); ctx.lineTo(W - padR, H - padB); ctx.stroke();
  ctx.fillStyle = '#7a8aa5'; ctx.font = '9px monospace';
  ctx.fillText(maxE.toFixed(0) + 'm', 2, padT + 8);

  function plot(series, color, n) {
    ctx.strokeStyle = color; ctx.lineWidth = 1.5; ctx.beginPath();
    var started = false;
    series.forEach(function(f) {
      if (f.error_m == null) return;
      var x = padL + (n <= 1 ? 0 : (f.i / (n - 1)) * pw);
      var y = (H - padB) - (f.error_m / maxE) * ph;
      if (!started) { ctx.moveTo(x, y); started = true; } else ctx.lineTo(x, y);
    });
    ctx.stroke();
  }
  if (compareSeries) plot(compareSeries, '#ff52aa', compareSeries.length);
  plot(frameIndex, '#00e5ff', nFrames);

  // current-frame cursor
  var cx = padL + (nFrames <= 1 ? 0 : (curIndex / (nFrames - 1)) * pw);
  ctx.strokeStyle = '#fff'; ctx.lineWidth = 1; ctx.beginPath();
  ctx.moveTo(cx, padT); ctx.lineTo(cx, H - padB); ctx.stroke();
}

// ---- Recording list ----
function loadList() {
  fetch('/api/replay/list').then(function(r) { return r.json(); }).then(function(d) {
    listCache = d.recordings || [];
    var el = document.getElementById('rec-list');
    if (!listCache.length) { el.innerHTML = '<div class="muted">no recordings yet</div>'; }
    else {
      el.innerHTML = listCache.map(function(r, i) {
        return '<div class="rec" data-path="' + encodeURIComponent(r.path) + '" onclick="loadRecording(' + i + ')">' +
          '<div class="t">' + (r.created_iso || r.path) + (r.n_routes > 1 ? ' (' + r.n_routes + ' routes)' : '') + '</div>' +
          '<div class="m">' + (r.route || '-') + ' &middot; ' + (r.matcher || '-') +
          ' &middot; ' + (r.frames == null ? '-' : r.frames) + ' fr &middot; ' +
          '<span class="cep">CEP90 ' + (r.cep90_m == null ? '-' : Number(r.cep90_m).toFixed(1) + 'm') + '</span>' +
          (r.use_fusion ? ' &middot; fused' : '') + '</div></div>';
      }).join('');
    }
    // Populate the A-B compare selector.
    var sel = document.getElementById('cmp-select');
    sel.innerHTML = listCache.map(function(r) {
      return '<option value="' + encodeURIComponent(r.path) + '">' + (r.created_iso || r.path) +
        ' · ' + (r.route || '-') + '</option>';
    }).join('') || '<option value="">none</option>';
  }).catch(function(e) {
    document.getElementById('rec-list').innerHTML = '<div class="muted">error: ' + e + '</div>';
  });
}

function loadRecording(listIdx, route) {
  var rec = listCache[listIdx];
  if (!rec) return;
  loadedPath = rec.path;
  document.querySelectorAll('.rec').forEach(function(n, i) {
    n.classList.toggle('active', i === listIdx);
  });
  var q = '/api/replay/load?path=' + encodeURIComponent(rec.path);
  if (route) q += '&route=' + encodeURIComponent(route);
  fetch(q).then(function(r) { return r.json(); }).then(function(d) {
    if (d.error) { alert(d.error); return; }
    applyLoaded(d, rec);
  });
}

function applyLoaded(d, rec) {
  loadedRoute = d.route || null;
  frameIndex = d.frames || [];
  nFrames = d.n_frames || frameIndex.length;
  seekTargets = d.seek || {};
  useFusion = !!d.use_fusion;
  eventCache = {};
  curIndex = 0;
  stopPlay();

  document.getElementById('loaded-box').style.display = 'block';
  document.getElementById('ld-route').textContent = d.route || (rec ? rec.route : '-') || '-';
  document.getElementById('ld-frames').textContent = nFrames;
  document.getElementById('ld-matcher').textContent = (d.config && d.config.matcher) || (rec ? rec.matcher : '-') || '-';
  document.getElementById('ld-dataset').textContent = (d.config && d.config.config) || (rec ? rec.dataset : '-') || '-';

  // Multi-route selector.
  var rowsel = document.getElementById('ld-route-select-row');
  var rsel = document.getElementById('ld-route-select');
  if ((d.routes || []).length > 1) {
    rowsel.style.display = 'block';
    rsel.innerHTML = d.routes.map(function(r) {
      return '<option value="' + (r.route || '') + '"' + (r.route === d.route ? ' selected' : '') + '>' +
        (r.route || '-') + ' (' + (r.frames == null ? '-' : r.frames) + ' fr)</option>';
    }).join('');
  } else {
    rowsel.style.display = 'none';
  }

  document.getElementById('cmp-a-cep').textContent = (rec && rec.cep90_m != null) ? Number(rec.cep90_m).toFixed(1) + 'm' : '-';

  var sc = document.getElementById('scrubber');
  sc.max = Math.max(0, nFrames - 1);
  sc.value = 0;
  document.getElementById('btn-seek-fl').disabled = (seekTargets.first_false_lock == null);
  document.getElementById('btn-seek-tl').disabled = (seekTargets.first_track_lost == null);
  drawScheduleStrip();
  drawErrorCurve();
  centerOnFirstFrame = true;  // drawFlightEvent() pans to the first frame once
  if (nFrames > 0) showFrame(0);
  else document.getElementById('frame-label').textContent = 'recording has no frames';
}

function onRouteChange() {
  // Reload the same recording with a different route (multi-route recordings).
  var route = document.getElementById('ld-route-select').value;
  var idx = listCache.findIndex(function(r) { return r.path === loadedPath; });
  if (idx >= 0) loadRecording(idx, route);
}

// ---- Frame display ----
function showFrame(i) {
  if (!nFrames) return;
  i = Math.max(0, Math.min(i, nFrames - 1));
  curIndex = i;
  document.getElementById('scrubber').value = i;
  var meta = frameIndex[i] || {};
  var fnum = (meta.frame_index == null ? i : meta.frame_index) + 1;
  document.getElementById('frame-label').textContent =
    '#' + fnum + ' / ' + nFrames + (meta.t_sec == null ? '' : ' @ ' + Number(meta.t_sec).toFixed(1) + 's') +
    ' · err ' + fmtMeters(meta.error_m);
  var pillEl = document.getElementById('status-pill');
  pillEl.innerHTML = '<span class="pill ' +
    ((meta.low_rate_ran === false || meta.status === 'coast_predicted') ? 'coast' :
      (meta.status === 'seeded' ? 'seeded' : 'fused')) + '">' + (meta.status || '-') + '</span>';
  drawScheduleStrip();
  drawErrorCurve();

  // Lazy-fetch the full event (with images) and render via the shared functions.
  if (eventCache[i]) {
    drawFlightEvent(eventCache[i]);
    return;
  }
  var q = '/api/replay/event/' + i + '?path=' + encodeURIComponent(loadedPath);
  if (loadedRoute) q += '&route=' + encodeURIComponent(loadedRoute);
  fetch(q).then(function(r) { return r.json(); }).then(function(d) {
    if (d.error || !d.event) return;
    eventCache[i] = d.event;
    if (curIndex === i) drawFlightEvent(d.event);
  });
}

function onScrub(v) { stopPlay(); showFrame(Number(v)); }
function seekTo(i) { stopPlay(); showFrame(i); }
function step(delta) { stopPlay(); showFrame(curIndex + delta); }
function seekSpecial(key) {
  var t = seekTargets[key];
  if (t == null) { alert('No ' + key.replace(/_/g, ' ') + ' in this recording.'); return; }
  seekTo(t);
}

function togglePlay() { if (playing) stopPlay(); else startPlay(); }
function startPlay() {
  if (!nFrames) return;
  playing = true;
  document.getElementById('btn-play').textContent = 'Pause';
  tickPlay();
}
function stopPlay() {
  playing = false;
  if (playTimer) { clearTimeout(playTimer); playTimer = null; }
  var b = document.getElementById('btn-play'); if (b) b.textContent = 'Play';
}
function tickPlay() {
  if (!playing) return;
  var loopSeg = document.getElementById('loop-segment').checked;
  if (curIndex >= nFrames - 1) {
    if (loopSeg) { showFrame(0); }
    else { stopPlay(); return; }
  } else {
    showFrame(curIndex + 1);
  }
  var speed = Number(document.getElementById('speed-select').value) || 1;
  // Base cadence ~ recorded dt between frames, fallback 200ms; divided by speed.
  var dtMs = 250;
  var a = frameIndex[curIndex], b = frameIndex[curIndex + 1];
  if (a && b && a.t_sec != null && b.t_sec != null) dtMs = Math.max(40, (b.t_sec - a.t_sec) * 1000);
  playTimer = setTimeout(tickPlay, dtMs / speed);
}

// ---- A-B Compare ----
function loadCompare() {
  var path = decodeURIComponent(document.getElementById('cmp-select').value || '');
  if (!path) return;
  var rec = listCache.find(function(r) { return r.path === path; });
  fetch('/api/replay/load?path=' + encodeURIComponent(path)).then(function(r) { return r.json(); })
    .then(function(d) {
      if (d.error) { alert(d.error); return; }
      compareSeries = (d.frames || []).map(function(f) { return { i: f.i, error_m: f.error_m }; });
      document.getElementById('cmp-b-cep').textContent =
        (rec && rec.cep90_m != null) ? Number(rec.cep90_m).toFixed(1) + 'm' : '-';
      drawErrorCurve();
    });
}
function clearCompare() {
  compareSeries = null;
  document.getElementById('cmp-b-cep').textContent = '-';
  drawErrorCurve();
}

document.addEventListener('keydown', function(e) {
  var tag = (e.target.tagName || '').toLowerCase();
  if (tag === 'input' || tag === 'select' || tag === 'textarea') return;
  if (e.code === 'Space') { e.preventDefault(); togglePlay(); }
  else if (e.code === 'ArrowRight') { e.preventDefault(); step(1); }
  else if (e.code === 'ArrowLeft') { e.preventDefault(); step(-1); }
});

window.addEventListener('resize', function() { drawScheduleStrip(); drawErrorCurve(); });

// Open the map over the DOWNLOADED-TILE coverage (not a far-away default).
// Once a recording loads, applyLoaded() re-centers on its first frame.
var didFitCoverage = false;
function fitToCoverage() {
  fetch('/api/tile-zooms').then(function(r) { return r.json(); }).then(function(d) {
    if (loadedPath) return;            // a recording already framed the map
    var b = d && d.bounds;
    if (b) {
      map.fitBounds([[b.lat_min, b.lon_min], [b.lat_max, b.lon_max]], {padding: [40, 40], maxZoom: 16});
      didFitCoverage = true;
    }
  }).catch(function() {});
}

loadList();
fitToCoverage();
setTimeout(function() { map.invalidateSize(); drawScheduleStrip(); drawErrorCurve(); }, 150);
</script>
</body>
</html>"""


# ---------------------------------------------------------------------------
# DataTest replay (real-flight replay of open-source aerial datasets)
# ---------------------------------------------------------------------------
DATATEST_DIR = REPO_ROOT / "data" / "datatest"
_datatest_cache: dict[str, dict] = {}
# Parsed replay payloads run to 100s of MB (b64 debug images per frame); keep
# only the most recent few in RAM so the server's RSS stays bounded.
_DATATEST_CACHE_MAX = 2


def _datatest_run_dir(run: str) -> Path | None:
    """Resolve a DataTest run name to its dir (guards against path traversal)."""
    if not run or "/" in run or "\\" in run or run.startswith("."):
        return None
    d = DATATEST_DIR / run
    return d if (d / "datatest_replay.json").exists() else None


def _datatest_artifact_dir(name: str | None) -> Path | None:
    """Resolve a DataTest artifact/cache directory by name."""
    if not name or "/" in name or "\\" in name or name.startswith("."):
        return None
    d = DATATEST_DIR / name
    return d if d.exists() else None


def _datatest_payload(run: str) -> dict | None:
    d = _datatest_run_dir(run)
    if d is None:
        return None
    jp = d / "datatest_replay.json"
    key = str(jp)
    try:
        mtime = jp.stat().st_mtime
    except OSError:
        return None
    cached = _datatest_cache.get(key)
    if cached is None or cached.get("_mtime") != mtime:
        try:
            payload = json.loads(jp.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        payload["_mtime"] = mtime
        _datatest_cache.pop(key, None)
        while len(_datatest_cache) >= _DATATEST_CACHE_MAX:
            _datatest_cache.pop(next(iter(_datatest_cache)))
        _datatest_cache[key] = payload
    return _datatest_cache[key]


def _datatest_run_summary(jp: Path) -> dict | None:
    """Cheap per-run header WITHOUT json.loads-ing the whole replay file.

    Prefers the small ``datatest_summary.json`` sidecar (written by newer runs).
    Falls back to parsing only the scalar header that precedes the ``"points"``
    key in the replay JSON (dict insertion order is stable), reading 32 KB max.
    Full parses of every replay (2+ GB across runs) used to stall the entire
    server -- json.loads holds the GIL -- on every page load / run completion.
    """
    side = jp.parent / "datatest_summary.json"
    try:
        if side.exists():
            return json.loads(side.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        pass
    try:
        with jp.open("rb") as f:
            head = f.read(32768).decode("utf-8", "ignore")
    except OSError:
        return None
    cut = head.find('"points"')
    if cut == -1:
        return None
    frag = head[:cut].rstrip().rstrip(",")
    try:
        return json.loads(frag + "}")
    except json.JSONDecodeError:
        return None


def datatest_runs_response() -> dict:
    """List available DataTest runs (each = one replayable real-flight)."""
    runs: list[dict] = []
    if DATATEST_DIR.exists():
        for jp in sorted(DATATEST_DIR.glob("*/datatest_replay.json")):
            d = _datatest_run_summary(jp)
            if d is None:
                continue
            runs.append({
                "run": d.get("run", jp.parent.name),
                "dataset": d.get("dataset"),
                "sequence_id": d.get("sequence_id"),
                "mode": d.get("mode"),
                "matcher": d.get("matcher"),
                "zoom": d.get("zoom"),
                "gated": d.get("gated"),
                "lightglue_verify": d.get("lightglue_verify"),
                "n_frames": d.get("n_frames"),
                "n_tiles": d.get("n_tiles"),
                "cep50_m": d.get("cep50_m"),
                "cep90_m": d.get("cep90_m"),
                "held_rate": d.get("held_rate"),
            })
    return {"runs": runs}


def datatest_replay_response(run: str) -> tuple[dict, int]:
    """Return a run's per-frame replay data, COMPACTED for the browser.

    Image paths are stripped (fetched lazily via /datatest/frame) and so are
    the embedded base64 debug images inside each point's event -- shipping
    those made a single replay response run to 100s of MB and froze the tab.
    The match-viz panel fetches the full event on demand via
    /api/datatest/replay_event.
    """
    payload = _datatest_payload(run)
    if payload is None:
        return {"error": "DataTest run not found."}, 404
    out = {k: v for k, v in payload.items() if k not in ("_mtime", "points")}
    out["points"] = [
        {
            k: (_compact_event(v) if k == "event" else v)
            for k, v in p.items()
            if k != "image"
        }
        for p in payload.get("points", [])
    ]
    return out, 200


def datatest_replay_event_response(run: str, i: int) -> tuple[dict, int]:
    """Full (b64-laden) event payload for ONE frame, fetched on demand.

    The replay list response strips heavy debug images; the match-viz /
    mosaic-crop panels lazily load the selected frame through this instead.
    """
    payload = _datatest_payload(run)
    if payload is None:
        return {"error": "DataTest run not found."}, 404
    pts = payload.get("points", [])
    if i < 0 or i >= len(pts):
        return {"error": f"frame {i} out of range"}, 404
    return {"i": i, "event": pts[i].get("event") or {}}, 200


def datatest_frame_path(run: str, i: int) -> Path | None:
    """Resolve the on-disk drone photo for frame ``i`` of a run."""
    payload = _datatest_payload(run)
    if payload is None:
        return None
    pts = payload.get("points", [])
    if i < 0 or i >= len(pts):
        return None
    img = pts[i].get("image")
    if not img:
        return None
    p = Path(img)
    if not p.is_absolute():
        p = REPO_ROOT / img
    return p if p.exists() else None


def datatest_tile_path(run: str, z: int, x: int, y: int) -> Path | None:
    payload = _datatest_payload(run)
    if payload is None:
        return None
    d = _datatest_artifact_dir(payload.get("reference_run") or run)
    if d is None:
        return None
    p = d / "tiles" / str(z) / str(x) / f"{y}.png"
    return p if p.exists() else None


class DataTestRunSession:
    """Background runner for an Atlas-triggered DataTest run (currently low_rate
    matcher via run_datatest). One run at a time; the result lands in the run
    list and is replayable. Does NOT touch test_flight.py."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self._state: dict = {"status": "idle", "message": "", "run": None}
        self.thread: threading.Thread | None = None
        self.stop_requested = False
        self.pause_requested = False
        self.resume_event = threading.Event()
        self.resume_event.set()
        self.events: list[dict] = []
        self.latest_event: dict | None = None
        self.metrics: dict = {}
        self.run_name: str | None = None
        self.config: dict = {}

    def state(self) -> dict:
        with self.lock:
            return {
                **self._state,
                "paused": bool(self.pause_requested),
                "stop_requested": bool(self.stop_requested),
            }

    def live(self, since: int = 0) -> dict:
        with self.lock:
            since = max(0, min(int(since), len(self.events)))
            new_events = self.events[since:]
            return {
                **self._state,
                "paused": bool(self.pause_requested),
                "stop_requested": bool(self.stop_requested),
                "run": self.run_name or self._state.get("run"),
                "config": dict(self.config),
                "events": new_events,
                "next": len(self.events),
                # Full (b64) event ONLY when something new arrived: re-sending a
                # multi-MB latest_event on every idle 700 ms poll froze the tab.
                "latest_event": self.latest_event if new_events else None,
                "metrics": dict(self.metrics),
            }

    def _set(self, status: str, message: str, run: str | None = None) -> None:
        with self.lock:
            self._state = {"status": status, "message": message, "run": run}

    def start(self, payload: dict) -> tuple[dict, int]:
        with self.lock:
            if self._state["status"] in {"running", "stopping"}:
                return {"error": "a DataTest run is already in progress"}, 409
            self.stop_requested = False
            self.pause_requested = False
            self.resume_event.set()
            self.events = []
            self.latest_event = None
            self.metrics = {}
            self.run_name = None
            self.config = {}
            self._state = {"status": "running", "message": "starting…", "run": None}
        self.thread = threading.Thread(target=self._run, args=(dict(payload),), daemon=True)
        self.thread.start()
        return {"status": "running"}, 200

    def pause(self) -> tuple[dict, int]:
        with self.lock:
            if self._state["status"] != "running":
                return {"error": "no DataTest run is running"}, 409
            self.pause_requested = True
            self.resume_event.clear()
            self._state = {
                **self._state,
                "message": "pause requested; pausing at next frame/checkpoint…",
            }
        return {"status": "running", "paused": True, "message": "pause requested"}, 200

    def resume(self) -> tuple[dict, int]:
        with self.lock:
            if self._state["status"] != "running":
                return {"error": "no DataTest run is running"}, 409
            if not self.pause_requested:
                return {"error": "DataTest run is not paused"}, 409
            self.pause_requested = False
            self.resume_event.set()
            self._state = {**self._state, "message": "resumed"}
        return {"status": "running", "paused": False, "message": "resumed"}, 200

    def stop(self) -> tuple[dict, int]:
        with self.lock:
            if self._state["status"] == "stopping":
                return {
                    **self._state,
                    "paused": False,
                    "stop_requested": True,
                }, 200
            if self._state["status"] != "running":
                return {"error": "no DataTest run is running"}, 409
            self.stop_requested = True
            self.pause_requested = False
            self.resume_event.set()
            self._state = {
                **self._state,
                "status": "stopping",
                "message": "stop requested; stopping at next frame/checkpoint…",
            }
        return {"status": "stopping", "paused": False, "stop_requested": True}, 200

    def _should_stop(self) -> bool:
        with self.lock:
            return bool(self.stop_requested)

    def _wait_if_paused(self) -> None:
        while True:
            with self.lock:
                paused = bool(self.pause_requested)
                stopped = bool(self.stop_requested)
                if paused and not stopped:
                    self._state = {**self._state, "message": "paused"}
            if stopped or not paused:
                return
            self.resume_event.wait(timeout=0.2)

    def _on_event(self, event) -> None:
        data = event.to_dict() if hasattr(event, "to_dict") else dict(event)
        # History stays COMPACT (no base64 images): full events are ~1.5 MB each
        # and accumulating them server-side AND streaming them all to the browser
        # is what froze Atlas on long runs. The camera panel falls back to the
        # frame_url (raw dataset photo served on demand); the full latest event
        # still rides along separately for the live debug/viz panels.
        compact = _compact_event(data) or {}
        with self.lock:
            cfg = self.config
            if cfg.get("dataset") and cfg.get("seq") is not None:
                compact["frame_url"] = (
                    "/datatest/rawframe?dataset=" + quote(str(cfg["dataset"]))
                    + "&seq=" + quote(str(cfg["seq"]))
                    + "&i=" + str(compact.get("frame_index", 0))
                )
            self.events.append(compact)
            self.latest_event = data
            self.metrics = _metrics_from_event_dicts(self.events)
            self._state = {
                **self._state,
                "message": (
                    f"live frame {data.get('frame_index', len(self.events) - 1) + 1}/"
                    f"{data.get('total_frames', '?')} status={data.get('status', '-')}"
                ),
            }

    def _run(self, payload: dict) -> None:
        try:
            from vns.datatest.inspect import config_for
            from vns.datatest.runner import run_datatest, run_datatest_pipeline

            mf = payload.get("max_frames")
            mode = str(payload.get("mode", "low_rate"))
            cfg = config_for(
                payload.get("dataset"),
                payload.get("seq"),
                matcher=str(payload.get("matcher", "faiss")),
                zoom=int(payload.get("zoom", 15)),
                reference_source=str(payload.get("reference_source", "dataset_ortho")),
                use_gate=bool(payload.get("use_gate", True)),
                gate_select=str(payload.get("gate_select", "rank")),
                search_radius_m=float(payload.get("search_radius_m", 2000.0)),
                max_search_radius_m=_parse_optional_float(payload.get("max_search_radius_m")),
                top_k=max(1, int(payload.get("top_k", 10) or 10)),
                lightglue_verify=bool(payload.get("lightglue_verify", False)),
                include_match_debug=bool(payload.get("include_match_debug", True)),
                query_preprocess=bool(payload.get("query_preprocess", False)),
                high_rate_gsd_m=_parse_optional_float(payload.get("high_rate_gsd_m")),
                high_rate_backend=str(payload.get("high_rate_backend", "lightglue")),
                high_rate_match_interval=max(1, int(payload.get("high_rate_match_interval", 5) or 5)),
                fusion_gate_k=float(payload.get("fusion_gate_k", 8.0)),
                low_rate_every_n=max(1, int(payload.get("low_rate_every_n", 5) or 5)),
                low_rate_uncertainty_m=_parse_optional_float(payload.get("low_rate_uncertainty_m")),
                low_rate_run_on_loss=bool(payload.get("low_rate_run_on_loss", True)),
                max_frames=(int(mf) if mf else None),
            )
            run_bits = [
                cfg.dataset,
                str(cfg.sequence_id or payload.get("seq") or "all"),
                f"z{cfg.zoom}",
                mode,
                cfg.matcher,
                cfg.reference_source,
                "gate" if cfg.use_gate else "nogate",
                cfg.gate_select,
                f"s{cfg.search_radius_m:g}",
                f"k{cfg.top_k}",
            ]
            if cfg.max_search_radius_m is not None:
                run_bits.append(f"ms{cfg.max_search_radius_m:g}")
            if cfg.lightglue_verify:
                run_bits.append("verify")
            if cfg.query_preprocess:
                run_bits.append("qprep")
            if cfg.include_match_debug:
                run_bits.append("viz")
            if mode in {"high_rate", "fusion"}:
                run_bits.append(f"hr{cfg.high_rate_backend}")
                run_bits.append(f"i{cfg.high_rate_match_interval}")
                if cfg.high_rate_gsd_m is not None:
                    run_bits.append(f"gsd{cfg.high_rate_gsd_m:g}")
            if mode == "fusion":
                run_bits.append(f"lr{cfg.low_rate_every_n}")
                run_bits.append(f"fg{cfg.fusion_gate_k:g}")
                if cfg.low_rate_uncertainty_m is not None:
                    run_bits.append(f"unc{cfg.low_rate_uncertainty_m:g}")
                run_bits.append("loss" if cfg.low_rate_run_on_loss else "noloss")
            if cfg.max_frames:
                run_bits.append(f"n{cfg.max_frames}")
            ref_bits = [
                cfg.dataset,
                str(cfg.sequence_id or payload.get("seq") or "all"),
                f"z{cfg.zoom}",
                cfg.reference_source,
            ]
            cfg.work_dir = DATATEST_DIR / _slugify("_".join(ref_bits))
            cfg.result_dir = DATATEST_DIR / _slugify("_".join(run_bits))
            with self.lock:
                self.run_name = cfg.result_dir.name
                self.config = {
                    "dataset": payload.get("dataset"),
                    "seq": payload.get("seq"),
                    "mode": mode,
                    "matcher": cfg.matcher,
                    "reference_source": cfg.reference_source,
                    "zoom": cfg.zoom,
                    "use_gate": cfg.use_gate,
                    "gate_select": cfg.gate_select,
                    "search_radius_m": cfg.search_radius_m,
                    "max_search_radius_m": cfg.max_search_radius_m,
                    "top_k": cfg.top_k,
                    "lightglue_verify": cfg.lightglue_verify,
                    "include_match_debug": cfg.include_match_debug,
                    "query_preprocess": cfg.query_preprocess,
                    "high_rate_gsd_m": cfg.high_rate_gsd_m,
                    "high_rate_backend": cfg.high_rate_backend,
                    "high_rate_match_interval": cfg.high_rate_match_interval,
                    "fusion_gate_k": cfg.fusion_gate_k,
                    "low_rate_every_n": cfg.low_rate_every_n,
                    "low_rate_uncertainty_m": cfg.low_rate_uncertainty_m,
                    "low_rate_run_on_loss": cfg.low_rate_run_on_loss,
                    "max_frames": cfg.max_frames,
                    "reference_run": cfg.work_dir.name,
                }
            self._set("running", f"{mode}: preparing reference cache + running…")
            # Use the full TestFlightRunner path for every mode so Atlas can
            # receive per-frame live events, including camera frames and matcher
            # debug, while the run is still in progress.
            res = run_datatest_pipeline(
                cfg,
                mode,
                should_stop=self._should_stop,
                wait_if_paused=self._wait_if_paused,
                on_event=self._on_event,
            )
            if self._should_stop():
                self._set("stopped", "stopped by user", run=cfg.result_dir.name)
                return
            cep = None if res.cep50_m is None else round(res.cep50_m)
            self._set(
                "done",
                f"done — CEP50={cep} m  ({res.evaluated_frames}/{res.n_frames} frames)",
                run=cfg.result_dir.name,
            )
        except Exception as exc:  # surface any failure to the UI
            logging.getLogger("atlas.datatest").exception("DataTest run failed")
            if self._should_stop():
                self._set("stopped", "stopped by user")
            else:
                self._set("error", f"{type(exc).__name__}: {exc}")


datatest_run_session = DataTestRunSession()


def make_datatest_html() -> str:
    """DataTest tab: Map/Test-Flight style debug UI with dataset input."""
    return DATATEST_HTML_TEMPLATE.replace("__NAV__", _nav_bar_html("datatest"))


DATATEST_HTML_TEMPLATE = r"""<!DOCTYPE html>
<html>
<head>
<title>Atlas DataTest</title>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" />
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>
  * { box-sizing: border-box; }
  body {
    margin: 0; background: #060a0d; color: #d7e3ea;
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 13px;
  }
  #wrap { display: grid; grid-template-columns: 340px 1fr; height: calc(100vh - 34px); min-height: 0; }
  #side { border-right: 1px solid #16303d; background: #0b1117; overflow-y: auto; padding: 10px; min-height: 0; }
  #main { position: relative; min-width: 0; min-height: 0; display: grid; grid-template-rows: minmax(0, 1fr) auto; }
  #map { min-height: 0; }
  h3 { color: #00e5ff; font-size: 14px; margin: 0 0 8px; }
  h4 { color: #8bc34a; font-size: 12px; margin: 10px 0 4px; }
	  .panelbox { border: 1px solid #16303d; border-radius: 5px; padding: 8px 10px; margin: 8px 0; background: #0b1117; }
	  .panelbox.inactive { opacity: 0.42; border-color: #263640; }
	  .panelbox.inactive h4 { color: #607d8b; }
	  .row.inactive { opacity: 0.42; }
	  .row { display: flex; align-items: center; gap: 6px; margin: 5px 0; }
  label, .muted { color: #8ea0aa; }
  label { flex: 0 0 76px; }
  select, input, button {
    font: inherit; border-radius: 4px; border: 1px solid #344b57;
    background: #0d1820; color: #d7e3ea; padding: 4px 7px; min-width: 0;
  }
  select, input { flex: 1; }
  input[type="checkbox"] { flex: 0 0 auto; width: 16px; height: 16px; }
  button { cursor: pointer; }
  button.primary { border-color: #00bcd4; color: #001417; background: #00bcd4; }
  button:disabled { opacity: 0.45; cursor: not-allowed; }
  .metric { color: #8ea0aa; margin: 3px 0; }
  .metric b { color: #fff; }
  .run-card {
    border: 1px solid #16303d; border-radius: 5px; padding: 7px 9px; margin: 6px 0;
    background: #0d1820; cursor: pointer;
  }
  .run-card:hover, .run-card.active { border-color: #00e5ff; background: #0e2530; }
  .run-card .t { color: #cfe1e8; font-weight: bold; }
  .run-card .m { color: #8ea0aa; font-size: 11px; margin-top: 2px; }
  .pill { display: inline-block; padding: 1px 7px; border-radius: 9px; font-size: 11px; border: 1px solid #2a3a44; }
  .pill.low { color: #00c853; border-color: #00c853; }
  .pill.high { color: #f44336; border-color: #f44336; }
  .pill.inspect { color: #ffd54f; border-color: #ffd54f; }
  .pill.err { color: #ff7043; border-color: #ff7043; }
  #transport { border-top: 1px solid #16303d; background: #0b141b; padding: 8px 10px; }
  #transport .controls { display: flex; flex-wrap: wrap; align-items: center; gap: 6px; margin-bottom: 6px; }
  #frame-label { color: #00e5ff; margin-left: auto; }
  #schedule-strip { width: 100%; height: 14px; display: block; background: #10141c; border-radius: 3px; }
  #error-canvas { width: 100%; height: 90px; display: block; background: #10141c; border-radius: 3px; margin-top: 3px; }
  #scrubber { width: 100%; margin: 6px 0 0; }
  .overlay-panel {
    position: absolute; z-index: 600; background: rgba(5,8,11,0.92);
    border: 1px solid #16303d; border-radius: 6px; padding: 8px 10px; font-size: 12px;
    max-width: 300px;
  }
  .overlay-panel.dragging { opacity: 0.92; box-shadow: 0 8px 28px rgba(0,0,0,0.6); }
  .overlay-panel.collapsed { width: auto !important; min-width: 0 !important; max-height: none !important; overflow: visible !important; }
  .overlay-panel.collapsed .panel-body { display: none; }
  .panel-title { display: flex; align-items: center; justify-content: space-between; gap: 8px; margin-bottom: 8px; cursor: move; user-select: none; touch-action: none; }
  .panel-title h3 { margin: 0; }
  .panel-collapse { background: #24323b; color: #d7e3ea; border: 1px solid #526571; border-radius: 3px; cursor: pointer; width: 22px; height: 22px; padding: 0; line-height: 1; }
  #camera-panel { left: 56px; top: 10px; width: 250px; border-color: #00bcd4; }
  #camera-frame { display: block; width: 224px; height: 224px; object-fit: contain; background: #111; border: 1px solid #444; margin: 0 auto; }
  #camera-empty { color: #777; text-align: center; padding: 72px 0; border: 1px solid #333; }
  #metrics-panel { right: 10px; top: 10px; width: 285px; border-color: #8bc34a; }
  #metrics-panel h3 { color: #8bc34a; }
  #faiss-panel { right: 10px; top: 236px; width: 285px; border-color: #ffd54f; }
  #faiss-panel h3 { color: #ffd54f; }
  #lightglue-panel { right: 10px; top: 360px; width: 430px; max-width: 430px; border-color: #8bc34a; max-height: 430px; overflow-y: auto; }
  #lightglue-panel h3 { color: #8bc34a; }
  #log-panel { left: 56px; bottom: 150px; width: 520px; max-width: 520px; border-color: #90a4ae; max-height: 320px; overflow-y: auto; }
  #log-panel h3 { color: #cfd8dc; }
  #log-list { display: flex; flex-direction: column; gap: 3px; max-height: 238px; overflow-y: auto; border-top: 1px solid #263640; margin-top: 6px; padding-top: 6px; }
  .log-entry { color: #b8c7cf; border-bottom: 1px solid rgba(255,255,255,.06); padding: 2px 0; white-space: pre-wrap; word-break: break-word; }
  .log-entry .ts { color: #78909c; }
  .log-entry.info { color: #b8c7cf; }
  .log-entry.warn { color: #ffd54f; }
  .log-entry.error { color: #ff8a80; }
  #match-viz { display: block; width: 100%; margin-top: 6px; border: 1px solid #444; border-radius: 4px; background: #111; }
  table { width: 100%; border-collapse: collapse; margin-top: 6px; font-size: 11px; }
  th, td { text-align: right; border-bottom: 1px solid #333; padding: 2px 2px; }
  th:first-child, td:first-child { text-align: left; }
</style>
</head>
<body>
__NAV__
<div id="wrap">
  <div id="side">
    <h3>DataTest Flight</h3>
    <div class="panelbox">
      <h4>Dataset Input</h4>
      <div class="row"><label>Dataset</label><select id="dssel"></select></div>
      <div class="row"><label>Part</label><select id="partsel"></select></div>
      <div class="row"><label>Reference</label><select id="r-reference-source"><option value="atlas_esri">Atlas Esri tiles</option><option value="dataset_ortho">dataset ortho</option></select></div>
    </div>
    <div class="panelbox">
      <h4>Flight Plan</h4>
      <div class="row">
        <button id="runbtn" class="primary">Start Flight</button>
      </div>
      <div class="row">
        <button id="pause-run-btn">Pause</button>
        <button id="resume-run-btn">Resume</button>
        <button id="stop-run-btn">Stop</button>
      </div>
      <div class="row"><label>Max frames</label><input id="r-maxframes" type="number" placeholder="all" min="1"></div>
      <div class="metric" id="run-status">idle</div>
      <div class="metric">Uses the selected dataset route and frame order. Replay speed is controlled in the bottom transport.</div>
    </div>
    <div class="panelbox">
      <h4>Camera Stream</h4>
      <div class="row">
        <button id="camera-start-btn" class="primary">Start Camera</button>
        <button id="camera-pause-btn">Pause Camera</button>
        <button id="camera-stop-btn">Stop Camera</button>
      </div>
      <div class="row"><label>Camera FPS</label><input id="camera-fps" type="number" value="4" min="0.2" max="60" step="0.5"></div>
    </div>
	    <div class="panelbox" id="vbn-module-panel">
	      <h4>VBN Modules</h4>
	      <div class="row"><label>Mode</label><select id="r-mode"><option value="low_rate">Low-rate only</option><option value="high_rate">High-rate only</option><option value="fusion">Fusion E2E</option></select></div>
	      <div class="row"><label>Gate</label><input type="checkbox" id="r-gate" checked><span class="muted">spatial gate</span></div>
	      <div class="row"><label>Gate Select</label><select id="r-gate-select"><option value="rank">rank</option><option value="nearest">nearest</option></select></div>
	    </div>
	    <div class="panelbox" id="low-rate-panel">
	      <h4 id="low-rate-title">Low-Rate Params</h4>
	      <div class="row"><label>LR matcher</label><select id="r-matcher"><option value="faiss">faiss</option><option value="lightglue">lightglue</option></select></div>
	      <div class="row"><label>Search m</label><input id="r-search-radius" type="number" value="2000" min="0" step="50"></div>
	      <div class="row"><label>Max Search m</label><input id="r-max-search-radius" type="number" value="3000" min="0" step="50"></div>
	      <div class="row"><label>Top-K</label><input id="r-topk" type="number" value="10" min="1" step="1"></div>
	      <div class="row"><label>Query Prep</label><input type="checkbox" id="r-query-prep"><span class="muted">square / GSD / north-up</span></div>
	      <div class="row"><label>LightGlue Viz</label><input type="checkbox" id="r-lg-viz" checked><span class="muted">match debug</span></div>
	      <div class="row"><label>LightGlue Verify</label><input type="checkbox" id="r-verify"><span class="muted">geometric verify</span></div>
	      <div class="metric" id="low-rate-note">Used by Low-rate fixes and by the first seed/correction in High-rate/Fusion modes.</div>
	    </div>
	    <div class="panelbox" id="fusion-params-panel">
	      <h4>Fusion Params</h4>
	      <div class="row" data-mode-field="fusion"><label>Low-rate 1/N</label><input id="r-low-rate-n" type="number" value="5" min="1" step="1"></div>
	      <div class="row" data-mode-field="high_rate fusion"><label>Gate k</label><input id="r-fusion-gate-k" type="number" value="8.0" min="0" step="0.5"></div>
	      <div class="row" data-mode-field="fusion"><label>Uncert m</label><input id="r-low-rate-uncert" type="number" placeholder="off" min="0" step="10"></div>
	      <div class="row" data-mode-field="fusion"><label>Run on loss</label><input type="checkbox" id="r-low-rate-on-loss" checked></div>
	      <div class="metric">Fusion E2E mode uses these to coast with high-rate and periodically correct with low-rate.</div>
	    </div>
	    <div class="panelbox" id="high-rate-panel">
	      <h4>High-Rate Params</h4>
      <div class="row"><label>HR backend</label><select id="r-hr-backend"><option value="lightglue">lightglue</option><option value="patch">patch (DINOv3)</option></select></div>
      <div class="row"><label>HR GSD m</label><input id="r-hr-gsd" type="number" placeholder="auto" min="0" step="0.1"></div>
      <div class="row"><label>HR interval</label><input id="r-hr-interval" type="number" value="5" min="1" step="1"></div>
      <div class="metric">High-rate runs on skipped/coast frames. Pure High-rate seeds from the first low-rate fix; Fusion adds periodic low-rate correction.</div>
    </div>
    <div class="panelbox">
      <h4>Map Projection</h4>
      <div class="row"><label>Camera</label><input type="checkbox" id="show-footprint" checked><span class="muted">GT footprint</span></div>
      <div class="row"><label>Output</label><input type="checkbox" id="show-est-footprint" checked><span class="muted">estimated footprint</span></div>
      <div class="row"><label>Search</label><input type="checkbox" id="show-search-area" checked><span class="muted">compare/search area</span></div>
      <div class="row"><label>Tiles</label><input type="checkbox" id="show-candidates" checked><span class="muted">candidate tile boxes</span></div>
    </div>
    <div class="panelbox" id="loaded-box">
      <h4>Loaded</h4>
      <div class="metric">Source: <b id="ld-source">-</b></div>
      <div class="metric">Frames: <b id="ld-frames">-</b></div>
      <div class="metric">Mode: <b id="ld-mode">-</b></div>
      <div class="metric">CEP50 / CEP90: <b id="ld-cep">-</b></div>
      <div class="metric">Path: <b id="ld-path">-</b></div>
    </div>
    <div class="panelbox">
      <h4>Runs</h4>
      <button id="refresh-runs">Refresh</button>
      <div id="run-list"><div class="muted">loading...</div></div>
    </div>
  </div>

  <div id="main">
    <div id="map"></div>
    <div class="overlay-panel" id="camera-panel">
      <h3>Camera Frame</h3>
      <img id="camera-frame" alt="" style="display:none;">
      <div id="camera-empty">no frame loaded</div>
    </div>
    <div class="overlay-panel" id="metrics-panel">
      <h3>Live Metrics</h3>
      <div class="metric">Status: <b id="m-status">-</b> <span id="m-pill"></span></div>
      <div class="metric">Frame: <b id="m-frame">-</b></div>
      <div class="metric">Error: <b id="m-error">-</b></div>
      <div class="metric">Mean: <b id="m-mean">-</b></div>
      <div class="metric">CEP50: <b id="m-cep50">-</b></div>
      <div class="metric">CEP90: <b id="m-cep90">-</b></div>
      <div class="metric">Valid / held: <b id="m-vh">0 / 0</b></div>
      <div class="metric">Schedule: <b id="m-sched">-</b></div>
      <div class="metric">Uncertainty: <b id="m-unc">-</b></div>
      <div class="metric">GT: <b id="m-gt">-</b></div>
      <div class="metric">Estimate: <b id="m-est">-</b></div>
    </div>
    <div class="overlay-panel" id="faiss-panel">
      <h3>FAISS Retrieval</h3>
      <div id="faiss-results"><div class="muted">no candidates</div></div>
    </div>
    <div class="overlay-panel" id="lightglue-panel">
      <h3>LightGlue Matches</h3>
      <div class="metric">Status: <b id="lg-status">off</b></div>
      <div class="metric">Matches / inliers: <b id="lg-mi">-</b></div>
      <div class="metric">Score: <b id="lg-score">-</b></div>
      <div id="lg-verify"></div>
      <div id="match-wrap" style="display:none;"><img id="match-viz" alt=""></div>
    </div>
    <div class="overlay-panel collapsed" id="log-panel">
      <h3>Logs</h3>
      <button id="log-clear-btn">Clear</button>
      <div id="log-list"><div class="log-entry info"><span class="ts">--:--:--</span> DataTest UI ready</div></div>
    </div>
    <div id="transport">
      <div class="controls">
        <button onclick="seekTo(0)">|&#9664;</button>
        <button onclick="step(-1)">&#9664; Step</button>
        <button id="btn-play" class="primary" onclick="togglePlay()">Play</button>
        <button onclick="step(1)">Step &#9654;</button>
        <button onclick="seekTo(nFrames-1)">&#9654;|</button>
        <label class="muted">Speed</label>
        <select id="speed-select" style="flex:0"><option value="0.5">0.5x</option><option value="1" selected>1x</option><option value="2">2x</option><option value="4">4x</option></select>
        <label class="muted">FPS</label>
        <input id="play-fps" type="number" value="4" min="0.2" max="60" step="0.5" style="flex:0 0 64px;">
        <span id="frame-label">no dataset loaded</span>
      </div>
      <canvas id="schedule-strip" height="14"></canvas>
      <canvas id="error-canvas" height="90"></canvas>
      <input type="range" id="scrubber" min="0" max="0" value="0" step="1" oninput="onScrub(this.value)">
    </div>
  </div>
</div>

<script>
var DS=null, PART=null, runPoll=null, livePoll=null, liveDisplayTimer=null, liveNext=0, currentRun=null, currentBbox=null, liveActive=false, liveInputPreview=false;
var cameraTimer=null, cameraStreamActive=false, cameraStreamPaused=false, cameraLoading=false, cameraStreamToken=0;
var map=null, refTileLayer=null, frameIndex=[], routeIndex=[], nFrames=0, curIndex=0, playing=false, playTimer=null;
var trueMarker=null, estimatedMarker=null, footprintLayer=null, estimatedFootprintLayer=null, compareAreaLayer=null, errorLine=null, fullTrackLayer=null, routeLayer=null, trailLayer=null, candidateLayer=null;
var showProj={footprint:true, estFootprint:true, searchArea:true, candidates:true};
var lastRunStatusText='';

function $(id){return document.getElementById(id);}
function addLog(level,msg){
  var list=$('log-list'); if(!list)return;
  var row=document.createElement('div'), ts=new Date().toLocaleTimeString();
  row.className='log-entry '+(level||'info');
  row.innerHTML='<span class="ts">'+ts+'</span> '+String(msg);
  list.appendChild(row);
  while(list.children.length>300)list.removeChild(list.firstChild);
  list.scrollTop=list.scrollHeight;
}
function setRunStatus(msg,level){
  $('run-status').textContent=msg;
  if(msg!==lastRunStatusText){
    lastRunStatusText=msg;
    addLog(level||((String(msg).toLowerCase().indexOf('error')>=0||String(msg).toLowerCase().indexOf('fail')>=0)?'error':'info'),msg);
  }
}
window.addEventListener('error',function(e){addLog('error','JS error: '+e.message);});
window.addEventListener('unhandledrejection',function(e){addLog('error','Promise rejection: '+(e.reason&&e.reason.message?e.reason.message:e.reason));});
function fmtMeters(v){ if(v===null||v===undefined||!isFinite(v)) return '-'; return v>=1000?(v/1000).toFixed(2)+' km':v.toFixed(1)+' m'; }
function coord(p){ return p ? (p.lat.toFixed(6)+', '+p.lon.toFixed(6)) : '-'; }
function arrPos(a){ return a ? {lat:Number(a[0]), lon:Number(a[1])} : null; }
function errColor(e){ if(e==null)return '#9e9e9e'; if(e<=200)return '#00c853'; if(e<=1000)return '#ff9800'; return '#f44336'; }
function sourceClass(ev){ if(!ev.estimated_position) return 'inspect'; if(ev.low_rate_ran===false || ev.status==='coast_predicted' || ev.schedule_reason==='coast') return 'high'; return 'low'; }
function tileBounds(lat, lon, z){ var n=Math.pow(2,z), xt=Math.floor((lon+180)/360*n), lr=lat*Math.PI/180, yt=Math.floor((1-Math.asinh(Math.tan(lr))/Math.PI)/2*n); function lonAt(x){return x/n*360-180;} function latAt(y){return Math.atan(Math.sinh(Math.PI*(1-2*y/n)))*180/Math.PI;} return {north:latAt(yt),south:latAt(yt+1),west:lonAt(xt),east:lonAt(xt+1)}; }
function haversineM(a,b,c,d){ var R=6371000, r=Math.PI/180, dLat=(c-a)*r, dLon=(d-b)*r; var x=Math.sin(dLat/2)**2+Math.cos(a*r)*Math.cos(c*r)*Math.sin(dLon/2)**2; return 2*R*Math.asin(Math.sqrt(x)); }
function offsetLatLon(lat, lon, eastM, northM){ var R=6371000, rr=Math.PI/180, dLat=(northM/R)/rr, cosLat=Math.max(1e-9,Math.cos(lat*rr)); var dLon=(eastM/(R*cosLat))/rr; return {lat:lat+dLat, lon:lon+dLon}; }
function cameraFootprint(lat, lon, altM, fovDeg, headingDeg){
  var side=2*(altM||466)*Math.tan((fovDeg||60)*Math.PI/360), half=side/2, h=(headingDeg||0)*Math.PI/180;
  return [[-half,half],[half,half],[half,-half],[-half,-half]].map(function(c){
    var right=c[0], forward=c[1];
    var east=right*Math.cos(h)+forward*Math.sin(h), north=-right*Math.sin(h)+forward*Math.cos(h);
    return offsetLatLon(lat,lon,east,north);
  });
}
function ensureFootprints(ev){
  var alt=ev.alt_m || (ev.true_position&&ev.true_position.alt_m) || 466;
  var heading=ev.heading_deg || (ev.true_position&&ev.true_position.heading_deg) || 0;
  if(ev.true_position && (!ev.footprint || !ev.footprint.length)){
    ev.footprint=cameraFootprint(ev.true_position.lat,ev.true_position.lon,alt,60,heading);
  }
  if(ev.estimated_position && (!ev.estimated_footprint || !ev.estimated_footprint.length)){
    ev.estimated_footprint=cameraFootprint(ev.estimated_position.lat,ev.estimated_position.lon,alt,60,heading);
  }
  return ev;
}
function markerIcon(color){ return L.divIcon({className:'', html:'<div style="width:14px;height:14px;border-radius:50%;background:'+color+';border:2px solid #111;box-shadow:0 0 0 2px rgba(255,255,255,.75);"></div>', iconSize:[18,18], iconAnchor:[9,9]}); }
function squareIcon(color){ return L.divIcon({className:'', html:'<div style="width:13px;height:13px;background:'+color+';border:2px solid #111;box-shadow:0 0 0 2px rgba(255,255,255,.75);"></div>', iconSize:[18,18], iconAnchor:[9,9]}); }

function normalizeCandidates(cands){
  return (cands||[]).map(function(c,i){
    if(Array.isArray(c)) return {lat:Number(c[0]), lon:Number(c[1]), rank:i+1};
    return {lat:Number(c.lat), lon:Number(c.lon), rank:c.rank==null?i+1:c.rank, tile_id:c.tile_id, distance:c.distance, score:c.score};
  }).filter(function(c){return isFinite(c.lat)&&isFinite(c.lon);});
}
function normalizeInspectPoint(p,total){
  return {frame_index:p.i, total_frames:total, t_sec:p.i, matcher:'inspect', status:'raw_frame',
    true_position:arrPos(p.gt), estimated_position:null, footprint:[], estimated_footprint:null,
    error_m:null, candidates:[], zoom:null, low_rate_ran:false, schedule_reason:'inspect',
    frame_url:'/datatest/rawframe?dataset='+encodeURIComponent(DS)+'&seq='+encodeURIComponent(PART)+'&i='+p.i,
    alt_m:p.alt, heading_deg:p.heading};
}
function normalizeReplayPoint(p,total,run){
  var ev=p.event||{};
  ev.frame_index = ev.frame_index==null ? (p.frame_index==null?p.i:p.frame_index) : ev.frame_index;
  ev.total_frames = ev.total_frames==null ? total : ev.total_frames;
  ev.t_sec = ev.t_sec==null ? (p.t_sec==null?p.i:p.t_sec) : ev.t_sec;
  ev.matcher = ev.matcher || 'datatest';
  ev.status = ev.status || p.status || '';
  ev.true_position = ev.true_position || arrPos(p.gt);
  ev.estimated_position = ev.estimated_position || arrPos(p.est);
  ev.error_m = ev.error_m==null ? p.err : ev.error_m;
  ev.footprint = ev.footprint || [];
  ev.estimated_footprint = ev.estimated_footprint || null;
  ev.candidates = normalizeCandidates(ev.candidates || p.cand);
  ev.low_rate_ran = ev.low_rate_ran === undefined ? true : ev.low_rate_ran;
  ev.schedule_reason = ev.schedule_reason || (ev.low_rate_ran===false?'coast':'periodic');
  ev.frame_url = '/datatest/frame?run='+encodeURIComponent(run)+'&i='+p.i;
  return ev;
}
function normalizeLiveEvent(ev){
  ev.candidates = normalizeCandidates(ev.candidates || []);
  ev.footprint = ev.footprint || [];
  ev.estimated_footprint = ev.estimated_footprint || null;
  ev.low_rate_ran = ev.low_rate_ran === undefined ? true : ev.low_rate_ran;
  ev.schedule_reason = ev.schedule_reason || (ev.low_rate_ran===false?'coast':'periodic');
  return ev;
}

function routePoints(){
  var source=routeIndex.length?routeIndex:frameIndex;
  return source.map(function(e){return e.true_position?[e.true_position.lat,e.true_position.lon]:null;}).filter(Boolean);
}
function drawFullRoute(){
  if(!map)return;
  if(routeLayer){map.removeLayer(routeLayer);routeLayer=null;}
  routeLayer=L.layerGroup().addTo(map);
  fullTrackLayer=null;
  var track=routePoints();
  if(track.length){
    fullTrackLayer=L.polyline(track,{color:'#00ff7f',weight:4,opacity:.95}).addTo(routeLayer).bindTooltip('dataset GT route');
    L.circleMarker(track[0],{radius:5,color:'#001',weight:2,fillColor:'#00ff7f',fillOpacity:1}).addTo(routeLayer).bindTooltip('route start');
    L.circleMarker(track[track.length-1],{radius:5,color:'#001',weight:2,fillColor:'#ffeb3b',fillOpacity:1}).addTo(routeLayer).bindTooltip('route end');
  }
}
function setupMap(bbox, tileUrl, zoom){
  if(map){ map.remove(); }
  var b=bbox||[0,0,0,0], rb=L.latLngBounds([[b[0],b[2]],[b[1],b[3]]]);
  map=L.map('map',{preferCanvas:true});
  L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}',{maxZoom:19,attribution:'Esri'}).addTo(map);
  if(tileUrl){ refTileLayer=L.tileLayer(tileUrl,{minNativeZoom:zoom,maxNativeZoom:zoom,maxZoom:19,bounds:rb,noWrap:true,opacity:.95}).addTo(map); }
  L.control.layers(null, refTileLayer?{'DataTest reference tiles':refTileLayer}:{}, {collapsed:true, position:'topright'}).addTo(map);
  map.fitBounds(rb, {padding:[36,36], maxZoom:16});
  L.rectangle(rb,{color:'#2196f3',weight:1,fill:false,dashArray:'4'}).addTo(map);
  drawFullRoute();
  trailLayer=L.polyline([],{color:'#00e676',weight:3,opacity:.9}).addTo(map);
  candidateLayer=L.layerGroup().addTo(map);
  trueMarker=null; estimatedMarker=null; footprintLayer=null; estimatedFootprintLayer=null; compareAreaLayer=null; errorLine=null;
  $('scrubber').max=Math.max(0,nFrames-1); $('scrubber').value=0;
  setTimeout(function(){map.invalidateSize();},100);
}

function selectedCandidateIndex(ev){
  var est=ev.estimated_position, cands=ev.candidates||[];
  if(!est||!cands.length)return -1;
  var best=-1, bestD=Infinity;
  cands.forEach(function(c,i){var d=haversineM(est.lat,est.lon,c.lat,c.lon); if(d<bestD){bestD=d;best=i;}});
  return best;
}
function renderFaissPanel(ev){
  var cands=ev.candidates||[], el=$('faiss-results');
  if(!cands.length){el.innerHTML='<div class="muted">no candidates</div>';return;}
  var truth=ev.true_position, sel=selectedCandidateIndex(ev), minI=-1, minE=Infinity;
  var diag=ev.matcher_debug&&ev.matcher_debug.retrieval;
  var html='';
  if(diag){
    html+='<div class="muted" style="margin-bottom:4px;">GT nearest tile: '+(diag.gt_nearest_tile_id==null?'-':diag.gt_nearest_tile_id)+' · rank '+(diag.gt_nearest_rank==null?'out':diag.gt_nearest_rank)+' · best top-K err '+(diag.topk_best_error_m==null?'-':Number(diag.topk_best_error_m).toFixed(0)+'m')+'</div>';
  }
  html+='<table><thead><tr><th>rk</th><th>tile</th><th>dist</th><th>score</th><th>err</th></tr></thead><tbody>';
  cands.slice(0,10).forEach(function(c,i){
    var e=truth?haversineM(truth.lat,truth.lon,c.lat,c.lon):null; if(e!=null&&e<minE){minE=e;minI=i;}
    var st=i===sel?' style="color:#00e676;font-weight:600;"':'';
    html+='<tr'+st+'><td>'+(c.rank||i+1)+(i===minI?' ✓':'')+'</td><td>'+(c.tile_id==null?'-':c.tile_id)+'</td><td>'+(c.distance==null?'-':Number(c.distance).toFixed(4))+'</td><td>'+(c.score==null?'-':Number(c.score).toFixed(3))+'</td><td>'+(e==null?'-':e.toFixed(0))+'</td></tr>';
  });
  el.innerHTML=html+'</tbody></table>';
}
function renderVerifyTable(debug){
  var el=$('lg-verify'), v=debug&&debug.verify, checks=v&&v.checks;
  if(!checks||!checks.length){el.innerHTML='';return;}
  var html='<div class="muted">verify '+(v.accepted||0)+'/'+(v.checked||checks.length)+' accepted</div><table><thead><tr><th>rk</th><th>tile</th><th>inl</th><th>score</th><th>status</th></tr></thead><tbody>';
  checks.forEach(function(c){var ok=c.accepted, col=ok?'#00e676':'#ff7043'; html+='<tr style="color:'+col+'"><td>'+c.rank+'</td><td>'+(c.source_id==null?'-':c.source_id)+'</td><td>'+c.n_inliers+'</td><td>'+Number(c.score||0).toFixed(3)+'</td><td>'+(ok?'✓':'× '+(c.reason||''))+'</td></tr>';});
  el.innerHTML=html+'</tbody></table>';
}
function showMatchViz(debug){ var wrap=$('match-wrap'), img=$('match-viz'); if(!debug||!debug.match_viz_b64){wrap.style.display='none';return;} img.src='data:image/'+(debug.match_viz_format||'jpeg')+';base64,'+debug.match_viz_b64; wrap.style.display='block'; }

function drawEvent(ev){
  if(!map||!ev)return;
  ev=ensureFootprints(ev);
  if(footprintLayer){map.removeLayer(footprintLayer);footprintLayer=null;}
  if(compareAreaLayer){map.removeLayer(compareAreaLayer);compareAreaLayer=null;}
  if(estimatedFootprintLayer){map.removeLayer(estimatedFootprintLayer);estimatedFootprintLayer=null;}
  if(showProj.footprint&&ev.footprint&&ev.footprint.length){ footprintLayer=L.polygon(ev.footprint.map(function(p){return[p.lat,p.lon];}),{color:'#00e5ff',weight:2,fillColor:'#00e5ff',fillOpacity:.12}).addTo(map).bindTooltip('camera footprint');}
  var debug=ev.matcher_debug||{}, bounds=debug.mosaic_crop_bounds;
  if(showProj.searchArea&&bounds&&bounds.polygon&&bounds.polygon.length){ compareAreaLayer=L.polygon(bounds.polygon.map(function(p){return[p.lat,p.lon];}),{color:'#ffd54f',weight:2,fillColor:'#ffd54f',fillOpacity:.14}).addTo(map).bindTooltip('search area');}
  if(ev.true_position){var t=[ev.true_position.lat,ev.true_position.lon]; if(!trueMarker)trueMarker=L.marker(t,{icon:markerIcon('#00e676')}).addTo(map).bindTooltip('truth'); else trueMarker.setLatLng(t);}
  var cls=sourceClass(ev), col=cls==='high'?'#f44336':'#00c853';
  if(ev.estimated_position){var e=[ev.estimated_position.lat,ev.estimated_position.lon]; if(estimatedMarker)map.removeLayer(estimatedMarker); estimatedMarker=(cls==='high'?L.circleMarker(e,{radius:7,color:'#111',weight:2,fillColor:col,fillOpacity:.95}):L.marker(e,{icon:squareIcon(col)})).addTo(map).bindTooltip(cls==='high'?'HIGH high_rate':'LOW low_rate'); if(ev.true_position){if(errorLine)map.removeLayer(errorLine); errorLine=L.polyline([[ev.true_position.lat,ev.true_position.lon],e],{color:col,weight:2,dashArray:'5,5'}).addTo(map);}}
  else { if(estimatedMarker){map.removeLayer(estimatedMarker);estimatedMarker=null;} if(errorLine){map.removeLayer(errorLine);errorLine=null;} }
  if(showProj.estFootprint&&ev.estimated_footprint&&ev.estimated_footprint.length){ estimatedFootprintLayer=L.polygon(ev.estimated_footprint.map(function(p){return[p.lat,p.lon];}),{color:'#ff4da6',weight:2,fillColor:'#ff4da6',fillOpacity:.12}).addTo(map).bindTooltip('matched footprint');}
  candidateLayer.clearLayers(); var sel=selectedCandidateIndex(ev);
  if(showProj.candidates)(ev.candidates||[]).slice(0,5).forEach(function(c,i){var cc=i===sel?'#00e676':'#c9a227'; if(ev.zoom!=null){var b=tileBounds(c.lat,c.lon,ev.zoom); L.rectangle([[b.south,b.west],[b.north,b.east]],{color:cc,weight:i===sel?2:1,fillColor:cc,fillOpacity:i===sel?.20:.07}).addTo(candidateLayer);} L.circleMarker([c.lat,c.lon],{radius:3,color:cc,fillColor:cc,fillOpacity:.9,weight:1}).addTo(candidateLayer);});
  trailLayer.setLatLngs(frameIndex.slice(0,curIndex+1).map(function(x){return x.true_position?[x.true_position.lat,x.true_position.lon]:null;}).filter(Boolean));
  if(ev.camera_frame_b64){$('camera-frame').src='data:image/'+(ev.camera_frame_format||'jpeg')+';base64,'+ev.camera_frame_b64;}
  else if(ev.frame_url){$('camera-frame').src=ev.frame_url+'&_='+curIndex;}
  $('camera-frame').style.display=(ev.camera_frame_b64||ev.frame_url)?'block':'none'; $('camera-empty').style.display=(ev.camera_frame_b64||ev.frame_url)?'none':'block';
  renderMetrics(ev); renderFaissPanel(ev); renderVerifyTable(debug); showMatchViz(debug);
  $('lg-status').textContent=ev.matcher_debug?'on':'matcher is '+(ev.matcher||'-');
  $('lg-mi').textContent=(debug.n_matches==null?'-':debug.n_matches)+' / '+(debug.n_inliers==null?'-':debug.n_inliers);
  $('lg-score').textContent=debug.score==null?'-':Number(debug.score).toFixed(3);
}
function renderMetrics(ev){
  var seen=frameIndex.slice(0,curIndex+1), errs=seen.map(function(x){return x.error_m;}).filter(function(x){return x!=null;}).sort(function(a,b){return a-b;});
  var mean=errs.length?errs.reduce(function(a,b){return a+b;},0)/errs.length:null, cep50=errs.length?errs[Math.floor(errs.length*.5)]:null, cep90=errs.length?errs[Math.min(errs.length-1,Math.floor(errs.length*.9))]:null;
  $('m-status').textContent=ev.status||'-'; $('m-pill').innerHTML='<span class="pill '+sourceClass(ev)+'">'+sourceClass(ev)+'</span>';
  $('m-frame').textContent=(curIndex+1)+' / '+nFrames; $('m-error').textContent=fmtMeters(ev.error_m); $('m-mean').textContent=fmtMeters(mean); $('m-cep50').textContent=fmtMeters(cep50); $('m-cep90').textContent=fmtMeters(cep90);
  $('m-vh').textContent=errs.length+' / '+seen.filter(function(x){return x.estimated_position==null&&x.status!=='raw_frame';}).length;
  $('m-sched').textContent=ev.schedule_reason||'-'; $('m-unc').textContent=fmtMeters(ev.uncertainty_m);
  $('m-gt').textContent=coord(ev.true_position); $('m-est').textContent=coord(ev.estimated_position);
  var label='#'+((ev.frame_index==null?curIndex:ev.frame_index)+1)+' / '+nFrames+' · '+(ev.status||'-')+' · err '+fmtMeters(ev.error_m);
  $('frame-label').textContent=label;
  var camTitle=$('camera-panel').querySelector('.panel-title h3');
  if(camTitle)camTitle.textContent='Camera Frame  '+label;
}
function drawScheduleStrip(){
  var c=$('schedule-strip'); c.width=c.clientWidth||700; var ctx=c.getContext('2d'), W=c.width,H=c.height; ctx.clearRect(0,0,W,H); if(!nFrames)return; var bw=W/nFrames;
  frameIndex.forEach(function(f,i){var cls=sourceClass(f); ctx.fillStyle=f.status==='raw_frame'?'#ffd54f':(cls==='high'?'#f44336':'#00bcd4'); ctx.fillRect(i*bw,0,Math.max(1,bw),H);});
  ctx.fillStyle='#fff'; ctx.fillRect(curIndex*bw,0,Math.max(1,bw),H);
}
function drawErrorCurve(){
  var c=$('error-canvas'); c.width=c.clientWidth||700; var ctx=c.getContext('2d'), W=c.width,H=c.height; ctx.clearRect(0,0,W,H); ctx.fillStyle='#10141c'; ctx.fillRect(0,0,W,H); if(!nFrames)return;
  var mx=1; frameIndex.forEach(function(f){if(f.error_m!=null&&f.error_m>mx)mx=f.error_m;}); ctx.fillStyle='#7a8aa5'; ctx.font='10px monospace'; ctx.fillText(mx.toFixed(0)+'m',4,11);
  ctx.strokeStyle='#00e5ff'; ctx.beginPath(); var started=false; frameIndex.forEach(function(f,i){if(f.error_m==null){started=false;return;} var x=i/(Math.max(1,nFrames-1))*(W-12)+8, y=H-5-(f.error_m/mx)*(H-18); if(!started){ctx.moveTo(x,y);started=true;}else ctx.lineTo(x,y);}); ctx.stroke();
  var cx=curIndex/(Math.max(1,nFrames-1))*(W-12)+8; ctx.strokeStyle='#fff'; ctx.beginPath(); ctx.moveTo(cx,0); ctx.lineTo(cx,H); ctx.stroke();
}
function showFrame(i){ if(!nFrames)return; curIndex=Math.max(0,Math.min(nFrames-1,Number(i)||0)); $('scrubber').value=curIndex; drawScheduleStrip(); drawErrorCurve(); drawEvent(frameIndex[curIndex]); maybeLoadFullEvent(curIndex); }
function maybeLoadFullEvent(i){
  // Replay responses ship compact events (no b64 debug images); fetch the full
  // event for the displayed frame on demand so the match-viz panels still work.
  var ev=frameIndex[i];
  if(liveActive||!currentRun||!ev||ev._full||ev._fullPending)return;
  ev._fullPending=true;
  fetch('/api/datatest/replay_event?run='+encodeURIComponent(currentRun)+'&i='+i).then(function(r){return r.json();}).then(function(d){
    var cur=frameIndex[i]; if(!cur)return; cur._fullPending=false;
    if(d&&d.event){
      var full=d.event;
      if(full.matcher_debug)cur.matcher_debug=full.matcher_debug;
      if(full.camera_frame_b64){cur.camera_frame_b64=full.camera_frame_b64;cur.camera_frame_format=full.camera_frame_format;}
      cur._full=true;
      if(i===curIndex)drawEvent(cur);
    }
  }).catch(function(){var cur=frameIndex[i]; if(cur)cur._fullPending=false;});
}
function playbackDelayMs(){
  var sp=Number($('speed-select').value)||1, fps=Number($('play-fps').value)||4;
  fps=Math.max(0.2,Math.min(60,fps));
  return (1000/fps)/sp;
}
function cameraDelayMs(){
  var fps=Number($('camera-fps').value)||4;
  fps=Math.max(0.2,Math.min(60,fps));
  return 1000/fps;
}
function onScrub(v){ stopPlay(); stopLiveDisplay(); stopCameraStream(false); showFrame(Number(v)); } function seekTo(i){ stopPlay(); stopLiveDisplay(); stopCameraStream(false); showFrame(i); } function step(d){ stopPlay(); stopLiveDisplay(); stopCameraStream(false); showFrame(curIndex+d); }
function togglePlay(){ playing?stopPlay():startPlay(); } function startPlay(){ if(!nFrames)return; stopLiveDisplay(); stopCameraStream(false); playing=true; $('btn-play').textContent='Pause'; tickPlay(); } function stopPlay(){ playing=false; if(playTimer){clearTimeout(playTimer);playTimer=null;} $('btn-play').textContent='Play'; }
function tickPlay(){
  if(!playing)return;
  if(curIndex>=nFrames-1){stopPlay();return;}
  showFrame(curIndex+1);
  playTimer=setTimeout(tickPlay,playbackDelayMs());
}

function stopCameraTimer(){
  if(cameraTimer){clearTimeout(cameraTimer);cameraTimer=null;}
}
function cameraFrameUrl(i){
  var ev=frameIndex[i];
  if(!ev||!ev.frame_url)return null;
  return ev.frame_url+'&_='+i;
}
async function startCameraStream(){
  if(liveActive){setRunStatus('Stop the running flight before starting raw camera stream.','warn');return;}
  var d=await inspectDataset();
  if(!d)return;
  stopPlay();
  stopCameraTimer();
  cameraStreamToken++;
  cameraLoading=false;
  cameraStreamActive=true;
  cameraStreamPaused=false;
  $('camera-pause-btn').textContent='Pause Camera';
  applyDataset(d,d._events,null,null,d.dataset+' / '+d.sequence_id,'camera stream');
  $('ld-path').textContent='raw dataset frames only';
  setRunStatus('camera stream: running @ '+(Number($('camera-fps').value)||4)+' FPS target');
  tickCameraStream();
}
function pauseCameraStream(){
  if(!cameraStreamActive)return;
  cameraStreamPaused=!cameraStreamPaused;
  $('camera-pause-btn').textContent=cameraStreamPaused?'Resume Camera':'Pause Camera';
  setRunStatus('camera stream: '+(cameraStreamPaused?'paused':'running @ '+(Number($('camera-fps').value)||4)+' FPS target'));
  if(!cameraStreamPaused)tickCameraStream();
}
function stopCameraStream(reset){
  stopCameraTimer();
  cameraStreamToken++;
  cameraLoading=false;
  if(cameraStreamActive||cameraStreamPaused){
    cameraStreamActive=false;
    cameraStreamPaused=false;
    $('camera-pause-btn').textContent='Pause Camera';
    setRunStatus('camera stream: stopped');
    if(reset!==false&&nFrames)showFrame(0);
  }
}
function tickCameraStream(){
  stopCameraTimer();
  if(!cameraStreamActive||cameraStreamPaused||cameraLoading)return;
  if(curIndex>=nFrames-1){stopCameraStream(false);return;}
  var next=curIndex+1, token=cameraStreamToken, started=performance.now(), url=cameraFrameUrl(next);
  if(!url){
    showFrame(next);
    cameraTimer=setTimeout(tickCameraStream,cameraDelayMs());
    return;
  }
  cameraLoading=true;
  var img=new Image();
  function finish(ok){
    if(token!==cameraStreamToken)return;
    cameraLoading=false;
    if(!cameraStreamActive||cameraStreamPaused)return;
    if(ok)showFrame(next);
    var wait=Math.max(0,cameraDelayMs()-(performance.now()-started));
    cameraTimer=setTimeout(tickCameraStream,wait);
  }
  img.onload=function(){finish(true);};
  img.onerror=function(){finish(false);};
  img.src=url;
}

function applyDataset(d, events, tileUrl, zoom, sourceLabel, modeLabel){
  stopPlay(); stopLiveDisplay(); frameIndex=events; nFrames=events.length; curIndex=0;
  routeIndex=d._routeEvents||events;
  currentBbox=d.bbox || currentBbox;
  $('ld-source').textContent=sourceLabel; $('ld-frames').textContent=nFrames; $('ld-mode').textContent=modeLabel||'-';
  $('ld-cep').textContent=(d.cep50_m==null?'-':fmtMeters(d.cep50_m))+' / '+(d.cep90_m==null?'-':fmtMeters(d.cep90_m));
  $('ld-path').textContent=d.run||'-'; setupMap(d.bbox,tileUrl,zoom); $('scrubber').max=Math.max(0,nFrames-1); showFrame(0);
}
async function inspectDataset(){
  if(!DS||!PART)return null;
  var d=await (await fetch('/api/datatest/inspect?dataset='+encodeURIComponent(DS)+'&seq='+encodeURIComponent(PART))).json();
  if(d.error){setRunStatus(d.error,'error');return null;}
  d._events=(d.points||[]).map(function(p){return normalizeInspectPoint(p,d.n_frames||0);});
  d._routeEvents=d._events;
  return d;
}
async function loadDatasetRoute(dataset, seq){
  var d=await (await fetch('/api/datatest/inspect?dataset='+encodeURIComponent(dataset)+'&seq='+encodeURIComponent(seq))).json();
  if(d.error)return;
  routeIndex=(d.points||[]).map(function(p){return normalizeInspectPoint(p,d.n_frames||0);});
  drawFullRoute();
}
async function startInputPreview(){
  var d=await inspectDataset();
  if(!d||!liveActive)return;
  liveInputPreview=true;
  applyDataset(d,d._events,null,null,d.dataset+' / '+d.sequence_id,'camera input preview');
  $('ld-path').textContent='waiting for backend frames';
  $('frame-label').textContent='camera input ready; waiting for backend frame 1';
}
function bboxFromEvents(events){
  var pts=events.map(function(e){return e.true_position;}).filter(Boolean);
  if(!pts.length)return null;
  var lats=pts.map(function(p){return p.lat;}), lons=pts.map(function(p){return p.lon;});
  var latMin=Math.min.apply(null,lats), latMax=Math.max.apply(null,lats), lonMin=Math.min.apply(null,lons), lonMax=Math.max.apply(null,lons);
  var padLat=Math.max(0.002,(latMax-latMin)*0.25), padLon=Math.max(0.002,(lonMax-lonMin)*0.25);
  return [latMin-padLat, latMax+padLat, lonMin-padLon, lonMax+padLon];
}
function startLiveView(){
  stopPlay();
  stopLiveDisplay();
  stopCameraStream(false);
  liveActive=true;
  liveInputPreview=false;
  frameIndex=[]; nFrames=0; curIndex=0; liveNext=0;
  $('ld-source').textContent=(DS||'-')+' / '+(PART||'-');
  $('ld-frames').textContent='0';
  $('ld-mode').textContent=$('r-mode').value+' live';
  $('ld-cep').textContent='- / -';
  $('ld-path').textContent='running...';
  if(currentBbox) setupMap(currentBbox,null,null);
  $('frame-label').textContent='waiting for first live frame...';
  startInputPreview();
  if(livePoll) clearInterval(livePoll);
  livePoll=setInterval(pollLive,700);
  pollLive();
}
function stopLivePoll(){
  if(livePoll){clearInterval(livePoll);livePoll=null;}
}
function stopLiveDisplay(){
  if(liveDisplayTimer){clearTimeout(liveDisplayTimer);liveDisplayTimer=null;}
}
function scheduleLiveDisplay(delay){
  if(liveDisplayTimer||!nFrames)return;
  liveDisplayTimer=setTimeout(tickLiveDisplay,delay==null?playbackDelayMs():delay);
}
function tickLiveDisplay(){
  liveDisplayTimer=null;
  if(!nFrames)return;
  if(curIndex<nFrames-1){
    showFrame(curIndex+1);
    scheduleLiveDisplay();
  }
}
function updateRunControls(state){
  state=state||{};
  var status=state.status||'idle';
  var running=status==='running';
  var active=running||status==='stopping';
  var paused=!!state.paused;
  var stopping=!!state.stop_requested || /stopping|stop requested/i.test(state.message||'');
  $('runbtn').disabled=active;
  $('pause-run-btn').disabled=!running||paused||stopping;
  $('resume-run-btn').disabled=!running||!paused||stopping;
  $('stop-run-btn').disabled=!active||stopping;
}
function pollLive(){
  fetch('/api/datatest/run/live?since='+liveNext).then(function(r){return r.json();}).then(function(d){
    setRunStatus('run: '+d.status+(d.message?' - '+d.message:''));
    updateRunControls(d);
    var events=(d.events||[]).map(normalizeLiveEvent);
    if(events.length){
      var hadFrames=nFrames>0;
      if(liveInputPreview){
        stopPlay();
        stopLiveDisplay();
        frameIndex=[]; nFrames=0; curIndex=0;
        hadFrames=false;
        liveInputPreview=false;
      }
      events.forEach(function(ev){frameIndex.push(ev);});
      liveNext=d.next==null?frameIndex.length:d.next;
      nFrames=frameIndex.length;
      if(d.latest_event){
        var li=liveNext-1;
        if(li>=0&&li<frameIndex.length){
          var fe=normalizeLiveEvent(d.latest_event);
          if(frameIndex[li]&&frameIndex[li].frame_url&&!fe.frame_url)fe.frame_url=frameIndex[li].frame_url;
          frameIndex[li]=fe;
        }
      }
      if(!map){
        var liveBbox=currentBbox||bboxFromEvents(frameIndex);
        if(liveBbox)setupMap(liveBbox,null,null);
      }
      $('ld-frames').textContent=nFrames;
      $('ld-path').textContent=d.run||'running...';
      $('scrubber').max=Math.max(0,nFrames-1);
      if(!hadFrames)showFrame(0);
      scheduleLiveDisplay();
    }
    if(d.metrics){
      $('ld-cep').textContent=(d.metrics.cep50_m==null?'-':fmtMeters(d.metrics.cep50_m))+' / '+(d.metrics.cep90_m==null?'-':fmtMeters(d.metrics.cep90_m));
    }
    if(d.status==='done'||d.status==='error'||d.status==='stopped'){
      stopLivePoll();
      liveActive=false;
      updateRunControls(d);
      fillRuns();
      if(!frameIndex.length&&d.run)loadRun(d.run);
      else scheduleLiveDisplay();
    }
  }).catch(function(){});
}
async function loadInspect(){
  if(liveActive)return;
  var d=await inspectDataset();
  if(liveActive)return;
  if(!d)return;
  applyDataset(d,d._events,null,null,d.dataset+' / '+d.sequence_id,'inspect');
  addLog('info','loaded inspect data: '+d.dataset+' / '+d.sequence_id+' ('+d.n_frames+' frames)');
}
async function loadRun(run){
  currentRun=run; var d=await (await fetch('/api/datatest/replay?run='+encodeURIComponent(run))).json();
  if(d.error){setRunStatus(d.error,'error');return;}
  var events=(d.points||[]).map(function(p){return normalizeReplayPoint(p,d.n_frames||0,run);});
  applyDataset(d,events,'/datatest/tiles/'+encodeURIComponent(run)+'/{z}/{x}/{y}.png',d.zoom,d.dataset+' / '+d.sequence_id,d.mode||'replay');
  loadDatasetRoute(d.dataset,d.sequence_id);
  document.querySelectorAll('.run-card').forEach(function(n){n.classList.toggle('active',n.dataset.run===run);});
}
async function fillParts(){
  var r=await (await fetch('/api/datatest/parts?dataset='+encodeURIComponent(DS))).json(), sel=$('partsel'); sel.innerHTML='';
  (r.parts||[]).forEach(function(p){var o=document.createElement('option'); o.value=p.sequence_id; o.textContent=p.sequence_id+' ('+p.n_frames+'f'+(p.has_map?'':', no map')+')'; sel.appendChild(o);});
  PART=(r.parts&&r.parts.length)?r.parts[0].sequence_id:null; if(PART)loadInspect(); else setRunStatus(r.error||'no parts','warn');
}
async function fillDatasets(){
  var r=await (await fetch('/api/datatest/datasets')).json(), sel=$('dssel'); sel.innerHTML='';
  (r.datasets||[]).filter(function(d){return d.available;}).forEach(function(d){var o=document.createElement('option'); o.value=d.dataset; o.textContent=d.label; sel.appendChild(o);});
  var sample=Array.from(sel.options).find(function(o){return o.value==='uav_visloc_sample';}); if(sample)sel.value='uav_visloc_sample';
  DS=sel.value; sel.onchange=function(){DS=sel.value;fillParts();}; $('partsel').onchange=function(){PART=$('partsel').value;loadInspect();}; if(DS)fillParts();
}
async function fillRuns(){
  var r={runs:[]}; try{r=await (await fetch('/api/datatest/runs')).json();}catch(e){}
  var el=$('run-list'); if(!(r.runs||[]).length){el.innerHTML='<div class="muted">no DataTest runs yet</div>';return;}
  el.innerHTML=(r.runs||[]).map(function(x){return '<div class="run-card" data-run="'+x.run+'" onclick="loadRun(this.dataset.run)"><div class="t">'+x.run+'</div><div class="m">'+(x.mode||'-')+' · '+(x.matcher||'-')+' · '+x.n_frames+'f · CEP50 '+(x.cep50_m==null?'-':Math.round(x.cep50_m)+'m')+(x.gated?' · gated':'')+'</div></div>';}).join('');
}
function pollRun(){
  fetch('/api/datatest/run/status').then(function(r){return r.json();}).then(function(s){
    setRunStatus('run: '+s.status+(s.message?' - '+s.message:''));
    updateRunControls(s);
    if(s.status==='done'){clearInterval(runPoll);runPoll=null;updateRunControls(s);}
    else if(s.status==='error'||s.status==='stopped'){clearInterval(runPoll);runPoll=null;updateRunControls(s);}
  }).catch(function(){});
}
function startRun(){
  if(!DS||!PART){setRunStatus('select dataset/part first','warn');return;}
  stopCameraStream(false);
  var maxSearchRaw=$('r-max-search-radius').value;
  var uncertRaw=$('r-low-rate-uncert').value;
  var body={
    dataset:DS,seq:PART,mode:$('r-mode').value,matcher:$('r-matcher').value,
    reference_source:$('r-reference-source').value,
    use_gate:$('r-gate').checked,gate_select:$('r-gate-select').value,lightglue_verify:$('r-verify').checked,
    include_match_debug:$('r-lg-viz').checked,
    query_preprocess:$('r-query-prep').checked,
    search_radius_m:Number($('r-search-radius').value)||2000,
    top_k:Math.max(1,Number($('r-topk').value)||10),
    high_rate_backend:$('r-hr-backend').value,
    high_rate_match_interval:Math.max(1,Number($('r-hr-interval').value)||5),
    fusion_gate_k:Number($('r-fusion-gate-k').value)||8,
    low_rate_every_n:Math.max(1,Number($('r-low-rate-n').value)||5),
    low_rate_run_on_loss:$('r-low-rate-on-loss').checked
  };
  if(maxSearchRaw!==''&&!isNaN(Number(maxSearchRaw)))body.max_search_radius_m=Number(maxSearchRaw);
  if(uncertRaw!==''&&!isNaN(Number(uncertRaw)))body.low_rate_uncertainty_m=Number(uncertRaw);
  var hrGsd=$('r-hr-gsd').value; if(hrGsd!==''&&!isNaN(Number(hrGsd)))body.high_rate_gsd_m=Number(hrGsd);
  var mf=$('r-maxframes').value; if(mf)body.max_frames=parseInt(mf);
  updateRunControls({status:'running',paused:false,message:'starting...'}); setRunStatus('starting...');
  startLiveView();
  fetch('/api/datatest/run',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)}).then(function(r){return r.json();}).then(function(d){if(d.error){setRunStatus(d.error,'error');updateRunControls({status:'error'});stopLivePoll();stopPlay();liveActive=false;liveInputPreview=false;return;} updateRunControls(d); addLog('info','DataTest run requested: '+body.mode+' / '+body.matcher); if(runPoll)clearInterval(runPoll); runPoll=setInterval(pollRun,2000); pollRun();});
}
function postRunControl(action){
  fetch('/api/datatest/run/'+action,{method:'POST'}).then(function(r){return r.json();}).then(function(d){
    if(d.error)setRunStatus(d.error,'error');
    else {updateRunControls(d); addLog('info','run control: '+action);}
    pollRun();
  }).catch(function(e){setRunStatus(String(e),'error');});
}
function bindProjectionToggles(){
  var ids=[['show-footprint','footprint'],['show-est-footprint','estFootprint'],['show-search-area','searchArea'],['show-candidates','candidates']];
  ids.forEach(function(pair){
    var el=$(pair[0]); if(!el)return;
    el.onchange=function(){showProj[pair[1]]=el.checked; if(nFrames)showFrame(curIndex);};
  });
}
function setPanelEnabled(id,enabled){
  var panel=$(id);
  if(!panel)return;
  panel.classList.toggle('inactive',!enabled);
  panel.querySelectorAll('input,select,button').forEach(function(el){el.disabled=!enabled;});
}
function syncModeControls(){
  var mode=$('r-mode').value;
  var lrTitle=$('low-rate-title'), lrNote=$('low-rate-note');
  if(mode==='high_rate'){
    if(lrTitle)lrTitle.textContent='Low-Rate Seed Params';
    if(lrNote)lrNote.textContent='High-rate only uses these once for the initial seed/fix. After that, high-rate tracks frame-to-frame.';
  }else if(mode==='fusion'){
    if(lrTitle)lrTitle.textContent='Low-Rate Correction Params';
    if(lrNote)lrNote.textContent='Fusion uses these for the initial seed and periodic low-rate corrections.';
  }else{
    if(lrTitle)lrTitle.textContent='Low-Rate Params';
    if(lrNote)lrNote.textContent='Low-rate only uses these on every frame.';
  }
  setPanelEnabled('high-rate-panel',mode==='high_rate'||mode==='fusion');
  var fusionPanel=$('fusion-params-panel');
  if(!fusionPanel)return;
  var anyActive=false;
  fusionPanel.querySelectorAll('[data-mode-field]').forEach(function(row){
    var modes=(row.getAttribute('data-mode-field')||'').split(/\s+/);
    var active=modes.indexOf(mode)>=0;
    anyActive=anyActive||active;
    row.classList.toggle('inactive',!active);
    row.querySelectorAll('input,select,button').forEach(function(el){el.disabled=!active;});
  });
  fusionPanel.classList.toggle('inactive',!anyActive);
}
var panelTopZ=900;
var PANEL_POS_KEY='atlasDataTestPanelPos:';
function panelParent(panel){
  return panel.offsetParent || document.body;
}
function applyPanelPos(panel,left,top){
  panel.style.left=left+'px';
  panel.style.top=top+'px';
  panel.style.right='auto';
  panel.style.bottom='auto';
}
function loadPanelPos(id){
  try{return JSON.parse(localStorage.getItem(PANEL_POS_KEY+id)||'null');}catch(e){return null;}
}
function savePanelPos(id,left,top){
  try{localStorage.setItem(PANEL_POS_KEY+id,JSON.stringify({left:left,top:top}));}catch(e){}
}
function clearPanelPos(panel){
  try{localStorage.removeItem(PANEL_POS_KEY+panel.id);}catch(e){}
  panel.style.left=''; panel.style.top=''; panel.style.right=''; panel.style.bottom='';
}
function clampPanel(panel,left,top){
  var margin=18, parent=panelParent(panel), vw=parent.clientWidth, vh=parent.clientHeight;
  var minLeft=margin-panel.offsetWidth, maxLeft=vw-margin;
  var minTop=0, maxTop=vh-margin;
  return {left:Math.min(maxLeft,Math.max(minLeft,left)), top:Math.min(maxTop,Math.max(minTop,top))};
}
function makePanelDraggable(panel,handle){
  var saved=loadPanelPos(panel.id);
  if(saved){var c=clampPanel(panel,saved.left,saved.top); applyPanelPos(panel,c.left,c.top);}
  handle.addEventListener('pointerdown',function(e){
    if(e.target.closest('.panel-collapse'))return;
    if(e.button)return;
    e.preventDefault();
    var rect=panel.getBoundingClientRect(), parentRect=panelParent(panel).getBoundingClientRect();
    var startX=e.clientX, startY=e.clientY, origL=rect.left-parentRect.left, origT=rect.top-parentRect.top;
    applyPanelPos(panel,origL,origT);
    panel.style.zIndex=++panelTopZ; panel.classList.add('dragging');
    handle.setPointerCapture(e.pointerId);
    function move(ev){var c=clampPanel(panel,origL+(ev.clientX-startX),origT+(ev.clientY-startY)); applyPanelPos(panel,c.left,c.top);}
    function up(){
      panel.classList.remove('dragging');
      savePanelPos(panel.id,parseFloat(panel.style.left)||0,parseFloat(panel.style.top)||0);
      handle.removeEventListener('pointermove',move);
      handle.removeEventListener('pointerup',up);
    }
    handle.addEventListener('pointermove',move);
    handle.addEventListener('pointerup',up);
  });
  handle.addEventListener('dblclick',function(e){if(e.target.closest('.panel-collapse'))return; clearPanelPos(panel);});
}
function makeOverlayPanelsInteractive(){
  document.querySelectorAll('.overlay-panel').forEach(function(panel){
    if(panel.dataset.ready==='1')return;
    panel.dataset.ready='1';
    var h=panel.querySelector('h3');
    var body=document.createElement('div'); body.className='panel-body';
    while(panel.firstChild){body.appendChild(panel.firstChild);}
    var title=document.createElement('div'); title.className='panel-title';
    var titleText=document.createElement('h3'); titleText.textContent=h?h.textContent:(panel.id||'Panel');
    var button=document.createElement('button'); button.className='panel-collapse'; button.textContent=panel.classList.contains('collapsed')?'+':'-';
    button.onclick=function(){panel.classList.toggle('collapsed'); button.textContent=panel.classList.contains('collapsed')?'+':'-';};
    if(h&&h.parentNode)h.parentNode.removeChild(h);
    title.appendChild(titleText); title.appendChild(button);
    panel.appendChild(title); panel.appendChild(body);
    makePanelDraggable(panel,title);
  });
}
$('runbtn').onclick=startRun;
$('r-mode').onchange=syncModeControls;
$('camera-start-btn').onclick=startCameraStream; $('camera-pause-btn').onclick=pauseCameraStream; $('camera-stop-btn').onclick=function(){stopCameraStream(true);};
$('pause-run-btn').onclick=function(){postRunControl('pause');}; $('resume-run-btn').onclick=function(){postRunControl('resume');}; $('stop-run-btn').onclick=function(){postRunControl('stop');}; $('refresh-runs').onclick=fillRuns;
$('log-clear-btn').onclick=function(){var list=$('log-list'); if(list)list.innerHTML=''; addLog('info','logs cleared');};
bindProjectionToggles();
makeOverlayPanelsInteractive();
syncModeControls();
updateRunControls({status:'idle'});
document.addEventListener('keydown',function(e){var t=(e.target.tagName||'').toLowerCase(); if(t==='input'||t==='select')return; if(e.code==='Space'){e.preventDefault();togglePlay();} else if(e.code==='ArrowRight'){e.preventDefault();step(1);} else if(e.code==='ArrowLeft'){e.preventDefault();step(-1);}});
window.addEventListener('resize',function(){drawScheduleStrip();drawErrorCurve();});
fillDatasets(); fillRuns();
fetch('/api/datatest/run/status').then(function(r){return r.json();}).then(function(s){
  updateRunControls(s);
  if(s.status==='running'){
    liveActive=true;
    $('runbtn').disabled=true;
    $('ld-source').textContent='running DataTest';
    $('ld-mode').textContent='live';
    $('frame-label').textContent='waiting for live frames...';
    runPoll=setInterval(pollRun,2000);runPoll();
    if(livePoll)clearInterval(livePoll); livePoll=setInterval(pollLive,700); pollLive();
  } else if(s.status==='done' && s.run) {
    loadRun(s.run);
  }
}).catch(function(){});
</script>
</body>
</html>"""


def make_architecture_html() -> str:
    """Project architecture page: the VNS module graph + relationships + current
    status, rendered with mermaid (loaded from CDN like Leaflet). The graph and
    the module legend are CURATED from the real package layout (vns/*) and the
    project's findings — edit the MERMAID spec / MODULES list below when the
    architecture changes. colour = status (red=blocked, green=ok/validated,
    amber=partial/debt)."""
    mermaid = """flowchart TB
  subgraph IN["INPUTS"]
    CAM["BEV camera frame<br/>+ attitude / pose"]
    MAP["Satellite reference map<br/>open tiles / dataset ortho"]
  end
  subgraph DS["vns/datasets — adapters"]
    UAV["UAV-VisLoc"]
    AVL["AerialVL"]
  end
  subgraph FE["vns/features — extraction"]
    D3["DINOv3 / DINOv2<br/>patch + VLAD"]
    CV["cvgl_extractor<br/>Game4Loc / AnyLoc"]
  end
  PREP["vns/pipeline<br/>dataset_preparation<br/>ortho - tiles - FAISS - TileMosaic"]
  subgraph MF["matching frontend"]
    FM["frame_matcher /<br/>matcher_factory"]
    SG["matching/spatial_gate"]
    VF["LightGlue verifier<br/>fine-zoom"]
  end
  subgraph LZ["vns/localization — CORE MODULES"]
    LR["low_rate<br/>DescriptorFaissRelocalizer"]
    HR["high_rate<br/>Visual / LightGlue tracker"]
    FU["fusion<br/>SimpleFusionEstimator"]
    SC["scheduler"]
  end
  subgraph RT["vns/runtime + pipeline — orchestration"]
    NP["navigation_pipeline<br/>composition root"]
    TF["test_flight<br/>orchestrator (god-object)"]
    RC["run_config"]
  end
  EG["vns/communication<br/>MAVLink GPS_INPUT"]
  AP["PX4 / ArduPilot EKF"]
  SIM["vns/simulation<br/>frame_source / JSBSim"]
  DT["vns/datatest<br/>real-flight replay harness"]
  ATL["Atlas GUI<br/>this app"]
  UAV --> CAM
  AVL --> CAM
  UAV --> MAP
  AVL --> MAP
  SIM --> CAM
  CAM --> D3
  CAM --> CV
  MAP --> PREP
  D3 --> PREP
  CV --> PREP
  PREP --> FM
  CAM --> FM
  FM --> SG
  FM --> VF
  FM --> LR
  SC --> LR
  LR --> FU
  HR --> FU
  FU --> NP
  NP --> TF
  RC --> TF
  TF --> EG
  EG --> AP
  DT --> TF
  TF --> ATL
  classDef blocked fill:#2a0f12,stroke:#8b2b2b,color:#ff9e9e;
  classDef ok fill:#10241a,stroke:#2e7d32,color:#9ae6a0;
  classDef partial fill:#241f10,stroke:#8a6d1b,color:#ffd54f;
  classDef io fill:#10171f,stroke:#2a3f4a,color:#bcd5df;
  class CAM,MAP,UAV,AVL,SIM,AP io;
  class LR blocked;
  class FU,SC ok;
  class HR,EG,VF,TF partial;
"""
    modules = [
        ("low_rate", "vns/localization/low_rate", "blocked",
         "Absolute relocalizer (DINOv3-VLAD / Game4Loc / AnyLoc -> FAISS retrieval). Trained-area strong (~80% top1); UNSEEN geography ~30% top1 = the cross-domain descriptor wall (the binding constraint)."),
        ("high_rate", "vns/localization/high_rate", "partial",
         "Frame-to-frame visual tracker (DINOv3 patch / LightGlue) that coasts fusion between absolute fixes. Standalone real-data drift not yet benchmarked."),
        ("fusion", "vns/localization/fusion", "validated*",
         "Kalman state estimator; owns the final navigation state. Validated on TRAINED geography (P03 ~284m CEP50 / 1.9% false-lock); inherits low_rate's unseen-geography weakness."),
        ("scheduler", "vns/localization/scheduler", "ok",
         "Gates the expensive low_rate behind an every-N + on-loss / uncertainty trigger policy."),
        ("features", "vns/features", "ok",
         "DINOv3/DINOv2 (patch + VLAD) default; cvgl_extractor adds Game4Loc fine-tunes (B3 candidate) + AnyLoc (best zero-shot)."),
        ("matching", "vns/pipeline/frame_matcher + vns/matching", "partial",
         "FAISS retrieval + spatial_gate + fine-zoom LightGlue verifier (high-precision / low-recall fix anchor)."),
        ("navigation_pipeline", "vns/pipeline/navigation_pipeline", "new",
         "Composition root: assembles the 3 core modules + scheduler into the predict/correct loop (partially adopted by test_flight)."),
        ("test_flight", "vns/runtime/test_flight + run_config", "debt",
         "End-to-end orchestrator (1318-line god-object) + the RunConfig split. The merge hotspot."),
        ("communication", "vns/communication", "partial",
         "MAVLink GPS_INPUT egress to PX4 / ArduPilot. Built + transport-tested, but NOT position-quality-gated yet."),
        ("simulation", "vns/simulation", "ok",
         "Synthetic frame source (renders a BEV from pose) + JSBSim; the byte-identical synthetic Map path."),
        ("datatest", "vns/datatest", "ok",
         "Real open-source-dataset replay harness (UAV-VisLoc / AerialVL) driving the real pipeline end-to-end."),
        ("datasets", "vns/datasets", "ok",
         "Dataset adapters (UAV-VisLoc, AerialVL): drone frames + GT track + reference ortho."),
        ("atlas", "Atlas/", "ok",
         "This web GUI: Map / DataTest / Architecture debug + replay views."),
    ]

    def _cls(s):
        if s.startswith("blocked"):
            return "st-blocked"
        if s.startswith(("partial", "debt")):
            return "st-partial"
        return "st-ok"

    rows = []
    for name, pkg, status, desc in modules:
        rows.append(
            f'<div class="mod"><div class="modhead">'
            f'<span class="modname">{name}</span>'
            f'<span class="pill {_cls(status)}">{status}</span></div>'
            f'<div class="modpkg">{pkg}</div>'
            f'<div class="moddesc">{desc}</div></div>'
        )
    modules_html = "".join(rows)

    # Onboarding docs (Turkish): the "get into the project from here" content.
    # Each entry is (anchor_id, title, html_body). Bodies are plain HTML injected
    # via .replace() (NOT .format()), so braces/percent signs are safe verbatim.
    doc_sections = [
        ("nedir", "1. Proje nedir? Hangi problemi çözüyoruz?", """
<p>VNS = <b>Visual Navigation System</b> (Görsel Navigasyon Sistemi). Sabit kanatlı bir İHA için geliştiriyoruz.</p>
<p>Normalde bir İHA nerede olduğunu <b>GPS</b> ile bilir. GPS karıştırılabilir (jamming), kandırılabilir (spoofing) veya tamamen kaybolabilir. Böyle bir durumda uçak kendi konumunu bilemez hale gelir.</p>
<p><b>Çözümümüz:</b> Uçağın altına bakan bir kamera koyuyoruz (kuşbakışı görüntü). Kameranın gördüğü yeri, önceden hazırladığımız ve <b>GPS koordinatları bilinen</b> uydu harita parçalarıyla (tile) karşılaştırıyoruz. Kameranın o an hangi parçaya benzediğini bulunca, uçağın <b>mutlak konumunu</b> GPS olmadan buluyoruz. Nihai hedef: bu konumu <b>MAVLink</b> ile otopilota (PX4 / ArduPilot) besleyip GPS'in yerini almak veya onu desteklemek.</p>
<h4>En baştan kafaya yerleşmesi gereken iki prensip</h4>
<ul>
<li><b>IMU/sensör tek başına GPS'in yerini tutamaz.</b> Sadece ivmeölçer ve jiroskoptan konum hesaplarsanız hata zamanla karesel (ivme) ve hatta küpsel (jiro kayması) büyür. Er ya da geç <b>mutlak bir dış referans</b> (bizim uydu eşleştirmemiz) şarttır.</li>
<li><b>Bu bir &ldquo;yer tanıma&rdquo; (place recognition) problemidir, görsel odometri (VIO) değildir.</b> VIO sistemleri kareler arası <i>göreli</i> hareketi hesaplar; bizimki uydu veritabanına karşı <i>mutlak</i> konum bulur. Bu ikisi karıştırılmamalı.</li>
</ul>"""),
        ("nasil", "2. Sistem nasıl çalışır? (adım adım)", """
<p>İki aşama var: <b>uçuştan önce hazırlık</b> (offline) ve <b>uçuş sırasında her kare için çalışan döngü</b> (online).</p>
<h4>A) Uçuştan önce — hazırlık</h4>
<ol>
<li><b>Uydu parçalarını indir ve veritabanı kur.</b> Bir bölgenin uydu görüntülerini küçük karelere bölüp, GPS koordinatına göre yerel bir SQLite veritabanına indeksleriz. (<code>vns/tiles</code>; arayüzü <code>Atlas/</code>)</li>
<li><b>Her parçadan descriptor çıkar ve FAISS indeksi kur.</b> Her parçayı DINOv3 ile bir sayı vektörüne çevirip <b>FAISS</b> arama indeksine koyarız; her kayıt kendi parçasının enlem/boylamını taşır. (<code>vns/pipeline/dataset_preparation.py</code>)</li>
</ol>
<h4>B) Uçuş sırasında — her kare için döngü</h4>
<ol>
<li><b>Kamera karesi girer</b> (bugün simülasyondan, ileride gerçek kameradan).</li>
<li><b>Özellik çıkarımı.</b> DINOv3 kareyi bir descriptor vektörüne çevirir. Önemli: ağ konumu <i>hesaplamaz</i>, sadece özellik üretir.</li>
<li><b>Geri getirme (retrieval).</b> Vektör FAISS'te aranır, en benzeyen <b>ilk-K parça</b> GPS'leriyle döner. (Atlas'taki &ldquo;sarı noktalar&rdquo; = aday parça merkezleri.)</li>
<li><b>Mekânsal kapı.</b> Coğrafi olarak mantıksız sıçramalar elenir.</li>
<li><b>Geometrik doğrulama.</b> Kamera karesi her adayla <b>SuperPoint + LightGlue</b> ile nokta-nokta eşleştirilir; az eşleşen adaylar <b>reddedilir</b>, kabul edilen kaba merkez <b>alt-parça hassas konuma</b> çekilir.</li>
<li><b>Füzyon.</b> Mutlak düzeltmeyi (ve ileride high_rate ölçümünü) alır, kötü düzeltmeleri reddeder, <b>tek nihai konumu</b> üretir.</li>
<li><b>Olay/çıktı.</b> Her kare için gerçek/tahmini konum, kamera ayak izi, hata (m) ve adaylar kaydedilir; Atlas görselleştirir.</li>
<li><b>Otopilot adaptörü (gelecek).</b> MAVLink enjeksiyonu, modül doğrulanana kadar bilinçli olarak ertelendi.</li>
</ol>"""),
        ("uc-modul", "3. Üç çekirdek modül", """
<p>Sistemin kalbi üç katmandır. Üçü de gerçek, <b>değiştirilebilir</b> soyutlamalar olarak (protokol + uygulama) kodda mevcut. Tasarım bitti; kalan iş bunları canlı runtime'a <i>temiz şekilde bağlamak</i>.</p>
<table>
<tr><th>Katman</th><th>Sorumluluk</th><th>Hız</th><th>Çıktısı</th></tr>
<tr><td><b>high_rate</b></td><td>Ardışık iki kamera karesi arasındaki <b>göreli</b> hareketi bulur. Haritayı bilmez.</td><td>Yüksek FPS</td><td><code>HighRateMeasurement</code></td></tr>
<tr><td><b>low_rate</b></td><td>Kamera karesini uydu <b>haritasıyla</b> eşleştirip <b>mutlak</b> konum üretir; high_rate'in kaymasını düzeltir.</td><td>Düşük FPS</td><td><code>LowRateMeasurement</code></td></tr>
<tr><td><b>fusion</b></td><td><b>Tek nihai konumu o sahiplenir.</b> Tahmin + düzeltmeyi birleştirir, kötüleri reddeder.</td><td>Her kare</td><td><code>FusedNavigationState</code></td></tr>
</table>
<h4>Nasıl birlikte çalışırlar</h4>
<pre class="code">her kamera karesi için:
    high_rate_ölçümü = high_rate.update(kare, önceki_durum)
    fusion.predict(high_rate_ölçümü)
    if scheduler.should_run(...):           # her N karede bir, belirsizlik artınca
        low_rate_ölçümü = low_rate.localize(kare, fusion.durumu)
        fusion.correct(low_rate_ölçümü)
    olay_yaz(fusion.durumu)</pre>
<p>Kilit fikir: <b>high_rate ve low_rate sadece &ldquo;ölçüm&rdquo; üretir, asla &ldquo;durum&rdquo; sahiplenmez. Enlem/boylamı yalnızca fusion sahiplenir.</b> Bu, iki modülün aynı anda konumu sahiplenip runtime'ın hangisine güveneceğini bilememesi tuzağını ortadan kaldırmak için bilinçli bir karardır.</p>
<div class="callout warn"><b>Mimari notu (&ldquo;fikir tam oturmamış&rdquo; endişesi):</b> Üç modül temiz soyutlamalar olarak var, ama canlı runtime (<code>vns/runtime/test_flight.py</code>) hâlâ döngüyü elle bağlıyor. Bunu düzeltmek için iki büyük refactor <b>tamamlandı</b> (dev <code>TestFlightOptions</code> config'i 7 modüler <code>RunConfig</code> parçasına bölündü; fusion/high_rate/scheduler dikişleri <code>NavigationPipeline</code>'dan akıyor). Tek parça (<code>match_frame</code> low_rate çıktısının protokole tam taşınması) Atlas olay şemasını etkilediği için insan incelemesine ertelendi — bir hata değil, bir şema kararı.</div>"""),
        ("modeller", "4. Kullandığımız modeller ve teknikler", """
<p>En kritik ayrım: bir model <b>şu an varsayılan</b> mı, <b>seçilebilir alternatif</b> mi, yoksa <b>sadece notta/dokümanda olan, kodda olmayan</b> bir fikir mi?</p>
<h4>DINOv3 — ViT-L/16, SAT-493M <span class="pill st-ok">standart</span></h4>
<p>Görüntüyü zengin sayı vektörlerine çeviren, kendi kendine öğrenmiş bir Vision Transformer. SAT-493M varyantı <b>493 milyon uydu görüntüsüyle</b> eğitilmiş. Rolü: hem low_rate hem high_rate için ana özellik çıkarıcı. Neden: görev kamera↔uydu olduğu için uydu-eğitimli omurga, yer-fotoğrafıyla eğitilmiş DINOv2'den çok daha uygun. Eksi: büyük/ağır; ve tek başına gerçek kamera↔uydu problemini çözmüyor.</p>
<h4>DINOv2 <span class="pill st-partial">ilk omurga / seçilebilir</span></h4>
<p>DINOv3'ün önceki nesli, sıradan yer fotoğraflarıyla eğitilmiş. Projenin başlangıç omurgasıydı; artık karşılaştırma için seçilebilir.</p>
<h4>VLAD / hard-VLAD <span class="pill st-ok">standart</span></h4>
<p>Bir görüntünün çok sayıda küçük &ldquo;yama vektörünü&rdquo; tek bir sabit boy özet vektöre sıkıştıran tarif. DINOv3'ün yama ızgarasını FAISS'in arayabileceği tek descriptor'a çevirir. Eksi: bir codebook gerektirir; &ldquo;hard&rdquo; atama sınırda hassastır.</p>
<h4>FAISS (kosinüs araması) <span class="pill st-ok">standart</span></h4>
<p>Bir sorgu vektörü verince milyonlarca kayıt arasından en benzeyenleri çok hızlı bulan kütüphane. low_rate'in geri getirme motoru. Eksi: sadece benzerliğe göre sıralar; <b>en üst sonuç doğru olmak zorunda değil</b> (&ldquo;FAISS rank-0 ≠ seçilen&rdquo;), üstüne doğrulama gerekir.</p>
<h4>SuperPoint + LightGlue <span class="pill st-partial">bağlı, opsiyonel</span></h4>
<p>SuperPoint görüntüde ayırt edici noktalar bulur; LightGlue iki görüntünün noktalarını eşleştirir. İki iş: (1) <b>low_rate doğrulayıcı/hassaslaştırıcı</b> — FAISS adaylarını reddeder/onaylar ve kaba merkezi alt-parça hassas konuma çeker (varsayılan KAPALI); (2) high_rate'te ardışık kareler arası ince hareket izleme (alternatif). Eksi: pahalı; kamera ile harita çözünürlüğü (GSD) yakın değilse hiç eşleşme bulamaz.</p>
<h4>AnyLoc (AnyLoc-VLAD-DINOv2) <span class="pill st-partial">seçilebilir alternatif</span></h4>
<p>Yayınlanmış &ldquo;her yerde çalışır&rdquo; yer-tanıma yöntemi. Kendi DINOv3+VLAD tasarımımızı yerleşik bir temele karşı kıyaslamak için tutuluyor. Eksi: harici repo + sözlük gerektirir, ağır ViT-G kullanır.</p>
<div class="callout block"><b>Sadece fikir aşamasında (KODDA YOK):</b> <b>SALAD / SelaVPR / CricaVPR / BoQ</b> — modern VPR yöntemleri, yalnızca dokümanlarda geçiyor, kod yok. <b>XFeat</b> — hafif nokta eşleştirici, yalnızca <code>notes-to-me.txt</code>'de tek kelime, kod yok.</div>
<div class="callout"><b>Unutma:</b> hiçbir omurga (DINOv2/DINOv3) konum hesaplamaz; hepsi sadece özellik üretir. Konumu downstream FAISS + LightGlue + füzyon üretir.</div>"""),
        ("kod", "5. Kod tabanı haritası", """
<p>Ana kütüphane <code>vns/</code> altında. En çok dokunulacak yerler:</p>
<ul>
<li><code>vns/features/</code> — Özellik çıkarımı (DINOv3, DINOv2, VLAD, AnyLoc, omurga seçimi).</li>
<li><code>vns/localization/low_rate/</code> — Mutlak yeniden konumlandırma (FAISS relocalizer, DINOv3+VLAD, LightGlue doğrulayıcı, registry).</li>
<li><code>vns/localization/high_rate/</code> — Kareden kareye izleme.</li>
<li><code>vns/localization/fusion/</code> — Durum kestirimi (SimpleFusionEstimator, ölçüm sözleşmeleri).</li>
<li><code>vns/localization/scheduler.py</code> — low_rate ne zaman koşsun.</li>
<li><code>vns/pipeline/</code> — Orkestrasyon (navigation_pipeline, frame_matcher, matcher_factory).</li>
<li><code>vns/runtime/</code> — test_flight (motor), run_config, events.</li>
<li><code>vns/datatest/</code> — Gerçek veri seti tekrar oynatma (<code>python -m vns.datatest</code>).</li>
<li><code>vns/simulation/</code> — JSBSim dinamiği, kare üretimi, kamera modeli.</li>
<li><code>vns/communication/</code> — MAVLink köprüsü ve mesajlar.</li>
<li><code>Atlas/</code> — Bu web arayüzü. <b>Kural:</b> VBN runtime, Atlas'ı asla import etmez.</li>
</ul>
<p>Test takımı <code>tests/</code> altında; pytest ile ~525 test geçiyor.</p>"""),
        ("calistirma", "6. Nasıl çalıştırılır?", """
<pre class="code"># Gerçek veri seti tekrar oynatma (DataTest) — en sık kullanılan:
cd /home/gz/VBN &amp;&amp; PYTHONPATH=/home/gz/VBN .venv/bin/python -m vns.datatest \\
  --dataset uav_visloc --root data/datasets/uav_visloc/extracted \\
  --seq 03 --zoom 15 --matcher faiss

# Sentetik test uçuşu (JSBSim dinamiği ile):
python scripts/run_test_flight.py --route rectangle

# Atlas web arayüzü (tile tarayıcı + DataTest + bu sayfa):
python Atlas/scripts/tile_viewer.py        # http://localhost:8765

# Kıyas takımları:
python -m vns.cli.run_benchmark
python -m vns.cli.run_real_benchmark --dataset uav_visloc</pre>"""),
        ("durum", "7. Modül durumları (done / partial / blocked)", """
<p>Etiketler: <b>done</b> = kurulu + doğrulanmış; <b>partial</b> = sınırlı koşulda çalışır, bir engel kaldı; <b>blocked</b> = kalan engel araştırma cephesidir.</p>
<table>
<tr><th>Modül</th><th>Durum</th><th>Özet (sayılarla)</th></tr>
<tr><td><b>low_rate</b></td><td><span class="pill st-blocked">blocked</span></td><td>Eğitilmiş coğrafyada güçlü (P03 top-1 ~%80, CEP50 284 m). Görülmemiş parçalarda top-1 <b>~%27–34</b>; hiçbir kapı &ldquo;yanlış-kilit &lt;%5 VE CEP50 &lt;500 m&rdquo; hedefine ulaşamadı.</td></tr>
<tr><td><b>high_rate</b></td><td><span class="pill st-partial">partial</span></td><td>İzleyiciler var; Kuzey-ekseni işaret hatası düzeltildi (519ae30). Tek başına kayma/FPS kıyaslanmadı; varsayılan KAPALI.</td></tr>
<tr><td><b>fusion</b></td><td><span class="pill st-partial">validated*</span></td><td>P03'te offline: <b>284 m CEP50 / 521 m CEP90 / %1.9 yanlış-kilit</b>; margin kapısıyla 258 m / %0.7. Globalde imzalanamaz (low_rate'e bağımlı).</td></tr>
<tr><td><b>autopilot-egress</b></td><td><span class="pill st-partial">partial</span></td><td><code>GPS_INPUT</code> gönderiyor; <b>henüz konum-kalite kapısı yok</b> — gerçek enjeksiyondan önce şart.</td></tr>
<tr><td><b>SITL</b></td><td><span class="pill st-partial">partial</span></td><td>ArduPlane SITL kurulu; tam kapalı-döngü VNS→SITL testi henüz takımda yok.</td></tr>
<tr><td><b>realistic-camera</b></td><td><span class="pill st-blocked">blocked</span></td><td>Çapraz-alan: çıplak DINOv3-VLAD+LightGlue gerçek dron↔uydu'yu çözmüyor (kapısız ~2.5 km). Bir hata değil.</td></tr>
</table>
<div class="callout"><b>Bugün imzalanabilecek tek şey:</b> <code>low_rate + fusion</code> ikilisi, offline, <b>eğitilmiş coğrafyada</b> (P03: 284 m CEP50 / %1.9). Gerçek ve tekrarlanabilir bir kilometre taşı.</div>"""),
        ("deneyler", "8. Deneyler ve sonuçlar", """
<h4>F-serisi (B3-FT model + füzyon, UAV-VisLoc DataTest)</h4>
<table>
<tr><th>Koşu</th><th>CEP50 (m)</th><th>CEP90 (m)</th><th>Yanlış-kilit</th><th>Held</th></tr>
<tr><td><b>P03</b> (eğitilmiş) kapısız</td><td>284</td><td>521</td><td>%1.9</td><td>%0</td></tr>
<tr><td>P03 margin kapısı</td><td><b>258</b></td><td>—</td><td><b>%0.7</b></td><td>%6.4</td></tr>
<tr><td><b>P01</b> (görülmemiş) kapısız</td><td>632</td><td>2695</td><td>%34</td><td>%0</td></tr>
<tr><td>P01 her iki kapı</td><td>891</td><td>—</td><td>%15.5</td><td>%57</td></tr>
<tr><td><b>P09</b> (görülmemiş) kapısız</td><td>682</td><td>7014</td><td>%45</td><td>%0</td></tr>
<tr><td>P09 her iki kapı</td><td>1610</td><td>4548</td><td>%7.3</td><td>%73</td></tr>
</table>
<p><b>Karar:</b> görülmemiş parçalarda &ldquo;yanlış-kilit &lt;%5 VE CEP50 &lt;500 m&rdquo; &rarr; <b>hiçbir kombinasyon geçemedi.</b> P03 korundu, hatta iyileşti.</p>
<h4>B-serisi model varyantları (CEP50 / top-1)</h4>
<table>
<tr><th>Parça</th><th>B3 (aday)</th><th>B4</th><th>B5</th></tr>
<tr><td>P01</td><td>705 / %29</td><td>917 / %30</td><td>739 / %27</td></tr>
<tr><td>P03</td><td>210 / %82</td><td>207 / %80</td><td>212 / %76</td></tr>
<tr><td>P09</td><td>685 / %34</td><td>684 / %33</td><td>1000 / %28</td></tr>
</table>
<p><b>En önemli sonuç:</b> görülmemiş bölgede top-1 B3/B4/B5 boyunca <b>~%27–34'te sabit kaldı</b> &rarr; UAV-VisLoc içi eğitim varyasyonları tükendi. Kaldıraç artık <b>veri çeşitliliği</b> (AerialVL) ya da <b>mimari</b> (fine-zoom doğrulama).</p>"""),
        ("darbogaz", "9. Asıl darboğaz (dürüstçe)", """
<div class="callout block"><b>Projeyi kilitleyen tek sayı:</b> görülmemiş coğrafyada geri getirme <b>top-1 doğruluğu ~%30'dan ~%50–60'a çıkmalı.</b></div>
<ul>
<li>Bunun altında <b>füzyon taşıyamaz.</b> P03'ü ~%80 top-1 ile taşıyor; P01/P09'u ~%30 ile taşıyamıyor.</li>
<li><b>Kapı hileleri hatayı yeniden dağıtır ama sinyal yaratmaz.</b> Yanlış-kilidi düşürürken susmayı (held) patlatır ve medyanı kaydırır.</li>
<li>Kilit gözlem: gerçek görüntüde <b>recall@top-10 ≈ %93–99 ama top-1 ≈ %16–35.</b> Doğru parça neredeyse hep havuzda, ama descriptor onu birinci sıraya koyamıyor — cevap geri getiriliyor ama tanımlanamıyor.</li>
<li><b>Çapraz-alan:</b> kamera = gerçek dron foto, harita = ayrı uydu ortofoto. Bu bir hata değil, projenin çekirdek araştırma problemi.</li>
</ul>"""),
        ("fine-zoom", "10. En yeni mimari kaldıraç: fine-zoom doğrulama kapısı", """
<p><b>Durum: kablolama KURULDU, birim testleri yazıldı; ek + varsayılan-KAPALI; henüz GPU'da KIYASLANMADI.</b> Kapalıyken tüm takım byte-identical (525 geçti).</p>
<p><b>Hedeflediği sorun:</b> Gerçek dron↔uydu'da LightGlue doğrulama katmanı şu anda karelerin <b>~%100'ünü reddediyor</b> (<code>held=1.0</code>). Kaba harita parçası (z15/z16, ~4 m/piksel) detay açısından fakir; eşleştirecek doku yok.</p>
<p><b>Çözüm — &ldquo;GSD-band split&rdquo;:</b> Adayları yine kaba zoom'da bul (FAISS indeksi değişmez), ama her adayı <b>daha ince</b> bir referanstan (tam çözünürlüklü ortofoto <code>zoom+2</code>'de yeniden tile'lanmış, ~4× ince) render edip doğrula. Böylece LightGlue'nun eşleştirecek dokusu olur.</p>
<div class="callout"><b>Kazanma koşulu:</b> <code>held</code> 1.0'ın altına düşer VE görülmemiş parçada yanlış-kilit düşerken CEP korunur.</div>"""),
        ("metrikler", "11. Metrikler — neyi ölçüyoruz, sonucu nasıl okuruz?", """
<p>Her şey kare başına tek çekirdek sayıya dayanır: <code>error_m</code> = gerçek konum ile tahmin arasındaki mesafe (metre). Küçük = iyi.</p>
<h4>Kare kovaları (oranların paydası)</h4>
<ul>
<li><code>evaluated_frames</code> = tüm kareler − render edilemeyenler. <b>Tüm oranların paydası.</b></li>
<li><code>held</code> = modülün cevap vermeyi reddettiği kareler. Emin değilken susmak <b>iyidir</b>.</li>
<li><code>false_locks</code> = kabul edilen ama hatası eşiği (200 m) aşan kareler. <b>Tehlikeli: hem emin hem yanlış.</b></li>
</ul>
<h4>Hata metrikleri (kabul edilen karelerde)</h4>
<ul>
<li><b>CEP50</b> — medyan hata. &ldquo;CEP50 = 4 m&rdquo; &rarr; fikslerin yarısı 4 m içinde. Tipik kalite, aykırılara dayanıklı.</li>
<li><b>CEP90</b> — fikslerin %90'ı bu yarıçapta. <b>Asıl geç/kal eşiği</b> (kabul: CEP90 ≤ 50 m).</li>
<li><b>RMSE</b> — karesel ortalama kök; büyük hataları sert cezalandırır.</li>
</ul>
<h4>Oran metrikleri (güvenlik)</h4>
<ul>
<li><b>held_rate</b> — ne sıklıkta sustu. 1.0'a yakın = &ldquo;her şeyi reddediyor&rdquo; (başarısızlık). Kabul: ≤ 0.5.</li>
<li><b>false_lock_rate</b> — <b>ne sıklıkta emin-ama-yanlış oldu. EN KRİTİK güvenlik metriği.</b> Konfigürasyonları bununla kıyaslarız, ortalama hatayla değil.</li>
<li><b>top-1 retrieval</b> — FAISS'in en iyi parçası gerçekten doğru parça mı? Projenin döndüğü sayı (hedef ≳%50–60, şu an ~%30).</li>
<li><b>drift</b> — high_rate'in metriği: mutlak fiks olmadan hatanın birikmesi (ölçülen ~4.6–7.3 km / 192 kare &rarr; tek başına çözüm değil).</li>
</ul>
<div class="callout warn"><b>Tek uyarı:</b> kıyas takımının yeşil olması <b>iyimserdir</b> — kamera karesi, doğrulayıcının eşleştirdiği aynı mozaikten kesilir. Yeşil = &ldquo;pipeline doğru&rdquo;, &ldquo;sahaya hazır&rdquo; demek değil.</div>"""),
        ("yol-haritasi", "12. Yol haritası ve sıradaki adım", """
<ol>
<li><b>low_rate geliştirme</b> — <span class="pill st-partial">partial</span> / genel modül olarak <span class="pill st-blocked">blocked</span>. Engel: görülmemişte top-1 ~%30. <b>Tüm projeyi kilitleyen sayı.</b></li>
<li><b>high_rate geliştirme</b> — <span class="pill st-partial">partial</span>. İşaret hatası düzeltildi; kayma/FPS henüz kıyaslanmadı.</li>
<li><b>fusion + testler</b> — <span class="pill st-partial">partial</span>. P03'te doğrulandı; low_rate'e bağımlı.</li>
<li><b>ArduPilot / PX4 entegrasyonu</b> — <span class="pill st-partial">partial</span>. Egress var, konum-kalite kapısı yok.</li>
<li><b>SITL uçuşu + uçtan uca testler</b> — <span class="pill st-partial">partial</span>. SITL kurulu; kapalı-döngü test yok. 1. maddeye bağlı.</li>
<li><b>Gerçekçi kamera ile tam benchmark</b> — <span class="pill st-blocked">blocked</span>. DataTest bunun için kuruldu; çapraz-alan boşluğunu ölçtü.</li>
<li><b>Filtreleme / doğrulama / skorlama alt-modülleri</b> — başlamadı (doğru şekilde 6'ya bağlı).</li>
</ol>
<div class="callout"><b>Sıradaki tek somut adım:</b> fine-zoom LightGlue doğrulama kapısını <code>dataset_ortho</code> üzerinde <b>GPU'da doğrulamak</b>. Kablolama kurulu, varsayılan-KAPALI, 13 test geçiyor; henüz GPU kıyası yok. Doğru parça zaten ilk-10 havuzunda (recall@10 ~%93–99) olduğu için, daha güçlü bir yeniden-sıralayıcı <b>yeniden eğitim olmadan</b> doğruluğu yükseltebilir.</div>"""),
    ]
    toc_html = "".join(
        f'<a class="toc-link" href="#doc-{a}">{t}</a>' for a, t, _ in doc_sections
    )
    arts_html = "".join(
        f'<article id="doc-{a}"><h3>{t}</h3>{b}</article>' for a, t, b in doc_sections
    )
    docs_html = (
        f'<div class="docs-toc">{toc_html}</div>'
        f'<div class="docs-body">{arts_html}</div>'
    )

    page = """<!DOCTYPE html>
<html>
<head>
<title>VNS — Architecture &amp; Project Guide</title>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<style>
  * { box-sizing: border-box; }
  body { margin: 0; background: #070b10; color: #d7e3ea;
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 13px; }
  .hdr { padding: 10px 16px; border-bottom: 1px solid #16303d; background: #0b141b; }
  .hdr h1 { margin: 0 0 2px 0; font-size: 16px; color: #00e5ff; }
  .hdr .sub { color: #8ea0aa; font-size: 12px; }
  .hdr .legend { margin-top: 6px; display: flex; gap: 14px; font-size: 11px; flex-wrap: wrap; }
  .dot { display:inline-block; width:9px; height:9px; border-radius:2px; margin-right:5px; vertical-align:middle; }
  main { display: grid; grid-template-columns: 1.7fr 1fr; gap: 12px; padding: 12px;
    min-height: calc(100vh - 120px); }
  section { border: 1px solid #16303d; background: #0b1117; border-radius: 6px; overflow: hidden; }
  section h2 { margin: 0; padding: 9px 11px; font-size: 13px; color: #00e5ff;
    border-bottom: 1px solid #16303d; background: #0d1820; }
  #diagram { padding: 12px; overflow: auto; max-height: calc(100vh - 150px); }
  #diagram .mermaid { min-width: 520px; }
  #modlist { padding: 8px 11px; overflow-y: auto; max-height: calc(100vh - 150px); }
  .mod { padding: 8px 0; border-bottom: 1px solid #142631; }
  .mod:last-child { border-bottom: 0; }
  .modhead { display: flex; align-items: center; justify-content: space-between; }
  .modname { color: #fff; font-weight: bold; }
  .modpkg { color: #6f97a8; font-size: 11px; margin: 2px 0 3px 0; overflow-wrap: anywhere; }
  .moddesc { color: #a9bcc6; font-size: 12px; line-height: 1.4; }
  .pill { display: inline-block; padding: 1px 8px; border-radius: 999px; font-size: 11px;
    border: 1px solid #344b57; }
  .st-ok { border-color: #2e7d32; color: #8bc34a; }
  .st-partial { border-color: #8a6d1b; color: #ffd54f; }
  .st-blocked { border-color: #8b2b2b; color: #ff6e6e; }
  .err { color: #ff6e6e; padding: 10px; }
  /* ---- Onboarding docs band ---- */
  .docs-band { padding: 6px 12px 48px 12px; border-top: 1px solid #16303d; background: #060a0e; }
  .docs-inner { max-width: 1000px; margin: 0 auto; }
  .docs-band > .docs-inner > h2 { color:#00e5ff; font-size:16px; margin: 14px 0 4px 0; }
  .docs-lead { color:#8ea0aa; font-size:12px; margin: 0 0 8px 0; }
  .docs-toc { position: sticky; top: 0; background:#060a0e; padding:10px 0; display:flex;
    flex-wrap:wrap; gap:6px; border-bottom:1px solid #16303d; z-index: 5; }
  .toc-link { color:#9fb3bd; text-decoration:none; font-size:11px; border:1px solid #234450;
    padding:2px 8px; border-radius:999px; }
  .toc-link:hover { color:#00e5ff; border-color:#00e5ff; }
  .docs-body article { padding: 16px 0 8px 0; border-bottom: 1px solid #122430; scroll-margin-top: 54px; }
  .docs-body article:last-child { border-bottom: 0; }
  .docs-body h3 { color:#00e5ff; font-size:15px; margin: 4px 0 10px 0; }
  .docs-body h4 { color:#cfe6ef; font-size:13px; margin: 14px 0 4px 0; }
  .docs-body p { line-height:1.65; color:#c4d4dd; margin: 7px 0; }
  .docs-body ul, .docs-body ol { margin: 6px 0; padding-left: 22px; }
  .docs-body li { line-height:1.6; color:#c4d4dd; margin: 4px 0; }
  .docs-body b { color:#eaf3f7; }
  .docs-body i { color:#bcd5df; }
  .docs-body code { background:#0d1820; border:1px solid #16303d; border-radius:3px;
    padding:0 4px; color:#9ae6a0; font-size:12px; }
  .docs-body pre.code { background:#0a1016; border:1px solid #16303d; border-radius:6px;
    padding:11px 13px; overflow:auto; color:#bcd5df; line-height:1.55; font-size:12px; }
  .docs-body pre.code code { background:none; border:0; padding:0; }
  .docs-body table { border-collapse: collapse; width:100%; margin:10px 0; font-size:12px; }
  .docs-body th, .docs-body td { border:1px solid #16303d; padding:5px 8px; text-align:left; vertical-align:top; }
  .docs-body th { background:#0d1820; color:#cfe6ef; }
  .callout { background:#10241a; border:1px solid #2e7d32; border-left:3px solid #2e7d32;
    border-radius:6px; padding:10px 12px; margin:11px 0; color:#cfe9d2; line-height:1.6; }
  .callout.warn { background:#241f10; border-color:#8a6d1b; border-left-color:#8a6d1b; color:#f0e3bf; }
  .callout.block { background:#2a0f12; border-color:#8b2b2b; border-left-color:#8b2b2b; color:#f3c9c9; }
</style>
</head>
<body>
__NAV__
<div class="hdr">
  <h1>VNS — Mimari &amp; Projeye Giriş</h1>
  <div class="sub">Üstte modül grafiği ve durum tablosu (mimari bakış); aşağıda projeye sıfırdan giriş dokümanları. Veri akışı: kamera + referans harita &rarr; özellikler &rarr; eşleştirme &rarr; low/high-rate konumlandırıcılar &rarr; füzyon &rarr; navigasyon durumu &rarr; otopilot. Renk = güncel durum.</div>
  <div class="legend">
    <span><span class="dot" style="background:#2e7d32"></span>ok / validated</span>
    <span><span class="dot" style="background:#8a6d1b"></span>partial / debt</span>
    <span><span class="dot" style="background:#8b2b2b"></span>blocked (research)</span>
    <span><span class="dot" style="background:#2a3f4a"></span>I/O · external</span>
  </div>
  <div style="margin-top:8px"><a href="#docs" style="color:#08121a;background:#00e5ff;text-decoration:none;font-weight:bold;padding:4px 12px;border-radius:4px;display:inline-block;">&#9662; Projeye Giriş Dokümanları</a></div>
</div>
<main>
  <section>
    <h2>Module graph</h2>
    <div id="diagram"><pre class="mermaid">__MERMAID__</pre></div>
  </section>
  <section>
    <h2>Modules &amp; status</h2>
    <div id="modlist">__MODULES__</div>
  </section>
</main>
<div class="docs-band" id="docs">
  <div class="docs-inner">
    <h2>Projeye Giriş (Onboarding)</h2>
    <p class="docs-lead">Konuya yabancı biri için, basit dille, adım adım. Üstteki grafik &ldquo;ne nereye bağlanıyor&rdquo;ı; aşağıdaki bölümler &ldquo;ne, neden, nasıl ve nerede kaldık&rdquo;ı anlatır.</p>
    __DOCS__
  </div>
</div>
<script src="https://cdn.jsdelivr.net/npm/mermaid@10.9.1/dist/mermaid.min.js"></script>
<script>
  try {
    mermaid.initialize({ startOnLoad: true, theme: 'dark', securityLevel: 'loose',
      flowchart: { htmlLabels: true, curve: 'basis', nodeSpacing: 28, rankSpacing: 40 } });
  } catch (e) {
    document.getElementById('diagram').innerHTML =
      '<div class="err">mermaid failed to load (offline CDN?). Graph spec is below as text.</div>'
      + '<pre style="white-space:pre-wrap;color:#9fb3bd">' + (window.__mmsrc || '') + '</pre>';
  }
</script>
</body>
</html>"""
    # Escape the <br/> in the mermaid spec so the browser does NOT turn them into
    # real <br> DOM nodes (which mermaid's textContent read would drop); as
    # &lt;br/&gt; they survive as literal text and mermaid (htmlLabels) renders
    # them as in-label line breaks.
    page = page.replace("__MERMAID__", mermaid.replace("<br/>", "&lt;br/&gt;"))
    page = page.replace("__MODULES__", modules_html)
    page = page.replace("__DOCS__", docs_html)
    return page.replace("__NAV__", _nav_bar_html("architecture"))


def make_html(db_path: str) -> str:
    by_zoom = get_tile_bounds(db_path)

    if not by_zoom:
        center_lat, center_lon, total = 20, 0, 0
        regions = []
        min_tile_zoom, max_tile_zoom = 1, 19
    else:
        all_lats, all_lons = [], []
        for info in by_zoom.values():
            all_lats.extend([info["lat_min"], info["lat_max"]])
            all_lons.extend([info["lon_min"], info["lon_max"]])
        center_lat = sum(all_lats) / len(all_lats)
        center_lon = sum(all_lons) / len(all_lons)
        total = sum(len(info["tiles"]) for info in by_zoom.values())
        regions = cluster_regions(by_zoom)
        min_tile_zoom = min(by_zoom.keys())
        max_tile_zoom = max(by_zoom.keys())

    # "Config default" (empty value) makes the runtime use the selected
    # config's own zoom + FAISS index instead of overriding to a generic
    # data/faiss_z{zoom}.index. Explicit zooms are still offered. Tile Zoom
    # DEFAULTS to z15 (the project's standard zoom) when it is available; the
    # client refreshTileZoomOptions() applies the same z15 default after fetch.
    _zoom_default = 15 if 15 in by_zoom else None
    flight_zoom_options = (
        '<option value=""'
        + (' selected' if _zoom_default is None else '')
        + '>Config default</option>\n'
        + "\n".join(
            f'<option value="{z}"'
            + (' selected' if z == _zoom_default else '')
            + f'>z{z} ({len(by_zoom[z]["tiles"]):,} tiles)</option>'
            for z in sorted(by_zoom.keys())
        )
    )

    # Dataset/config selector — GUI no longer hard-codes "atlas_local".
    available_configs = list_config_profiles()
    default_config = next(
        (c for c in ("eskisehir_z15_dinov3_vlad", "eskisehir_z15", "eskisehir_z14", "atlas_local")
         if c in available_configs),
        available_configs[0] if available_configs else "atlas_local",
    )
    config_options = "\n".join(
        f'<option value="{name}"{" selected" if name == default_config else ""}>{name}</option>'
        for name in available_configs
    ) or '<option value="atlas_local" selected>atlas_local</option>'

    return f"""<!DOCTYPE html>
<html>
<head>
<title>VNS Tile Viewer — {total:,} tiles</title>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" />
<link rel="stylesheet" href="https://unpkg.com/leaflet-draw@1.0.4/dist/leaflet.draw.css" />
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<script src="https://unpkg.com/leaflet-draw@1.0.4/dist/leaflet.draw.js"></script>
<style>
  /* Single source of truth for the fixed nav-bar height (34px strip + 1px
     border). Every map/overlay/Leaflet-control top offset is derived from this
     so nothing can sit under the bar. */
  :root {{ --nav-h: 35px; }}
  body {{ margin: 0; padding: 0; font-family: monospace; }}
  /* The map fills the viewport BELOW the nav bar; every floating panel and
     Leaflet control is offset from --nav-h so none is clipped by the bar. */
  #map {{ position: absolute; top: var(--nav-h); left: 0; right: 0; bottom: 0; }}

  .panel {{
    position: absolute; z-index: 1000;
    background: rgba(0,0,0,0.88); color: #ddd; padding: 12px 16px;
    border-radius: 8px; font-size: 12px; border: 1px solid #555;
  }}

  /* Leaflet zoom (+/-) and layers controls live inside #map at its top edge.
     #map already starts at --nav-h, but give the top controls a little extra
     breathing room so they never touch the nav border. */
  .leaflet-top {{ margin-top: 8px; }}
  .leaflet-draw.leaflet-control {{ margin-top: 46px; }}
  .panel-title {{
    display: flex; align-items: center; justify-content: space-between; gap: 8px;
    margin-bottom: 8px;
    cursor: move; user-select: none; touch-action: none;
  }}
  .panel-title:active {{ cursor: grabbing; }}
  .panel-title h3, .panel-title b {{ margin: 0; }}
  .panel.dragging {{
    opacity: 0.92;
    box-shadow: 0 8px 28px rgba(0,0,0,0.6);
  }}
  .panel-collapse {{
    background: #333; color: #fff; border: 1px solid #666; border-radius: 3px;
    cursor: pointer; font-family: monospace; font-size: 12px; line-height: 1;
    width: 22px; height: 22px; padding: 0;
  }}
  .panel.collapsed {{
    width: auto !important; min-width: 0 !important; max-height: none !important;
    overflow: visible !important; padding: 8px 10px;
  }}
  .panel.collapsed .panel-body {{ display: none; }}
  #flight-panel {{
    top: calc(var(--nav-h) + 10px); right: 10px; width: 310px;
    max-height: calc(100vh - var(--nav-h) - 200px); overflow-y: auto;
    border-color: #00bcd4;
  }}
  /* Live Metrics is its own draggable/collapsible panel (split out of the
     flight panel) so the operator can move/hide it independently. */
  #live-metrics-panel {{
    bottom: 10px; right: 10px; width: 310px; max-height: 46vh; overflow-y: auto;
    border-color: #8bc34a;
  }}
  #live-metrics-panel h3 {{ margin: 0 0 8px 0; color: #8bc34a; font-size: 15px; }}
  #live-metrics-panel .metric {{ color: #aaa; margin: 3px 0; }}
  #live-metrics-panel .metric b {{ color: #fff; }}
  #live-metrics-panel .live-head {{
    color: #8bc34a; font-weight: bold; margin: 6px 0 3px; font-size: 12px;
  }}
  #live-metrics-panel .pill {{
    display: inline-block; padding: 1px 7px; border-radius: 9px; font-size: 11px;
    border: 1px solid #2a3a44;
  }}
  #live-metrics-panel .pill.fused {{ color: #00e5ff; border-color: #00e5ff; }}
  #live-metrics-panel .pill.raw {{ color: #ffd54f; border-color: #ffd54f; }}
  /* Collapsed-by-default analysis panels — anchored so they never stack at
     top:0 under the nav bar. */
  #error-graph-panel {{ left: 10px; bottom: 96px; width: 300px; }}
  #stats-panel {{ left: 10px; bottom: 52px; width: 300px; }}
  #faiss-panel {{ left: 10px; bottom: 10px; width: 300px; }}
  /* The flight-panel param groups (common / low-rate / high-rate). */
  #flight-panel .group-head {{
    color: #00e5ff; font-weight: bold; margin: 10px 0 4px; font-size: 12px;
    text-transform: uppercase; letter-spacing: 0.4px;
    border-top: 1px solid #1f3a45; padding-top: 8px;
  }}
  #flight-panel .group-head:first-of-type {{ border-top: none; padding-top: 0; }}
  #flight-panel h3 {{ margin: 0 0 8px 0; color: #00e5ff; font-size: 15px; }}
  #flight-panel .row {{ margin: 5px 0; display: flex; align-items: center; gap: 6px; }}
  #flight-panel label {{ color: #aaa; width: 92px; flex: 0 0 92px; }}
  #flight-panel select, #flight-panel input {{
    min-width: 0; flex: 1;
    background: #222; color: #fff; border: 1px solid #555;
    padding: 3px 6px; font-family: monospace; border-radius: 3px;
  }}
  #flight-panel input[type="checkbox"] {{
    flex: 0 0 auto; width: 16px; height: 16px; padding: 0;
  }}
  #flight-panel .btn {{
    margin: 8px 3px 0 0; padding: 6px 10px; border: none; border-radius: 4px;
    cursor: pointer; font-family: monospace; font-size: 12px; font-weight: bold;
  }}
  #flight-panel .primary {{ background: #00bcd4; color: #001417; }}
  #flight-panel .danger {{ background: #b53a3a; color: #fff; }}
  #flight-panel .quiet {{ background: #444; color: #fff; }}
  #flight-panel .btn:disabled {{ opacity: 0.45; cursor: not-allowed; }}
  #flight-panel .metric {{ color: #aaa; margin: 3px 0; }}
  #flight-panel .metric b {{ color: #fff; }}
  #flight-panel .mini-btn {{
    background: #333; color: #fff; border: 1px solid #555; border-radius: 3px;
    cursor: pointer; font-family: monospace; font-size: 11px; padding: 4px 7px;
    margin: 2px 2px 2px 0;
  }}
  #flight-panel .mini-btn:hover {{ border-color: #00e5ff; }}
  #route-save-status {{ color: #aaa; min-height: 14px; margin-top: 3px; }}
  #flight-status {{ color: #00e5ff; }}
  #flight-panel details.section {{
    margin: 8px 0; border: 1px solid #2a3a44; border-radius: 5px;
    background: rgba(255,255,255,0.02);
  }}
  #flight-panel details.section > summary {{
    cursor: pointer; padding: 6px 8px; font-weight: bold; color: #00e5ff;
    list-style: none; user-select: none; border-radius: 5px;
  }}
  #flight-panel details.section > summary::-webkit-details-marker {{ display: none; }}
  #flight-panel details.section > summary::before {{ content: "\\25B8  "; color: #6f8593; }}
  #flight-panel details.section[open] > summary::before {{ content: "\\25BE  "; }}
  #flight-panel details.section .section-body {{ padding: 4px 8px 8px; }}
  #flight-panel details.section.disabled > summary {{ color: #7a8699; }}
  #flight-panel .hr-scaffold {{ opacity: 0.55; }}
  #flight-panel .hr-scaffold input, #flight-panel .hr-scaffold select {{
    background: #1a1f24; color: #8a98a2; border-color: #333;
  }}
  #flight-panel .scaffold-note {{
    color: #ffb37a; font-size: 11px; margin: 4px 0 2px; line-height: 1.35;
  }}
  #flight-panel .fusion-only {{ display: none; }}
  #flight-panel.fusion-on .fusion-only {{ display: flex; }}
  #flight-panel .live-metrics .metric {{ margin: 2px 0; }}
  #flight-panel .live-head {{
    color: #8bc34a; font-weight: bold; margin: 6px 0 3px; font-size: 12px;
  }}
  #flight-panel .pill {{
    display: inline-block; padding: 1px 7px; border-radius: 9px; font-size: 11px;
    border: 1px solid #2a3a44;
  }}
  #flight-panel .pill.fused {{ color: #00e5ff; border-color: #00e5ff; }}
  #flight-panel .pill.raw {{ color: #ffd54f; border-color: #ffd54f; }}
  #faiss-results table, #lightglue-verify table {{ width: 100%; border-collapse: collapse; margin-top: 8px; }}
  #faiss-results th, #faiss-results td,
  #lightglue-verify th, #lightglue-verify td {{
    text-align: right; border-bottom: 1px solid #333; padding: 3px 2px;
  }}
  #faiss-results th:first-child, #faiss-results td:first-child,
  #lightglue-verify th:first-child, #lightglue-verify td:first-child {{ text-align: left; }}
  #faiss-panel {{ border-color: #ffd54f; }}
  #faiss-panel h3 {{ color: #ffd54f; }}
  #camera-panel {{
    left: 60px; top: calc(var(--nav-h) + 10px); width: 260px;
    border-color: #00bcd4;
  }}
  #camera-panel h3 {{ margin: 0 0 8px 0; color: #00e5ff; font-size: 15px; }}
  #camera-frame {{
    display: block; width: 224px; height: 224px; object-fit: contain;
    background: #111; border: 1px solid #444; margin: 0 auto;
  }}
  #camera-wrap {{
    position: relative; width: 224px; height: 224px; margin: 0 auto;
    transform: rotate(-90deg);
    transform-origin: center center;
  }}
  #lightglue-canvas {{
    position: absolute; top: 0; left: 0; width: 224px; height: 224px;
    pointer-events: none;
  }}
  #camera-empty {{ color: #777; text-align: center; padding: 72px 0; border: 1px solid #333; }}
  #lightglue-panel {{
    left: 60px; top: 320px; width: 360px; border-color: #8bc34a;
  }}
  #lightglue-panel h3 {{ margin: 0 0 8px 0; color: #8bc34a; font-size: 15px; }}
  #lightglue-panel .metric {{ color: #aaa; margin: 3px 0; }}
  #lightglue-panel .metric b {{ color: #fff; }}
  #match-viz {{
    display: block; width: 100%; margin-top: 8px;
    border: 1px solid #444; border-radius: 4px; background: #111;
  }}
  .candidate-dot {{
    width: 8px; height: 8px; border-radius: 50%;
    background: #ffd54f; border: 1px solid #111;
  }}
  .spinner {{ display: inline-block; animation: spin 1s linear infinite; }}
  @keyframes spin {{ to {{ transform: rotate(360deg); }} }}
</style>
</head>
<body>
<div style="position:fixed;top:0;left:0;right:0;z-index:1300;">{_nav_bar_html("map")}</div>
<div id="map"></div>

<div id="flight-panel" class="panel">
  <h3>VBN Test Flight</h3>

  <!-- ===== COMMON / general params (apply to the whole flight) ===== -->
  <div class="group-head" title="General settings that apply to the whole simulated flight.">Common</div>
  <div class="metric" title="How many waypoints are in the route the UAV will fly.">Route: <b id="route-count">0 points</b></div>
  <div class="row">
    <label title="Pick a saved or benchmark route, then Load it onto the map. The active route is remembered as you move between Atlas pages.">Saved Route</label>
    <select id="route-select" title="Pick a saved or benchmark route to load onto the map."></select>
  </div>
  <div>
    <button class="mini-btn" onclick="loadSelectedRoute()" title="Draw the selected route on the map and make it the active flight path.">Load</button>
    <button class="mini-btn" onclick="saveCurrentRoute()" title="Save the route currently drawn on the map under a name you choose.">Save</button>
    <button class="mini-btn" onclick="deleteSelectedRoute()" title="Delete the selected saved route.">Delete</button>
  </div>
  <div id="route-save-status"></div>
  <div class="row"><label title="Save every frame of this flight to a recording you can scrub later on the Replay page.">Record</label><input id="flight-record" type="checkbox" checked title="Save every frame to a recording for the Replay page."></div>
  <div class="row">
    <label title="The imagery dataset + matcher config the UAV localizes against (defines the satellite tiles, FAISS index and zoom).">Dataset</label>
    <select id="flight-config" title="The imagery dataset / config to localize against.">
      {config_options}
    </select>
  </div>
  <div class="row">
    <label title="Which image-matching method turns a camera frame into a position fix. faiss = fast nearest-neighbour retrieval over tile embeddings.">Matcher</label>
    <select id="flight-matcher" title="Image-matching method used to localize each frame.">
      <option value="template">template</option>
      <option value="faiss" selected>faiss</option>
      <option value="patch">patch</option>
      <option value="lightglue">lightglue</option>
    </select>
  </div>
  <div class="row">
    <label title="Satellite tile zoom level to match against. 'Config default' uses the zoom baked into the selected dataset.">Tile Zoom</label>
    <select id="flight-tile-zoom" title="Satellite tile zoom level to match against.">
      {flight_zoom_options}
    </select>
  </div>
  <div class="row"><label title="Camera frame rate in frames per second. 10 = ten frames every second; 0.1 = one frame every ten seconds. This is FPS directly.">Camera FPS</label><input id="flight-record-hz" type="number" value="10" min="0.05" step="0.5" title="Camera frame rate, in frames per second (FPS). 10 = 10 frames/sec."></div>
  <div class="row"><label title="Flight altitude above ground in feet. Higher = each camera frame covers more ground (smaller scale).">Altitude ft</label><input id="flight-alt-ft" type="number" value="2400" min="50" step="25" title="Flight altitude above ground, in feet."></div>
  <div class="row"><label title="Camera field of view in degrees — the angular width the lens sees. Wider FOV = more ground per frame.">FOV deg</label><input id="flight-fov" type="number" value="60" min="10" max="120" step="5" title="Camera field of view, in degrees."></div>
  <div class="row"><label title="Playback speed multiplier for the simulated flight. 1 = real-time, higher runs the flight faster.">Speed</label><input id="flight-speed" type="number" value="1" min="0" step="0.25" title="Simulation playback speed multiplier (1 = real-time)."></div>
  <div class="row"><label title="Keep flying until the whole route is completed (instead of stopping after a fixed time).">Until Done</label><input id="flight-until-done" type="checkbox" checked title="Fly the entire route to completion."></div>
  <div class="row"><label title="Camera realism: add sensor noise + motion blur to each rendered frame instead of using a perfect crop. Default OFF.">Cam Realism</label><input id="flight-camera-realism" type="checkbox" title="Add sensor noise + motion blur to camera frames (camera_realism). Default OFF."></div>

  <!-- ===== LOW-RATE localization params (absolute fix + fusion/scheduler) ===== -->
  <details class="section" id="lowfreq-section" open>
    <summary title="Settings for the low-rate absolute localizer: the satellite-matching fix, its verification, and the fusion/scheduler that coasts between fixes.">Low-Rate Localization</summary>
    <div class="section-body">
      <div class="group-head" title="How the absolute satellite-matching fix is searched and verified.">Low-Rate Params</div>
      <div class="row"><label title="Radius around the predicted position to search the tile database first (metres). Smaller = faster, but can miss if prediction drifts.">Search m</label><input id="flight-search-radius" type="number" value="800" min="0" step="50" title="Primary search radius around the predicted position, in metres."></div>
      <div class="row"><label title="Fallback maximum search radius (metres) used when the small search finds nothing.">Max Search m</label><input id="flight-max-search-radius" type="number" value="3000" min="0" step="50" title="Fallback maximum search radius, in metres."></div>
      <div class="row"><label title="How many candidate tiles the matcher returns and ranks per frame.">Top-K</label><input id="flight-top-k" type="number" value="10" min="1" step="1" title="Number of candidate tiles returned per frame."></div>
      <div class="row"><label title="Draw the LightGlue keypoint-match overlay on the camera frame (extra compute, useful for debugging matches).">LightGlue Viz</label><input id="flight-lightglue-viz" type="checkbox" checked title="Show the LightGlue keypoint-match overlay."></div>
      <div class="row"><label title="Use LightGlue geometric verification to reject false matches before accepting a fix.">LightGlue Verify</label><input id="flight-verify" type="checkbox" checked title="Reject false matches with LightGlue geometric verification."></div>
      <div class="group-head" title="Fusion filter + scheduler: coast on dead-reckoning between fixes and gate bad fixes.">Fusion &amp; Scheduler (wired)</div>
      <div class="row"><label title="Blend fixes with a Kalman filter so the track coasts smoothly between low-rate fixes instead of jumping.">Use Fusion</label><input id="flight-use-fusion" type="checkbox" title="Smooth the track with a fusion filter between fixes."></div>
      <div class="row"><label title="Run the relocalizer only every Nth frame and coast on dead-reckoning in between (needs fusion to coast). 1 = relocalize every frame.">Low-rate 1/N</label><input id="flight-low-rate-n" type="number" value="1" min="1" step="1" title="Relocalize once every N frames (1 = every frame)."></div>
      <div class="row fusion-only"><label title="Mahalanobis chi-square gate width for accepting a low-rate fix. Larger = more permissive.">Gate k</label><input id="flight-fusion-gate-k" type="number" value="3.0" min="0" step="0.5" title="Chi-square gate width for accepting a fix."></div>
      <div class="row"><label title="Optional: force a relocalization whenever predicted 1-sigma uncertainty exceeds this many metres. Blank = off.">Uncert m</label><input id="flight-low-rate-uncert" type="number" placeholder="off" min="0" step="10" title="Force a relocalization above this uncertainty (metres). Blank = off."></div>
      <div class="row"><label title="Force a relocalization on track loss even within the 1/N schedule.">Run on loss</label><input id="flight-low-rate-on-loss" type="checkbox" checked title="Force a relocalization when the track is lost."></div>
    </div>
  </details>

  <details class="section" id="highfreq-section">
    <summary title="High-rate visual frame-to-frame tracker (M2). Drives fusion.predict() on coast frames from a real frame-to-frame visual measurement instead of a perfect ground-truth dead-reckon.">High-Rate Tracker</summary>
    <div class="section-body">
      <div class="group-head" title="High-rate (visual frame-to-frame) tracker params, wired to the runtime.">High-Rate Params</div>
      <div class="scaffold-note">high_rate only runs on coast frames — enable Fusion and set 'Low-rate 1/N' &gt; 1 to exercise it.</div>
      <div class="row"><label title="Enable high_rate: use the visual frame-to-frame tracker on coast frames instead of perfect ground-truth dead-reckoning. Needs Use Fusion ON + Low-rate 1/N &gt; 1. Default OFF.">Enable HR</label><input id="flight-high-rate" type="checkbox" title="Enable high_rate (visual frame-to-frame). Use the visual tracker on coast frames instead of perfect ground-truth; needs Use Fusion ON + Low-rate 1/N &gt; 1. Default OFF."></div>
      <div class="row"><label title="Optional ground-sample-distance (metres/pixel) for the high-rate tracker's frame rendering. Blank = use the mosaic GSD.">HR GSD m</label><input id="flight-high-rate-gsd" type="number" placeholder="auto" min="0" step="0.1" title="high_rate_gsd_m: ground-sample-distance in metres/pixel for the high-rate tracker. Blank = use the mosaic GSD."></div>
      <div class="row"><label title="high_rate_backend: which frame-to-frame tracker to use. 'patch' = DINOv3 patch-grid correlation (coarse, ~1-patch granularity); 'lightglue' = SuperPoint+LightGlue keypoint matching (sub-pixel). Default patch.">HR backend</label><select id="flight-high-rate-backend" title="high_rate_backend: 'patch' (DINOv3 patch grid, coarse) | 'lightglue' (SuperPoint+LightGlue keypoints, sub-pixel). Default patch."><option value="patch" selected>patch (DINOv3)</option><option value="lightglue">lightglue</option></select></div>
      <div class="row"><label title="high_rate_match_interval (lightglue backend only): match frames this many apart; in-between frames coast on a constant-velocity extrapolation. 1 = match every consecutive pair. Larger = cheaper but coarser. Default 5.">HR match interval</label><input id="flight-high-rate-match-interval" type="number" value="5" min="1" step="1" title="high_rate_match_interval (lightglue only): frames between SuperPoint+LightGlue matches; in-between frames extrapolate. 1 = every pair. Default 5."></div>
    </div>
  </details>

  <button class="btn primary" onclick="startTestFlight()" title="Start the simulated flight with the settings above.">Start</button>
  <button class="btn quiet" id="flight-pause-btn" onclick="togglePauseTestFlight()" disabled title="Pause / resume the running flight (Spacebar).">Pause</button>
  <button class="btn danger" onclick="stopTestFlight()" title="Stop the running flight.">Stop</button>
  <button class="btn quiet" onclick="clearRoute()" title="Remove the route drawn on the map.">Clear</button>
  <button class="btn quiet" onclick="startRecordAllRoutes()" title="Run every saved route sequentially with this config, one recording each.">Record all routes</button>
</div>

<!-- Live Metrics is now its OWN draggable / collapsible panel (split out of the
     flight panel) but is populated by the same live flight data. -->
<div id="live-metrics-panel" class="panel">
  <h3>Live Metrics</h3>
  <div class="metric">Status: <b id="flight-status">idle</b> <span id="flight-fused-pill" class="pill raw" style="display:none;">raw</span></div>
  <div class="metric">Frame: <b id="flight-frame">-</b></div>
  <div class="metric" title="Cumulative length of the true flight path flown so far (sum of distances between consecutive true positions).">Path flown: <b id="flight-path-len">-</b></div>
  <div class="metric">Tile zoom: <b id="flight-zoom">-</b></div>
  <div class="metric">Schedule: <b id="flight-schedule">-</b></div>
  <div class="metric">Uncertainty: <b id="flight-uncert">-</b></div>
  <div class="metric">Localization FPS: <b id="flight-fps">-</b></div>
  <div class="metric">Matches / inliers: <b id="flight-match-inl">-</b></div>
  <div class="metric">Query KP: <b id="flight-qkp">-</b></div>
  <div class="metric">Candidates / top-1 score: <b id="flight-cand">-</b></div>
  <div class="metric">Error: <b id="flight-error">-</b></div>
  <div class="metric">Mean: <b id="flight-mean">-</b></div>
  <div class="metric">CEP50: <b id="flight-cep50">-</b></div>
  <div class="metric">CEP90: <b id="flight-cep90">-</b></div>
  <div class="live-head">Summary</div>
  <div class="metric">Valid / held / skipped: <b id="flight-vhs">0 / 0 / 0</b></div>
  <div class="metric">False-lock (&gt;200m): <b id="flight-fl">0</b></div>
</div>

<div id="error-graph-panel" class="panel collapsed">
  <h3>Error Graph</h3>
  <canvas id="error-graph-canvas" width="280" height="140" style="width:100%;background:#10141c;border-radius:4px;"></canvas>
  <div style="margin-top:6px;">
    <div class="metric">Cur: <b id="eg-cur">-</b></div>
    <div class="metric">Max: <b id="eg-max">-</b></div>
    <div class="metric">Mean: <b id="eg-mean">-</b></div>
  </div>
</div>

<div id="stats-panel" class="panel collapsed">
  <h3>Flight Stats</h3>
  <div class="metric">CEP50: <b id="st-cep50">-</b></div>
  <div class="metric">CEP90: <b id="st-cep90">-</b></div>
  <div class="metric">Mean: <b id="st-mean">-</b></div>
  <div class="metric">Max: <b id="st-max">-</b></div>
  <div class="metric">Accepted: <b id="st-acc">0</b></div>
  <div class="metric">Held: <b id="st-held">0</b></div>
  <div class="metric">False-lock (&gt;200m): <b id="st-fl">0</b></div>
  <canvas id="stats-scatter" width="280" height="120" style="width:100%;background:#10141c;border-radius:4px;margin-top:6px;"></canvas>
  <div style="color:#7a8699;">score &#8596; error (green ok / red false-lock; needs LightGlue viz)</div>
</div>

<div id="faiss-panel" class="panel collapsed">
  <h3>FAISS Retrieval</h3>
  <div id="faiss-results"><div style="color:#7a8699;">no flight data</div></div>
</div>

<div id="camera-panel" class="panel">
  <h3>Camera Frame</h3>
  <div id="camera-wrap" style="display:none;">
    <img id="camera-frame" alt="">
    <canvas id="lightglue-canvas" width="224" height="224"></canvas>
  </div>
  <div id="camera-empty">waiting</div>
</div>

<div id="lightglue-panel" class="panel collapsed">
  <h3>LightGlue Matches</h3>
  <div class="metric">Status: <b id="lightglue-status">off</b></div>
  <div class="metric">Matches: <b id="lightglue-matches">-</b></div>
  <div class="metric">Inliers: <b id="lightglue-inliers">-</b></div>
  <div class="metric">Query KP: <b id="lightglue-query-kp">-</b></div>
  <div class="metric">Mosaic KP: <b id="lightglue-mosaic-kp">-</b></div>
  <div class="metric">Score: <b id="lightglue-score">-</b></div>
  <button class="mini-btn" onclick="window.open('/match-detail', '_blank')">Detailed View</button>
  <div id="lightglue-verify"></div>
  <div id="match-wrap" style="display:none;">
    <img id="match-viz" alt="">
  </div>
</div>

<script>
var map = L.map('map').setView([{center_lat}, {center_lon}], 3);

// Estimate-source legend: HIGH (high_rate coast) vs LOW (low_rate fix).
var estLegend = L.control({{ position: 'bottomleft' }});
estLegend.onAdd = function() {{
  var d = L.DomUtil.create('div', 'est-legend');
  d.style.cssText = 'background:rgba(7,16,20,0.82);color:#e8eef2;padding:6px 9px;' +
    'border-radius:6px;font:12px sans-serif;line-height:1.5;box-shadow:0 1px 4px rgba(0,0,0,0.5);';
  d.innerHTML =
    '<div><span style="color:#f44336;">&#9679;</span> HIGH (high_rate)</div>' +
    '<div><span style="color:#00c853;">&#9632;</span> LOW (low_rate)</div>' +
    '<div><span style="color:#ff4da6;">&#9648;</span> final output (footprint)</div>';
  return d;
}};
estLegend.addTo(map);

// Base layers: switch freely between online map and online satellite.
var osm = L.tileLayer('https://{{s}}.tile.openstreetmap.org/{{z}}/{{x}}/{{y}}.png', {{
  maxZoom: 19, attribution: '&copy; OSM'
}});
var esriSat = L.tileLayer(
  'https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{{z}}/{{y}}/{{x}}',
  {{ maxZoom: 19, attribution: 'Tiles &copy; Esri World Imagery' }}
);

// Overlay: the tiles actually downloaded into the local DB.
var customTiles = L.tileLayer('/tiles/{{z}}/{{x}}/{{y}}.png', {{
  maxZoom: 19, minZoom: {min_tile_zoom}, maxNativeZoom: {max_tile_zoom},
  tms: false, opacity: 1.0,
  attribution: 'VNS Tiles'
}});

// Default view: online satellite base with your downloaded tiles on top.
esriSat.addTo(map);
customTiles.addTo(map);
customTiles.bringToFront();

L.control.layers(
  {{ "Satellite (Esri)": esriSat, "Map (OSM)": osm }},
  {{ "Downloaded tiles": customTiles }},
  {{ collapsed: true, position: 'topright' }}
).addTo(map);
// Keep the local downloaded tiles drawn above whichever base is active.
map.on('baselayerchange', function() {{
  if (map.hasLayer(customTiles)) customTiles.bringToFront();
}});

// Draw control — route polyline only. Tile download/removal lives on /dataset.
var routeItems = new L.FeatureGroup();
map.addLayer(routeItems);

var drawControl = new L.Control.Draw({{
  draw: {{
    rectangle: false,
    polyline: {{
      shapeOptions: {{ color: '#00e5ff', weight: 3, opacity: 0.9 }}
    }},
    polygon: false, circle: false, marker: false, circlemarker: false
  }},
  edit: {{ featureGroup: routeItems }}
}});
map.addControl(drawControl);

var routeLayer = null;
var routePoints = [];
var savedRoutes = {json.dumps(routes_response(regions)["routes"])};
var trueMarker = null;
var estimatedMarker = null;
var footprintLayer = null;
var estimatedFootprintLayer = null;
var compareAreaLayer = null;
var errorLine = null;
var candidateLayer = L.layerGroup().addTo(map);
var pollTimer = null;
var flightErrorSeries = [];
var flightLastPlotFrame = -1;

map.on(L.Draw.Event.CREATED, function(e) {{
  if (e.layerType === 'polyline') {{
    setRoute(e.layer);
    persistActiveRoute('');  // hand-drawn route (no saved name)
  }}
}});

map.on(L.Draw.Event.EDITED, function(e) {{
  e.layers.eachLayer(function(layer) {{
    if (layer === routeLayer) {{ updateRoutePoints(); persistActiveRoute(); }}
  }});
}});

function setRoute(layer) {{
  routeItems.clearLayers();
  routeLayer = layer;
  routeItems.addLayer(routeLayer);
  updateRoutePoints();
}}

function setRouteFromPoints(points, fit) {{
  if (!points || points.length < 2) return;
  var latLngs = points.map(function(p) {{ return [p.lat, p.lon]; }});
  var layer = L.polyline(latLngs, {{
    color: '#00e5ff', weight: 3, opacity: 0.95
  }});
  setRoute(layer);
  if (fit) map.fitBounds(layer.getBounds(), {{padding: [60, 60]}});
}}

function updateRoutePoints() {{
  if (!routeLayer) {{
    routePoints = [];
  }} else {{
    routePoints = routeLayer.getLatLngs().map(function(p) {{
      return {{ lat: p.lat, lon: p.lng }};
    }});
  }}
  document.getElementById('route-count').textContent = routePoints.length + ' points';
}}

function refreshRouteSelect() {{
  var select = document.getElementById('route-select');
  var previous = select.value;
  select.innerHTML = '';
  savedRoutes.forEach(function(route) {{
    var option = document.createElement('option');
    option.value = route.name;
    option.textContent = route.name + (route.readonly ? ' (auto)' : '');
    select.appendChild(option);
  }});
  if (previous) select.value = previous;
}}

function routeByName(name) {{
  return savedRoutes.find(function(route) {{ return route.name === name; }});
}}

function loadSelectedRoute() {{
  var route = routeByName(document.getElementById('route-select').value);
  if (!route) return;
  setRouteFromPoints(route.points, true);
  persistActiveRoute(route.name);
  document.getElementById('route-save-status').textContent = 'Loaded ' + route.name;
}}

// Default route is "sweep-1" (C2); fall back to the auto Default Line, then
// whatever exists. Only drawn on the very first open with nothing persisted.
function loadDefaultRoute() {{
  var route = routeByName('sweep-1') || routeByName('Default Line') || savedRoutes[0];
  if (route) {{
    document.getElementById('route-select').value = route.name;
    setRouteFromPoints(route.points, true);
    persistActiveRoute(route.name);
  }}
}}

// ---- Route persistence across page navigation (C9) ----
// We remember the active route (name + actual polyline points) in localStorage
// so navigating away and back restores it instead of resetting to the default.
var ACTIVE_ROUTE_KEY = 'atlasActiveRoute';

function persistActiveRoute(name) {{
  try {{
    localStorage.setItem(ACTIVE_ROUTE_KEY, JSON.stringify({{
      name: name || (document.getElementById('route-select').value || ''),
      points: routePoints
    }}));
  }} catch (e) {{}}
}}

function loadPersistedActiveRoute() {{
  try {{
    var raw = localStorage.getItem(ACTIVE_ROUTE_KEY);
    if (!raw) return false;
    var saved = JSON.parse(raw);
    if (!saved || !saved.points || saved.points.length < 2) return false;
    if (saved.name) {{
      var sel = document.getElementById('route-select');
      // Select the matching option if it still exists in the library.
      if (Array.prototype.some.call(sel.options, function(o) {{ return o.value === saved.name; }})) {{
        sel.value = saved.name;
      }}
    }}
    setRouteFromPoints(saved.points, true);
    return true;
  }} catch (e) {{ return false; }}
}}

// Restore the active route if one was persisted; otherwise draw the default
// (sweep-1) — but only on the very first open with nothing persisted yet.
function restoreOrDefaultRoute() {{
  if (!loadPersistedActiveRoute()) loadDefaultRoute();
}}

function loadRoutesFromServer(loadDefault) {{
  fetch('/api/routes')
    .then(function(r) {{ return r.json(); }})
    .then(function(data) {{
      savedRoutes = data.routes || [];
      refreshRouteSelect();
      if (loadDefault && routePoints.length < 2) restoreOrDefaultRoute();
    }});
}}

function refreshTileZoomOptions(keepCurrent) {{
  var select = document.getElementById('flight-tile-zoom');
  if (!select) return;
  var previous = keepCurrent ? select.value : '';
  fetch('/api/tile-zooms')
    .then(function(r) {{ return r.json(); }})
    .then(function(data) {{
      var zooms = data.zooms || [];
      select.innerHTML = '';
      if (!zooms.length) {{
        var empty = document.createElement('option');
        empty.value = '';
        empty.textContent = 'No downloaded tiles';
        select.appendChild(empty);
        return;
      }}
      zooms.forEach(function(item) {{
        var option = document.createElement('option');
        option.value = String(item.zoom);
        option.textContent = 'z' + item.zoom + ' (' + item.count.toLocaleString() + ' tiles)';
        select.appendChild(option);
      }});
      var values = zooms.map(function(item) {{ return String(item.zoom); }});
      if (previous && values.indexOf(previous) >= 0) {{
        select.value = previous;
      }} else if (values.indexOf('15') >= 0) {{
        // Default Tile Zoom to z15 (the project's standard zoom) when available.
        select.value = '15';
      }} else {{
        select.value = String(zooms[zooms.length - 1].zoom);
      }}
    }});
}}

function saveCurrentRoute() {{
  updateRoutePoints();
  if (routePoints.length < 2) {{
    alert('Draw or load a route before saving.');
    return;
  }}
  var name = prompt('Route name:', document.getElementById('route-select').value || 'Route A');
  if (!name) return;
  fetch('/api/routes/save', {{
    method: 'POST',
    headers: {{ 'Content-Type': 'application/json' }},
    body: JSON.stringify({{ name: name, route: routePoints }})
  }})
    .then(function(r) {{ return r.json().then(function(data) {{ return {{ ok: r.ok, data: data }}; }}); }})
    .then(function(result) {{
      if (!result.ok) {{
        alert(result.data.error || 'Could not save route.');
        return;
      }}
      document.getElementById('route-save-status').textContent = 'Saved ' + result.data.route.name;
      loadRoutesFromServer(false);
      setTimeout(function() {{
        document.getElementById('route-select').value = result.data.route.name;
      }}, 100);
    }});
}}

function deleteSelectedRoute() {{
  var name = document.getElementById('route-select').value;
  var route = routeByName(name);
  if (!route || route.readonly) {{
    alert('Default route cannot be deleted.');
    return;
  }}
  if (!confirm('Delete route "' + name + '"?')) return;
  fetch('/api/routes/delete', {{
    method: 'POST',
    headers: {{ 'Content-Type': 'application/json' }},
    body: JSON.stringify({{ name: name }})
  }})
    .then(function(r) {{ return r.json(); }})
    .then(function() {{
      document.getElementById('route-save-status').textContent = 'Deleted ' + name;
      loadRoutesFromServer(true);
    }});
}}

function clearRoute() {{
  routeItems.clearLayers();
  routeLayer = null;
  routePoints = [];
  document.getElementById('route-count').textContent = '0 points';
  try {{ localStorage.removeItem(ACTIVE_ROUTE_KEY); }} catch (e) {{}}
  clearFlightOverlay();
}}

function clearFlightOverlay() {{
  if (trueMarker) map.removeLayer(trueMarker);
  if (estimatedMarker) map.removeLayer(estimatedMarker);
  if (footprintLayer) map.removeLayer(footprintLayer);
  if (estimatedFootprintLayer) map.removeLayer(estimatedFootprintLayer);
  if (compareAreaLayer) map.removeLayer(compareAreaLayer);
  if (errorLine) map.removeLayer(errorLine);
  trueMarker = null;
  estimatedMarker = null;
  footprintLayer = null;
  estimatedFootprintLayer = null;
  compareAreaLayer = null;
  errorLine = null;
  candidateLayer.clearLayers();
  document.getElementById('camera-wrap').style.display = 'none';
  document.getElementById('camera-empty').style.display = 'block';
  clearLightGlueCanvas();
  resetErrorGraph();
  resetFaissPanel();
  resetFlightStats();
}}

function buildFlightPayload() {{
  var uncertRaw = document.getElementById('flight-low-rate-uncert').value;
  // Camera FPS means FPS directly. The runner derives a "record every Nth sim
  // step" from record_every_n = max(1, int(1/(dt*record_hz))). To make the
  // effective FPS == the entered value for ANY value (incl. >10 and <1) we send
  // dt = 1/FPS and record_hz = FPS, so dt*record_hz = 1 => record_every_n = 1
  // => one recorded frame per sim step => effective FPS = 1/dt = entered FPS.
  var fps = Number(document.getElementById('flight-record-hz').value);
  if (!(fps > 0)) fps = 10;  // guard against blank / zero
  var payload = {{
    config: document.getElementById('flight-config').value,
    matcher: document.getElementById('flight-matcher').value,
    tile_zoom: document.getElementById('flight-tile-zoom').value
      ? Number(document.getElementById('flight-tile-zoom').value)
      : null,
    dt: 1.0 / fps,
    record_hz: fps,
    alt_ft: Number(document.getElementById('flight-alt-ft').value),
    fov_deg: Number(document.getElementById('flight-fov').value),
    search_radius_m: Number(document.getElementById('flight-search-radius').value),
    max_search_radius_m: Number(document.getElementById('flight-max-search-radius').value),
    top_k: Number(document.getElementById('flight-top-k').value),
    speed: Number(document.getElementById('flight-speed').value),
    route_until_complete: document.getElementById('flight-until-done').checked,
    include_match_debug: document.getElementById('flight-lightglue-viz').checked,
    lightglue_verify: document.getElementById('flight-verify').checked,
    // Wired low-rate scheduler + fusion controls (iter_events reads these).
    use_fusion: document.getElementById('flight-use-fusion').checked,
    low_rate_every_n: Math.max(1, Number(document.getElementById('flight-low-rate-n').value) || 1),
    fusion_gate_k: Number(document.getElementById('flight-fusion-gate-k').value),
    low_rate_run_on_loss: document.getElementById('flight-low-rate-on-loss').checked,
    // Track-A runtime flags (all default OFF -> a default run is unchanged).
    high_rate: document.getElementById('flight-high-rate').checked,
    high_rate_backend: document.getElementById('flight-high-rate-backend').value,
    high_rate_match_interval: Math.max(1, Number(document.getElementById('flight-high-rate-match-interval').value) || 5),
    camera_realism: document.getElementById('flight-camera-realism').checked,
    record: document.getElementById('flight-record').checked,
    include_frames: true,
    no_gate: true
  }};
  if (uncertRaw !== '' && !isNaN(Number(uncertRaw))) {{
    payload.low_rate_uncertainty_m = Number(uncertRaw);
  }}
  var hrGsdRaw = document.getElementById('flight-high-rate-gsd').value;
  if (hrGsdRaw !== '' && !isNaN(Number(hrGsdRaw))) {{
    payload.high_rate_gsd_m = Number(hrGsdRaw);
  }}
  return payload;
}}

function postFlightStart(payload) {{
  fetch('/api/test-flight/start', {{
    method: 'POST',
    headers: {{ 'Content-Type': 'application/json' }},
    body: JSON.stringify(payload)
  }})
    .then(function(r) {{ return r.json().then(function(data) {{ return {{ ok: r.ok, data: data }}; }}); }})
    .then(function(result) {{
      if (!result.ok) {{
        document.getElementById('flight-status').textContent = 'error';
        alert(result.data.error || 'Could not start test flight.');
        return;
      }}
      document.getElementById('flight-status').textContent = result.data.status;
      if (pollTimer) clearInterval(pollTimer);
      pollFlight();
      pollTimer = setInterval(pollFlight, 500);
    }})
    .catch(function(err) {{
      document.getElementById('flight-status').textContent = 'error';
      alert('Start failed: ' + err);
    }});
}}

function startTestFlight() {{
  updateRoutePoints();
  if (routePoints.length < 2) {{
    alert('Draw a route polyline with at least two points.');
    return;
  }}
  clearFlightOverlay();
  var payload = buildFlightPayload();
  payload.route = routePoints;
  payload.route_name = document.getElementById('route-select').value || 'route';
  persistActiveRoute();  // keep this route active across page navigation (C9)
  postFlightStart(payload);
}}

// "Record all routes": loop every saved route sequentially with this config.
// The Atlas backend runs them one after another (the runner is single-route),
// writing one JSONL per route under a single recording manifest.
function startRecordAllRoutes() {{
  if (!savedRoutes.length) {{
    alert('No saved routes to record.');
    return;
  }}
  if (!confirm('Run all ' + savedRoutes.length + ' saved routes sequentially with the current config?')) return;
  clearFlightOverlay();
  var payload = buildFlightPayload();
  payload.record = true;  // recording is the point of this button
  payload.record_all_routes = true;
  document.getElementById('flight-record').checked = true;
  postFlightStart(payload);
}}

function stopTestFlight() {{
  fetch('/api/test-flight/stop', {{ method: 'POST' }})
    .then(function() {{ pollFlight(); }});
}}

function togglePauseTestFlight() {{
  var btn = document.getElementById('flight-pause-btn');
  if (!btn || btn.disabled) return;
  var endpoint = btn.dataset.paused === '1'
    ? '/api/test-flight/resume'
    : '/api/test-flight/pause';
  fetch(endpoint, {{ method: 'POST' }})
    .then(function(r) {{ return r.json().then(function(d) {{ return {{ ok: r.ok, data: d }}; }}); }})
    .then(function(res) {{
      if (!res.ok) alert(res.data.error || 'Pause/resume failed.');
      pollFlight();
    }})
    .catch(function(err) {{ alert('Pause/resume failed: ' + err); }});
}}

function isTypingTarget(target) {{
  if (!target) return false;
  var tag = (target.tagName || '').toLowerCase();
  return tag === 'input' || tag === 'textarea' || tag === 'select' || target.isContentEditable;
}}

document.addEventListener('keydown', function(e) {{
  if (e.code !== 'Space') return;
  if (isTypingTarget(e.target)) return;
  var btn = document.getElementById('flight-pause-btn');
  if (!btn || btn.disabled) return;
  e.preventDefault();
  togglePauseTestFlight();
}});

function pollFlight() {{
  fetch('/api/test-flight/state')
    .then(function(r) {{ return r.json(); }})
    .then(function(data) {{
      updateFlightState(data);
      if (['idle', 'finished', 'failed', 'stopped'].indexOf(data.status) >= 0 && pollTimer) {{
        clearInterval(pollTimer);
        pollTimer = null;
      }}
    }})
    .catch(function(err) {{
      document.getElementById('flight-status').textContent = 'poll error';
      if (pollTimer) clearInterval(pollTimer);
      pollTimer = null;
    }});
}}

function updateFlightState(data) {{
  document.getElementById('flight-status').textContent = data.status || 'idle';
  if (data.error) document.getElementById('flight-error').textContent = data.error;
  var cfg = data.config || {{}};
  document.getElementById('flight-zoom').textContent =
    cfg.tile_zoom === null || cfg.tile_zoom === undefined ? '-' : 'z' + cfg.tile_zoom;

  var pauseBtn = document.getElementById('flight-pause-btn');
  if (pauseBtn) {{
    if (data.status === 'running') {{
      pauseBtn.disabled = false; pauseBtn.dataset.paused = '0'; pauseBtn.textContent = 'Pause';
    }} else if (data.status === 'paused') {{
      pauseBtn.disabled = false; pauseBtn.dataset.paused = '1'; pauseBtn.textContent = 'Resume';
    }} else {{
      pauseBtn.disabled = true; pauseBtn.dataset.paused = '0'; pauseBtn.textContent = 'Pause';
    }}
  }}

  var metrics = data.metrics || {{}};
  document.getElementById('flight-mean').textContent = formatMeters(metrics.mean_error_m);
  document.getElementById('flight-cep50').textContent = formatMeters(metrics.cep50_m);
  document.getElementById('flight-cep90').textContent = formatMeters(metrics.cep90_m);
  var pathEl = document.getElementById('flight-path-len');
  if (pathEl) pathEl.textContent = formatMeters(metrics.path_length_m);
  document.getElementById('eg-max').textContent = formatMeters(metrics.max_error_m);
  document.getElementById('eg-mean').textContent = formatMeters(metrics.mean_error_m);
  renderStatsMetrics(metrics);

  // Live summary counters (backend authoritative).
  var valid = metrics.valid_frames == null ? 0 : metrics.valid_frames;
  var held = metrics.held_frames == null ? 0 : metrics.held_frames;
  var skipped = metrics.skipped_frames == null ? 0 : metrics.skipped_frames;
  document.getElementById('flight-vhs').textContent = valid + ' / ' + held + ' / ' + skipped;
  document.getElementById('flight-fl').textContent = statFalseLocks;

  // Localization FPS: prefer backend fps; else derive from frames / wall elapsed.
  var fps = metrics.fps;
  if ((fps == null || !isFinite(fps)) && data.started_at) {{
    var endT = data.finished_at || (Date.now() / 1000);
    var wall = Math.max(0.001, endT - data.started_at);
    var frames = data.event_count || 0;
    fps = frames > 0 ? frames / wall : null;
  }}
  document.getElementById('flight-fps').textContent =
    (fps == null || !isFinite(fps)) ? '-' : fps.toFixed(2) + ' Hz';

  // Fused vs raw indicator: ON only when this run used fusion.
  var pill = document.getElementById('flight-fused-pill');
  if (pill) {{
    if (cfg.use_fusion) {{
      pill.style.display = 'inline-block';
      pill.className = 'pill fused';
      pill.textContent = 'fused';
    }} else {{
      pill.style.display = 'none';
    }}
  }}

  if (data.latest_event) {{
    drawFlightEvent(data.latest_event);
  }}
}}

var STAT_FL_THRESHOLD_M = 200;
var statFrame = -1;
var statFalseLocks = 0;
var statScatter = [];

function resetFlightStats() {{
  statFrame = -1; statFalseLocks = 0; statScatter = [];
  ['st-cep50', 'st-cep90', 'st-mean', 'st-max'].forEach(function(id) {{
    var el = document.getElementById(id); if (el) el.textContent = '-';
  }});
  ['st-acc', 'st-held', 'st-fl'].forEach(function(id) {{
    var el = document.getElementById(id); if (el) el.textContent = '0';
  }});
  // Live-metrics block (flight panel).
  ['flight-frame', 'flight-path-len', 'flight-schedule', 'flight-uncert', 'flight-fps',
   'flight-match-inl', 'flight-qkp', 'flight-cand', 'flight-error',
   'flight-mean', 'flight-cep50', 'flight-cep90'].forEach(function(id) {{
    var el = document.getElementById(id); if (el) el.textContent = '-';
  }});
  var vhs = document.getElementById('flight-vhs'); if (vhs) vhs.textContent = '0 / 0 / 0';
  var fl = document.getElementById('flight-fl'); if (fl) fl.textContent = '0';
  drawStatsScatter();
}}

// Authoritative running accuracy from the backend (summarize_errors) — same
// numbers the benchmark reports, shown live during a flight.
function renderStatsMetrics(m) {{
  if (!m) return;
  document.getElementById('st-cep50').textContent = formatMeters(m.cep50_m);
  document.getElementById('st-cep90').textContent = formatMeters(m.cep90_m);
  document.getElementById('st-mean').textContent = formatMeters(m.mean_error_m);
  document.getElementById('st-max').textContent = formatMeters(m.max_error_m);
  if (m.valid_frames !== null && m.valid_frames !== undefined) document.getElementById('st-acc').textContent = m.valid_frames;
  if (m.held_frames !== null && m.held_frames !== undefined) document.getElementById('st-held').textContent = m.held_frames;
}}

// Per-frame accumulation the backend metrics don't track: false-lock count and a
// confidence(score) vs error scatter (calibration: do high-score fixes have low
// error?). The geometric score needs LightGlue viz enabled.
function accumulateFlightStats(ev) {{
  if (ev.frame_index <= statFrame) return;
  statFrame = ev.frame_index;
  if (String(ev.status).indexOf('skipped') === 0) return;
  if (ev.estimated_position && ev.error_m !== null && ev.error_m !== undefined) {{
    var fl = ev.error_m > STAT_FL_THRESHOLD_M;
    if (fl) statFalseLocks++;
    var conf = (ev.matcher_debug && ev.matcher_debug.score !== null && ev.matcher_debug.score !== undefined)
      ? ev.matcher_debug.score : null;
    if (conf !== null) statScatter.push({{ conf: conf, err: ev.error_m, fl: fl }});
  }}
  document.getElementById('st-fl').textContent = statFalseLocks;
  drawStatsScatter();
}}

function drawStatsScatter() {{
  var c = document.getElementById('stats-scatter');
  if (!c) return;
  var ctx = c.getContext('2d'), W = c.width, H = c.height;
  var padL = 30, padB = 16, padT = 6, padR = 6;
  ctx.clearRect(0, 0, W, H);
  ctx.fillStyle = '#10141c'; ctx.fillRect(0, 0, W, H);
  ctx.strokeStyle = '#33405a'; ctx.beginPath();
  ctx.moveTo(padL, padT); ctx.lineTo(padL, H - padB); ctx.lineTo(W - padR, H - padB); ctx.stroke();
  ctx.fillStyle = '#7a8699'; ctx.font = '9px monospace';
  ctx.fillText('err', 2, padT + 7);
  ctx.fillText('score', W - 34, H - 4);
  if (!statScatter.length) return;
  var maxConf = 0, maxErr = 0;
  statScatter.forEach(function(p) {{ if (p.conf > maxConf) maxConf = p.conf; if (p.err > maxErr) maxErr = p.err; }});
  maxConf = maxConf || 1; maxErr = maxErr || 1;
  var pw = W - padL - padR, ph = H - padT - padB;
  statScatter.forEach(function(p) {{
    var x = padL + (p.conf / maxConf) * pw;
    var y = (H - padB) - (p.err / maxErr) * ph;
    ctx.fillStyle = p.fl ? '#ff5252' : '#00e676';
    ctx.beginPath(); ctx.arc(x, y, 2.5, 0, Math.PI * 2); ctx.fill();
  }});
}}

// Slippy-map tile bounds for the tile whose CENTER is (lat, lon) at zoom z.
// Candidate lat/lon are FAISS tile centers, so flooring to the tile index and
// returning that tile's corners gives the exact tile footprint to outline.
function tileBounds(lat, lon, z) {{
  var n = Math.pow(2, z);
  var xt = Math.floor((lon + 180) / 360 * n);
  var latRad = lat * Math.PI / 180;
  var yt = Math.floor((1 - Math.asinh(Math.tan(latRad)) / Math.PI) / 2 * n);
  function lonAt(x) {{ return x / n * 360 - 180; }}
  function latAt(y) {{ return Math.atan(Math.sinh(Math.PI * (1 - 2 * y / n))) * 180 / Math.PI; }}
  return {{ north: latAt(yt), south: latAt(yt + 1), west: lonAt(xt), east: lonAt(xt + 1) }};
}}

function haversineM(lat1, lon1, lat2, lon2) {{
  var R = 6371000, d = Math.PI / 180;
  var dLat = (lat2 - lat1) * d, dLon = (lon2 - lon1) * d;
  var a = Math.sin(dLat / 2) * Math.sin(dLat / 2) +
          Math.cos(lat1 * d) * Math.cos(lat2 * d) * Math.sin(dLon / 2) * Math.sin(dLon / 2);
  return 2 * R * Math.asin(Math.sqrt(a));
}}

// Index of the candidate the verifier actually SELECTED this frame = the tile its
// refined estimate sits in (closest candidate center to the estimate). After
// rerank this is often NOT FAISS rank-0. Returns -1 when held / no estimate.
function selectedCandidateIndex(ev) {{
  var est = ev.estimated_position;
  var cands = ev.candidates || [];
  if (!est || !cands.length) return -1;
  var best = -1, bestD = Infinity;
  cands.forEach(function(c, i) {{
    var dd = haversineM(est.lat, est.lon, c.lat, c.lon);
    if (dd < bestD) {{ bestD = dd; best = i; }}
  }});
  return best;
}}

function resetFaissPanel() {{
  var el = document.getElementById('faiss-results');
  if (el) el.innerHTML = '<div style="color:#7a8699;">no flight data</div>';
}}

// Live FAISS top-K table: distance/score per candidate + which tile is actually
// closest to truth (the geographic winner), so you can SEE whether retrieval is
// correct and whether the verifier had to rerank.
function renderFaissPanel(ev) {{
  var el = document.getElementById('faiss-results');
  if (!el) return;
  var cands = ev.candidates || [];
  if (!cands.length) {{ el.innerHTML = '<div style="color:#7a8699;">no candidates</div>'; return; }}
  var truth = ev.true_position;
  var selIdx = selectedCandidateIndex(ev);
  var minErr = Infinity, minIdx = -1;
  var errs = cands.map(function(c, i) {{
    if (!truth) return null;
    var e = haversineM(truth.lat, truth.lon, c.lat, c.lon);
    if (e < minErr) {{ minErr = e; minIdx = i; }}
    return e;
  }});
  var html = '<div style="color:#7a8699;margin-bottom:4px;">top-' + cands.length +
    ' @ z' + (ev.zoom == null ? '?' : ev.zoom) + '  (green = selected winner, ✓ = closest to truth)</div>';
  html += '<table><thead><tr><th>rank</th><th>tile</th><th>dist</th><th>score</th><th>err m</th></tr></thead><tbody>';
  cands.forEach(function(c, i) {{
    var rowStyle = (i === selIdx) ? ' style="color:#00e676;font-weight:600;"' : '';
    html += '<tr' + rowStyle + '>' +
      '<td>' + c.rank + ((i === minIdx) ? ' ✓' : '') + '</td>' +
      '<td>' + (c.tile_id == null ? '-' : c.tile_id) + '</td>' +
      '<td>' + (c.distance == null ? '-' : Number(c.distance).toFixed(4)) + '</td>' +
      '<td>' + (c.score == null ? '-' : Number(c.score).toFixed(3)) + '</td>' +
      '<td>' + (errs[i] == null ? '-' : errs[i].toFixed(0)) + '</td>' +
      '</tr>';
  }});
  html += '</tbody></table>';
  if (truth && minIdx >= 0) {{
    var ok = (minIdx === 0);
    html += '<div style="margin-top:4px;color:' + (ok ? '#8bc34a' : '#ff7043') + ';">' +
      (ok
        ? 'top-1 IS the closest tile ✓'
        : 'closest tile is rank ' + cands[minIdx].rank + ' — top-1 is ' +
          (errs[0] == null ? '?' : errs[0].toFixed(0)) + ' m from truth') +
      '</div>';
  }}
  el.innerHTML = html;
}}

function drawFlightEvent(ev) {{
  document.getElementById('flight-frame').textContent =
    (ev.frame_index + 1) + ' / ' + ev.total_frames + ' @ ' + ev.t_sec.toFixed(1) + 's';
  document.getElementById('flight-error').textContent = formatMeters(ev.error_m);

  // Live per-frame fields straight off the runtime event.
  var reason = ev.schedule_reason || (ev.low_rate_ran === false ? 'coast' : 'every-frame');
  document.getElementById('flight-schedule').textContent =
    reason + (ev.low_rate_ran === false ? ' (coast)' : '');
  document.getElementById('flight-uncert').textContent = formatMeters(ev.uncertainty_m);

  var dbg = ev.matcher_debug || {{}};
  var nm = (dbg.n_matches == null) ? '-' : dbg.n_matches;
  var ni = (dbg.n_inliers == null) ? '-' : dbg.n_inliers;
  document.getElementById('flight-match-inl').textContent = nm + ' / ' + ni;
  document.getElementById('flight-qkp').textContent = (dbg.n_kp_query == null) ? '-' : dbg.n_kp_query;

  var cands = ev.candidates || [];
  var top1 = cands.length
    ? (cands[0].score == null ? (cands[0].distance == null ? '-' : 'd=' + Number(cands[0].distance).toFixed(3))
       : Number(cands[0].score).toFixed(3))
    : '-';
  document.getElementById('flight-cand').textContent = cands.length + ' / ' + top1;

  if (ev.frame_index > flightLastPlotFrame) {{
    flightLastPlotFrame = ev.frame_index;
    if (ev.error_m !== null && ev.error_m !== undefined) {{
      flightErrorSeries.push({{f: ev.frame_index, e: ev.error_m}});
      document.getElementById('eg-cur').textContent = formatMeters(ev.error_m);
      drawErrorGraph();
    }}
  }}

  if (ev.footprint && ev.footprint.length) {{
    var footprint = ev.footprint.map(function(p) {{ return [p.lat, p.lon]; }});
    if (footprintLayer) map.removeLayer(footprintLayer);
    footprintLayer = L.polygon(footprint, {{
      color: '#00e5ff', weight: 2, fillColor: '#00e5ff', fillOpacity: 0.12
    }}).addTo(map).bindTooltip('camera footprint');
  }}

  var debug = ev.matcher_debug || {{}};
  var bounds = debug.mosaic_crop_bounds;
  if (bounds && bounds.polygon && bounds.polygon.length) {{
    var comparePoly = bounds.polygon.map(function(p) {{ return [p.lat, p.lon]; }});
    if (compareAreaLayer) map.removeLayer(compareAreaLayer);
    compareAreaLayer = L.polygon(comparePoly, {{
      color: '#ffd54f', weight: 2, fillColor: '#ffd54f', fillOpacity: 0.14
    }}).addTo(map).bindTooltip('search/compare area ' + cropSizeText(debug));
    if (footprintLayer) footprintLayer.bringToFront();
  }}

  if (ev.true_position) {{
    var trueLatLng = [ev.true_position.lat, ev.true_position.lon];
    if (!trueMarker) {{
      trueMarker = L.marker(trueLatLng, {{ icon: markerIcon('#00e676') }}).addTo(map).bindTooltip('truth');
    }} else {{
      trueMarker.setLatLng(trueLatLng);
    }}
  }}

  if (ev.estimated_position) {{
    var estLatLng = [ev.estimated_position.lat, ev.estimated_position.lon];
    // Style the estimate marker by its SOURCE so the operator sees at a glance
    // who produced it: HIGH (high_rate coast) = red circle; LOW (low_rate
    // fix) = green square. Recreate each frame so the shape can switch.
    var estSrc = estimateSource(ev);
    var estCol = EST_SOURCE_COLORS[estSrc];
    if (estimatedMarker) map.removeLayer(estimatedMarker);
    if (estSrc === 'high') {{
      estimatedMarker = L.circleMarker(estLatLng, {{
        radius: 7, color: '#111', weight: 2, fillColor: estCol, fillOpacity: 0.95
      }}).addTo(map).bindTooltip('HIGH (high_rate coast)');
    }} else {{
      estimatedMarker = L.marker(estLatLng, {{ icon: squareIcon(estCol) }})
        .addTo(map).bindTooltip('LOW (low_rate fix)');
    }}
    if (ev.true_position) {{
      if (errorLine) map.removeLayer(errorLine);
      errorLine = L.polyline(
        [[ev.true_position.lat, ev.true_position.lon], estLatLng],
        {{ color: estCol, weight: 2, dashArray: '5,5' }}
      ).addTo(map);
    }}
  }}

  if (ev.estimated_footprint && ev.estimated_footprint.length) {{
    // The estimated footprint is the final/output footprint: ALWAYS pink,
    // regardless of which module (high_rate/low_rate) produced the frame.
    var efCol = '#ff4da6';
    var estimatedFootprint = ev.estimated_footprint.map(function(p) {{ return [p.lat, p.lon]; }});
    if (estimatedFootprintLayer) map.removeLayer(estimatedFootprintLayer);
    estimatedFootprintLayer = L.polygon(estimatedFootprint, {{
      color: efCol, weight: 2, fillColor: efCol, fillOpacity: 0.12
    }}).addTo(map).bindTooltip('matched camera footprint');
  }}

  candidateLayer.clearLayers();
  var candZoom = ev.zoom;
  var selIdx = selectedCandidateIndex(ev);        // verifier's winning tile (not raw FAISS top-1)
  (ev.candidates || []).slice(0, 5).forEach(function(c, i) {{
    var isBest = (i === selIdx);                  // GREEN = selected winner the estimate sits in
    var col = isBest ? '#00e676' : '#c9a227';     // winner GREEN, other candidates dim gold
    var tip = (isBest ? 'SELECTED · ' : '') + 'rank ' + c.rank +
      ' | score ' + (c.score === null || c.score === undefined ? '-' : c.score.toFixed(3)) +
      (c.distance === null || c.distance === undefined ? '' : ' | dist ' + c.distance.toFixed(3)) +
      (c.tile_id === null || c.tile_id === undefined ? '' : ' | tile ' + c.tile_id);
    if (candZoom !== null && candZoom !== undefined) {{
      var b = tileBounds(c.lat, c.lon, candZoom);
      L.rectangle([[b.south, b.west], [b.north, b.east]], {{
        color: col, weight: isBest ? 2 : 1, fillColor: col, fillOpacity: isBest ? 0.20 : 0.07
      }}).addTo(candidateLayer).bindTooltip(tip);
    }}
    L.circleMarker([c.lat, c.lon], {{
      radius: 3, color: col, fillColor: col, fillOpacity: 0.9, weight: 1
    }}).addTo(candidateLayer).bindTooltip(tip);
  }});

  if (ev.camera_frame_b64) {{
    var format = (ev.camera_frame_format || 'JPEG').toLowerCase();
    var img = document.getElementById('camera-frame');
    img.src = 'data:image/' + format + ';base64,' + ev.camera_frame_b64;
    document.getElementById('camera-wrap').style.display = 'block';
    document.getElementById('camera-empty').style.display = 'none';
  }}
  renderFaissPanel(ev);
  accumulateFlightStats(ev);
  updateLightGlueViz(ev);
}}

function updateLightGlueViz(ev) {{
  var enabled = document.getElementById('flight-lightglue-viz').checked;
  var debug = ev.matcher_debug;
  if (!enabled) {{
    document.getElementById('lightglue-status').textContent = 'off';
    clearLightGlueCanvas();
    hideMatchPair();
    renderVerifyTable(null);
    return;
  }}

  if (!debug) {{
    document.getElementById('lightglue-status').textContent = ev.matcher === 'lightglue' ? 'no data' : 'matcher is ' + ev.matcher;
    clearLightGlueCanvas();
    hideMatchPair();
    renderVerifyTable(null);
    return;
  }}

  document.getElementById('lightglue-status').textContent = 'on';
  document.getElementById('lightglue-matches').textContent = debug.n_matches ?? '-';
  document.getElementById('lightglue-inliers').textContent = debug.n_inliers ?? '-';
  document.getElementById('lightglue-query-kp').textContent = debug.n_kp_query ?? '-';
  document.getElementById('lightglue-mosaic-kp').textContent = debug.n_kp_mosaic ?? '-';
  document.getElementById('lightglue-score').textContent =
    debug.score === null || debug.score === undefined ? '-' : debug.score.toFixed(3);
  clearLightGlueCanvas();
  showBackendMatchViz(debug);
  renderVerifyTable(debug);
}}

// Comparative accept/reject table: every candidate the verifier checked this
// frame, with inliers/score and why it passed or failed. Shows the geometric
// decision that picked the winning tile and dropped the false locks.
function renderVerifyTable(debug) {{
  var el = document.getElementById('lightglue-verify');
  if (!el) return;
  var v = debug && debug.verify;
  var checks = v && v.checks;
  if (!checks || !checks.length) {{ el.innerHTML = ''; return; }}
  var html = '<div style="color:#7a8699;margin-top:6px;">verify: ' +
    (v.accepted || 0) + '/' + (v.checked || checks.length) + ' accepted</div>';
  html += '<table><thead><tr><th>rank</th><th>tile</th><th>inl</th><th>score</th><th>status</th></tr></thead><tbody>';
  checks.forEach(function(c) {{
    var ok = c.accepted;
    var col = ok ? '#00e676' : '#ff7043';
    var reason = (c.reason === 'weak_geometry') ? 'weak' : (c.reason === 'no_match' ? 'no match' : c.reason);
    html += '<tr style="color:' + col + ';">' +
      '<td>' + c.rank + '</td>' +
      '<td>' + (c.source_id == null ? '-' : c.source_id) + '</td>' +
      '<td>' + c.n_inliers + '</td>' +
      '<td>' + Number(c.score).toFixed(3) + '</td>' +
      '<td>' + (ok ? '✓ accept' : '✗ ' + reason) + '</td>' +
      '</tr>';
  }});
  html += '</tbody></table>';
  el.innerHTML = html;
}}

function clearLightGlueCanvas() {{
  var canvas = document.getElementById('lightglue-canvas');
  var ctx = canvas.getContext('2d');
  ctx.clearRect(0, 0, canvas.width, canvas.height);
}}

function drawLightGlueKeypoints(points) {{
  var canvas = document.getElementById('lightglue-canvas');
  var ctx = canvas.getContext('2d');
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.strokeStyle = '#8bc34a';
  ctx.fillStyle = 'rgba(139, 195, 74, 0.85)';
  points.forEach(function(p) {{
    ctx.beginPath();
    ctx.arc(p.x, p.y, 3, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
  }});
}}

function hideMatchPair() {{
  var wrap = document.getElementById('match-wrap');
  if (wrap) wrap.style.display = 'none';
}}

function showBackendMatchViz(debug) {{
  var wrap = document.getElementById('match-wrap');
  var img = document.getElementById('match-viz');
  if (!wrap) return;
  if (!debug || !debug.match_viz_b64) {{
    wrap.style.display = 'none';
    return;
  }}
  img.src = 'data:image/' + (debug.match_viz_format || 'jpeg') + ';base64,' + debug.match_viz_b64;
  wrap.style.display = 'block';
}}

document.getElementById('flight-lightglue-viz').addEventListener('change', function() {{
  if (!this.checked) clearLightGlueCanvas();
  pollFlight();
}});

function markerIcon(color) {{
  return L.divIcon({{
    className: '',
    html: '<div style="width:14px;height:14px;border-radius:50%;background:' + color +
      ';border:2px solid #111;box-shadow:0 0 0 2px rgba(255,255,255,0.75);"></div>',
    iconSize: [18, 18],
    iconAnchor: [9, 9]
  }});
}}

// Square (low-rate) estimate marker — visually distinct from the round
// high-rate coast marker.
function squareIcon(color) {{
  return L.divIcon({{
    className: '',
    html: '<div style="width:13px;height:13px;background:' + color +
      ';border:2px solid #111;box-shadow:0 0 0 2px rgba(255,255,255,0.75);"></div>',
    iconSize: [18, 18],
    iconAnchor: [9, 9]
  }});
}}

// Who produced this estimate? 'high' = high_rate coast prediction (no real
// relocalization this frame); 'low' = low_rate absolute fix (matcher ran).
var EST_SOURCE_COLORS = {{ high: '#f44336', low: '#00c853' }};
function estimateSource(ev) {{
  if (ev.status === 'coast_predicted' || ev.low_rate_ran === false ||
      ev.schedule_reason === 'coast') {{
    return 'high';
  }}
  return 'low';
}}

function formatMeters(value) {{
  if (value === null || value === undefined || !isFinite(value)) return '-';
  if (value >= 1000) return (value / 1000).toFixed(2) + ' km';
  return value.toFixed(1) + ' m';
}}

function resetErrorGraph() {{
  flightErrorSeries = [];
  flightLastPlotFrame = -1;
  var cur = document.getElementById('eg-cur');
  var mx = document.getElementById('eg-max');
  var mn = document.getElementById('eg-mean');
  if (cur) cur.textContent = '-';
  if (mx) mx.textContent = '-';
  if (mn) mn.textContent = '-';
  drawErrorGraph();
}}

function drawErrorGraph() {{
  var c = document.getElementById('error-graph-canvas');
  if (!c) return;
  var ctx = c.getContext('2d');
  var W = c.width, H = c.height;
  var padL = 30, padB = 16, padT = 6, padR = 6;
  ctx.clearRect(0, 0, W, H);
  ctx.fillStyle = '#10141c';
  ctx.fillRect(0, 0, W, H);
  ctx.strokeStyle = '#33405a';
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(padL, padT);
  ctx.lineTo(padL, H - padB);
  ctx.lineTo(W - padR, H - padB);
  ctx.stroke();
  ctx.fillStyle = '#7a8aa5';
  ctx.font = '9px sans-serif';
  ctx.fillText('err(m)', 2, 11);

  var n = flightErrorSeries.length;
  if (n === 0) {{
    ctx.fillStyle = '#7a8aa5';
    ctx.font = '11px sans-serif';
    ctx.fillText('no data', padL + 10, H / 2);
    return;
  }}

  var maxE = 0;
  for (var i = 0; i < n; i++) {{
    if (flightErrorSeries[i].e > maxE) maxE = flightErrorSeries[i].e;
  }}
  if (maxE <= 0) maxE = 1;
  var plotH = (H - padB - padT);
  var plotW = (W - padR - padL);
  var yScale = plotH / maxE;
  var xScale = plotW / Math.max(1, n - 1);

  // Max error reference line (red, dashed).
  var ymax = (H - padB) - maxE * yScale;
  ctx.strokeStyle = '#ff5252';
  ctx.setLineDash([4, 3]);
  ctx.beginPath();
  ctx.moveTo(padL, ymax);
  ctx.lineTo(W - padR, ymax);
  ctx.stroke();
  ctx.setLineDash([]);
  ctx.fillStyle = '#ff8a8a';
  ctx.font = '10px sans-serif';
  ctx.fillText(maxE.toFixed(0) + 'm', padL + 3, ymax < 12 ? 12 : ymax - 3);

  // Error series (cyan).
  ctx.strokeStyle = '#00e5ff';
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  for (var j = 0; j < n; j++) {{
    var x = padL + j * xScale;
    var y = (H - padB) - flightErrorSeries[j].e * yScale;
    if (j === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  }}
  ctx.stroke();
}}

function cropSizeText(debug) {{
  if (!debug || !debug.mosaic_crop_size || debug.mosaic_crop_size.length < 2) return '-';
  return Math.round(debug.mosaic_crop_size[0]) + ' x ' + Math.round(debug.mosaic_crop_size[1]) + ' px';
}}

// Tile coverage data — used here only to frame the map on the downloaded AOI.
// The coverage footprints + region buttons + download/removal controls live on
// the Dataset page (/dataset).
var regions = {json.dumps(regions)};
if (regions.length > 0) {{
  var allBounds = [];
  regions.forEach(function(r) {{
    allBounds.push([r.lat_min, r.lon_min]);
    allBounds.push([r.lat_max, r.lon_max]);
  }});
  map.fitBounds(allBounds, {{padding: [50, 50]}});
}}

var PANEL_POS_KEY = 'atlasPanelPos:';
var panelTopZ = 1000;

function applyPanelPos(panel, left, top) {{
  panel.style.left = left + 'px';
  panel.style.top = top + 'px';
  panel.style.right = 'auto';
  panel.style.bottom = 'auto';
  panel.style.transform = 'none';
}}

function loadPanelPos(id) {{
  try {{
    var raw = localStorage.getItem(PANEL_POS_KEY + id);
    return raw ? JSON.parse(raw) : null;
  }} catch (e) {{ return null; }}
}}

function savePanelPos(id, left, top) {{
  try {{
    localStorage.setItem(PANEL_POS_KEY + id, JSON.stringify({{left: left, top: top}}));
  }} catch (e) {{}}
}}

function clearPanelPos(panel) {{
  try {{ localStorage.removeItem(PANEL_POS_KEY + panel.id); }} catch (e) {{}}
  panel.style.left = '';
  panel.style.top = '';
  panel.style.right = '';
  panel.style.bottom = '';
  panel.style.transform = '';
}}

// Keep at least a sliver of the panel (and its draggable title) on screen.
function clampPanel(panel, left, top) {{
  var margin = 40;
  var maxLeft = window.innerWidth - margin;
  var maxTop = window.innerHeight - margin;
  var minLeft = margin - panel.offsetWidth;
  return {{
    left: Math.max(minLeft, Math.min(left, maxLeft)),
    top: Math.max(0, Math.min(top, maxTop))
  }};
}}

function makePanelDraggable(panel, handle) {{
  var saved = loadPanelPos(panel.id);
  if (saved) {{
    var c = clampPanel(panel, saved.left, saved.top);
    applyPanelPos(panel, c.left, c.top);
  }}

  handle.addEventListener('pointerdown', function(e) {{
    if (e.target.closest('.panel-collapse')) return;  // let the collapse button work
    if (e.button) return;  // primary button only
    var rect = panel.getBoundingClientRect();
    applyPanelPos(panel, rect.left, rect.top);  // normalize right/bottom/transform to left/top
    panel.style.zIndex = ++panelTopZ;  // bring to front
    panel.classList.add('dragging');
    var startX = e.clientX, startY = e.clientY;
    var origLeft = rect.left, origTop = rect.top;
    handle.setPointerCapture(e.pointerId);
    e.preventDefault();

    function onMove(ev) {{
      var c = clampPanel(panel, origLeft + (ev.clientX - startX), origTop + (ev.clientY - startY));
      applyPanelPos(panel, c.left, c.top);
    }}
    function onUp() {{
      handle.removeEventListener('pointermove', onMove);
      handle.removeEventListener('pointerup', onUp);
      panel.classList.remove('dragging');
      savePanelPos(panel.id, parseFloat(panel.style.left) || 0, parseFloat(panel.style.top) || 0);
    }}
    handle.addEventListener('pointermove', onMove);
    handle.addEventListener('pointerup', onUp);
  }});

  // Double-click the title bar to snap a panel back to its default spot.
  handle.addEventListener('dblclick', function(e) {{
    if (e.target.closest('.panel-collapse')) return;
    clearPanelPos(panel);
  }});
}}

function setupCollapsiblePanels() {{
  document.querySelectorAll('.panel').forEach(function(panel) {{
    if (panel.dataset.collapsibleReady === '1') return;
    panel.dataset.collapsibleReady = '1';

    var titleNode = null;
    Array.from(panel.children).some(function(child) {{
      if (child.tagName === 'H3' || child.tagName === 'B') {{
        titleNode = child;
        return true;
      }}
      return false;
    }});

    var title = document.createElement('div');
    title.className = 'panel-title';
    if (titleNode) {{
      panel.removeChild(titleNode);
      title.appendChild(titleNode);
    }} else {{
      var fallback = document.createElement('b');
      fallback.textContent = panel.id || 'Panel';
      title.appendChild(fallback);
    }}

    var button = document.createElement('button');
    button.className = 'panel-collapse';
    button.type = 'button';
    button.textContent = panel.classList.contains('collapsed') ? '+' : '-';
    button.onclick = function() {{
      panel.classList.toggle('collapsed');
      button.textContent = panel.classList.contains('collapsed') ? '+' : '-';
      setTimeout(function() {{ map.invalidateSize(); }}, 50);
    }};
    title.appendChild(button);

    var body = document.createElement('div');
    body.className = 'panel-body';
    while (panel.firstChild) {{
      body.appendChild(panel.firstChild);
    }}
    panel.appendChild(title);
    panel.appendChild(body);

    makePanelDraggable(panel, title);
  }});
}}

// Show fusion-only controls (gate k) only when fusion is enabled.
function syncFusionControls() {{
  var on = document.getElementById('flight-use-fusion').checked;
  document.getElementById('flight-panel').classList.toggle('fusion-on', on);
}}
document.getElementById('flight-use-fusion').addEventListener('change', syncFusionControls);

setupCollapsiblePanels();
refreshRouteSelect();
refreshTileZoomOptions(true);
restoreOrDefaultRoute();  // restore persisted route, else draw default sweep-1
syncFusionControls();

// Keep Atlas synchronized even when a test flight is started externally.
pollFlight();
setInterval(pollFlight, 1000);
</script>
</body>
</html>"""


class TileHandler(http.server.SimpleHTTPRequestHandler):
    db_path = "data/tile_db.sqlite"

    def do_GET(self):
        parsed = urlparse(self.path)

        if parsed.path == "/" or parsed.path == "/index.html":
            html = make_html(self.db_path)
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(html.encode())
            return

        if parsed.path == "/backend":
            html = make_backend_html()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(html.encode())
            return

        if parsed.path == "/dataset":
            html = make_dataset_html(self.db_path)
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(html.encode())
            return

        if parsed.path == "/match-detail":
            html = make_match_detail_html(self.db_path)
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(html.encode())
            return

        if parsed.path == "/replay":
            html = make_replay_html(self.db_path)
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(html.encode())
            return

        if parsed.path == "/datatest":
            html = make_datatest_html()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(html.encode())
            return

        if parsed.path == "/architecture":
            html = make_architecture_html()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(html.encode())
            return

        # DataTest reference tiles: /datatest/tiles/{run}/{z}/{x}/{y}.png
        if parsed.path.startswith("/datatest/tiles/"):
            parts = parsed.path.split("?")[0].strip("/").split("/")
            tile_path = None
            if len(parts) == 6:  # datatest, tiles, run, z, x, y.png
                try:
                    z = int(parts[3]); x = int(parts[4]); y = int(parts[5].replace(".png", ""))
                    tile_path = datatest_tile_path(parts[2], z, x, y)
                except ValueError:
                    tile_path = None
            if tile_path is not None and tile_path.exists():
                self.send_response(200)
                self.send_header("Content-Type", _tile_content_type(tile_path))
                self.send_header("Cache-Control", "max-age=3600")
                self.end_headers()
                self.wfile.write(tile_path.read_bytes())
                return
            self.send_response(204)
            self.end_headers()
            return

        # DataTest drone photo (the "camera" feed): /datatest/frame?run=&i=
        if parsed.path == "/datatest/frame":
            params = parse_qs(parsed.query)
            run = params.get("run", [""])[0]
            try:
                i = int(params.get("i", ["-1"])[0])
            except ValueError:
                i = -1
            fp = datatest_frame_path(run, i)
            if fp is None:
                self.send_response(404)
                self.end_headers()
                return
            try:
                from io import BytesIO
                from PIL import Image
                im = Image.open(fp).convert("RGB")
                im.thumbnail((720, 720))
                buf = BytesIO()
                im.save(buf, "JPEG", quality=80)
                data = buf.getvalue()
            except Exception:
                data = fp.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Cache-Control", "max-age=3600")
            self.send_header("Content-Length", len(data))
            self.end_headers()
            self.wfile.write(data)
            return

        if parsed.path == "/api/datatest/runs":
            self._json_response(datatest_runs_response())
            return

        if parsed.path == "/api/datatest/replay":
            params = parse_qs(parsed.query)
            run = params.get("run", [""])[0]
            data, code = datatest_replay_response(run)
            self._json_response(data, code)
            return

        if parsed.path == "/api/datatest/replay_event":
            params = parse_qs(parsed.query)
            run = params.get("run", [""])[0]
            try:
                i = int(params.get("i", ["-1"])[0])
            except ValueError:
                i = -1
            data, code = datatest_replay_event_response(run, i)
            self._json_response(data, code)
            return

        # DataTest dataset/part selectors + raw inspect (no matching).
        if parsed.path == "/api/datatest/datasets":
            from vns.datatest.inspect import list_datasets
            self._json_response(list_datasets())
            return

        if parsed.path == "/api/datatest/parts":
            from vns.datatest.inspect import list_parts
            params = parse_qs(parsed.query)
            self._json_response(list_parts(params.get("dataset", [""])[0]))
            return

        if parsed.path == "/api/datatest/inspect":
            from vns.datatest.inspect import inspect_payload
            params = parse_qs(parsed.query)
            self._json_response(inspect_payload(
                params.get("dataset", [""])[0],
                params.get("seq", [None])[0],
            ))
            return

        if parsed.path == "/api/datatest/run/status":
            self._json_response(datatest_run_session.state())
            return

        if parsed.path == "/api/datatest/run/live":
            params = parse_qs(parsed.query)
            try:
                since = int(params.get("since", ["0"])[0])
            except ValueError:
                since = 0
            self._json_response(datatest_run_session.live(since))
            return

        # Raw drone photo of a part (inspect-replay camera): /datatest/rawframe?dataset=&seq=&i=
        if parsed.path == "/datatest/rawframe":
            from vns.datatest.inspect import inspect_frame_path
            params = parse_qs(parsed.query)
            try:
                i = int(params.get("i", ["-1"])[0])
            except ValueError:
                i = -1
            fp = inspect_frame_path(params.get("dataset", [""])[0], params.get("seq", [None])[0], i)
            if fp is None:
                self.send_response(404)
                self.end_headers()
                return
            try:
                from io import BytesIO
                from PIL import Image
                im = Image.open(fp).convert("RGB")
                im.thumbnail((720, 720))
                buf = BytesIO()
                im.save(buf, "JPEG", quality=80)
                data = buf.getvalue()
            except Exception:
                data = fp.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Cache-Control", "max-age=3600")
            self.send_header("Content-Length", len(data))
            self.end_headers()
            self.wfile.write(data)
            return

        # Tile image: /tiles/{z}/{x}/{y}.png
        if parsed.path.startswith("/tiles/"):
            parts = parsed.path.split("?")[0].strip("/").split("/")
            if len(parts) == 4:
                try:
                    z = int(parts[1])
                    x = int(parts[2])
                    y = int(parts[3].replace(".png", ""))
                except ValueError:
                    z = x = y = -1
                if z >= 0:
                    tile_path = resolve_tile_image_path(self.db_path, z, x, y)
                    if tile_path is not None and tile_path.exists():
                        self.send_response(200)
                        self.send_header("Content-Type", _tile_content_type(tile_path))
                        self.send_header("Cache-Control", "max-age=3600")
                        self.end_headers()
                        self.wfile.write(tile_path.read_bytes())
                        return
            self.send_response(204)
            self.end_headers()
            return

        # Download API: /api/download?lat_min=...&lat_max=...&lon_min=...&lon_max=...&zoom=...
        if parsed.path == "/api/download":
            self._handle_download(parsed)
            return

        if parsed.path == "/api/download/progress":
            with download_lock:
                state = dict(download_state)
            self._json_response(state)
            return

        if parsed.path == "/api/test-flight/state":
            self._json_response(test_flight_session.state())
            return

        if parsed.path == "/api/test-flight/events":
            params = parse_qs(parsed.query)
            try:
                since = int(params.get("since", ["0"])[0])
            except ValueError:
                since = 0
            self._json_response(test_flight_session.events_since(since))
            return

        if parsed.path == "/api/test-flight/results":
            state = test_flight_session.state()
            state["events"] = test_flight_session.events_since(0)["events"]
            self._json_response(state)
            return

        if parsed.path == "/api/backend/status":
            self._json_response(backend_status())
            return

        if parsed.path == "/api/routes":
            self._json_response(routes_response())
            return

        if parsed.path == "/api/tile-zooms":
            self._json_response(tile_zooms_response())
            return

        if parsed.path == "/api/replay/list":
            self._json_response(replay_list_response())
            return

        if parsed.path == "/api/replay/load":
            params = parse_qs(parsed.query)
            path = params.get("path", [""])[0]
            route = params.get("route", [None])[0]
            data, code = replay_load_response(path, route)
            self._json_response(data, code)
            return

        if parsed.path.startswith("/api/replay/event/"):
            params = parse_qs(parsed.query)
            path = params.get("path", [""])[0]
            route = params.get("route", [None])[0]
            try:
                index = int(parsed.path.rsplit("/", 1)[-1])
            except ValueError:
                self._json_response({"error": "Bad event index."}, 400)
                return
            data, code = replay_event_response(path, index, route)
            self._json_response(data, code)
            return

        if parsed.path == "/tests":
            html = make_tests_html()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(html.encode())
            return

        if parsed.path == "/api/tests/progress":
            self._json_response(test_runner_session.progress())
            return

        if parsed.path == "/api/tests/sitl-status":
            self._json_response(test_runner_session.sitl_status())
            return

        self.send_response(404)
        self.end_headers()

    def do_POST(self):
        parsed = urlparse(self.path)

        if parsed.path == "/api/datatest/run":
            payload = self._read_json_body()
            data, code = datatest_run_session.start(payload)
            self._json_response(data, code)
            return

        if parsed.path == "/api/datatest/run/pause":
            data, code = datatest_run_session.pause()
            self._json_response(data, code)
            return

        if parsed.path == "/api/datatest/run/resume":
            data, code = datatest_run_session.resume()
            self._json_response(data, code)
            return

        if parsed.path == "/api/datatest/run/stop":
            data, code = datatest_run_session.stop()
            self._json_response(data, code)
            return

        if parsed.path == "/api/test-flight/start":
            payload = self._read_json_body()
            route_name = str(payload.get("route_name", "")).strip()
            if route_name and not payload.get("route"):
                route = find_route_by_name(route_name)
                if route is None:
                    self._json_response({"error": f"Route not found: {route_name}"}, 404)
                    return
                payload["route"] = route["points"]
            data, code = test_flight_session.start(payload)
            self._json_response(data, code)
            return

        if parsed.path == "/api/test-flight/stop":
            data, code = test_flight_session.stop()
            self._json_response(data, code)
            return

        if parsed.path == "/api/test-flight/pause":
            data, code = test_flight_session.pause()
            self._json_response(data, code)
            return

        if parsed.path == "/api/test-flight/resume":
            data, code = test_flight_session.resume()
            self._json_response(data, code)
            return

        if parsed.path == "/api/low-rate/query":
            data, code = low_rate_query_response(self._read_json_body())
            self._json_response(data, code)
            return

        if parsed.path == "/api/tiles/remove":
            data, code = remove_tiles_response(self._read_json_body())
            self._json_response(data, code)
            return

        if parsed.path == "/api/routes/save":
            payload = self._read_json_body()
            try:
                route = save_named_route(
                    str(payload.get("name", "")),
                    _parse_route_payload(payload.get("route", payload.get("points"))),
                )
            except ValueError as exc:
                self._json_response({"error": str(exc)}, 400)
                return
            self._json_response({"ok": True, "route": route, "routes": routes_response()["routes"]})
            return

        if parsed.path == "/api/routes/delete":
            payload = self._read_json_body()
            name = str(payload.get("name", "")).strip()
            if name == "Default Line":
                self._json_response({"error": "Default route cannot be deleted."}, 400)
                return
            deleted = delete_named_route(name)
            self._json_response({"ok": True, "deleted": deleted, "routes": routes_response()["routes"]})
            return

        if parsed.path == "/api/tests/run":
            data, code = test_runner_session.start(self._read_json_body())
            self._json_response(data, code)
            return

        if parsed.path == "/api/tests/stop":
            data, code = test_runner_session.stop()
            self._json_response(data, code)
            return

        self.send_response(404)
        self.end_headers()

    def _handle_download(self, parsed):
        params = parse_qs(parsed.query)
        try:
            lat_min = float(params["lat_min"][0])
            lat_max = float(params["lat_max"][0])
            lon_min = float(params["lon_min"][0])
            lon_max = float(params["lon_max"][0])
            zoom = int(params["zoom"][0])
        except (KeyError, ValueError, IndexError) as e:
            self._json_response({"error": f"Bad params: {e}"}, 400)
            return

        n_tiles = tile_count_for_bbox(lat_min, lat_max, lon_min, lon_max, zoom)
        if n_tiles > 50000:
            self._json_response({"error": f"Too many tiles: {n_tiles} (max 50000)"}, 400)
            return

        with download_lock:
            already_running = download_state["active"]
            if not already_running:
                download_state.update({
                    "active": True,
                    "done": 0,
                    "total": n_tiles,
                    "downloaded": 0,
                    "total_in_db": 0,
                    "elapsed": 0.0,
                    "zoom": zoom,
                    "finished": False,
                    "error": None,
                })

        if already_running:
            self._json_response({"error": "A download is already running."}, 409)
            return

        logger.info("API download: z%d [%.3f,%.3f]x[%.3f,%.3f] = %d tiles",
                     zoom, lat_min, lat_max, lon_min, lon_max, n_tiles)

        worker = threading.Thread(
            target=_run_download,
            args=(lat_min, lat_max, lon_min, lon_max, zoom),
            daemon=True,
        )
        worker.start()

        self._json_response({"started": True, "total": n_tiles, "zoom": zoom}, 202)

    def _read_json_body(self):
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = 0
        if length <= 0:
            return {}
        try:
            return json.loads(self.rfile.read(length).decode("utf-8"))
        except json.JSONDecodeError:
            return {}

    def handle_one_request(self):
        # A client (browser) that navigates away / refreshes / scrubs fast aborts
        # in-flight requests, so a response write hits a closed socket. That is a
        # benign client disconnect, not a server fault -- swallow it instead of
        # letting ThreadingHTTPServer log a BrokenPipeError traceback per abort
        # (frequent now that the DataTest replay fires one image request per seek).
        try:
            super().handle_one_request()
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True

    def _json_response(self, data, code=200):
        body = json.dumps(data).encode()
        try:
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", len(body))
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True

    def log_message(self, format, *args):
        pass


def main():
    # Run from the repo root so relative paths ("configs", "data") resolve
    # regardless of where the server is launched — otherwise the dataset list
    # and config loading silently fall back / fail.
    os.chdir(REPO_ROOT)

    parser = argparse.ArgumentParser(description="View and download tiles on an interactive map")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--db", default=str(DB_PATH))
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    TileHandler.db_path = args.db

    server = http.server.ThreadingHTTPServer(("0.0.0.0", args.port), TileHandler)
    url = f"http://localhost:{args.port}"

    logger.info("Tile viewer running at %s", url)
    logger.info("  - Draw a rectangle to download new tiles")
    logger.info("  - Draw a polyline to run a VBN test flight")
    logger.info("  - Press Ctrl+C to stop")

    if not args.no_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        logger.info("Shutting down")
        server.shutdown()


if __name__ == "__main__":
    main()
