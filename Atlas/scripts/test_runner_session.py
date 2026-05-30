#!/usr/bin/env python3
"""Background test-suite runner for the Atlas "Test Dashboard".

Sibling of ``AtlasTestFlightSession`` (in ``tile_viewer.py``): a small thread-safe
session object that launches the pytest suite as a DETACHED subprocess, tails its
output into a ring buffer, parses the resulting JUnit XML, and groups the testcases
into per-module result cards (green / red / yellow) with extracted "accepted values".

It mirrors the AtlasTestFlightSession pattern exactly:
  * a ``threading.Lock`` guarding mutable state
  * a daemon worker thread
  * a polled ``progress()`` state dict consumed by the browser

Only this module + ``tile_viewer.py`` route wiring + additive prints in three test
files are touched by the Test Dashboard feature; no runtime/matcher/fusion code.
"""

from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import tempfile
import threading
import time
import xml.etree.ElementTree as ET
from collections import deque, OrderedDict
from pathlib import Path
from typing import Any

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #

REPO_ROOT = Path(__file__).resolve().parents[2]
VENV_PYTHON = REPO_ROOT / ".venv" / "bin" / "python"
TIMEOUT_S = 15 * 60  # 15 minutes hard cap on a run
LOG_RING_CAP = 600  # tailed stdout/stderr lines kept in memory

ARDUPLANE_BIN = "/home/gz/ardupilot/build/sitl/bin/arduplane"

# Fixed test-file -> module-card map. Keys are matched against the *basename*
# (and a couple of Atlas-relative paths) of each <testcase>'s file/classname.
# Anything unmapped falls into the "Other" card.
MODULE_MAP: "OrderedDict[str, str]" = OrderedDict(
    [
        # Core
        ("test_core.py", "Core"),
        ("Atlas/tests/test_tiles.py", "Core"),
        ("test_tiles.py", "Core"),
        # M1 Low-rate matching
        ("test_faiss_lightglue_verify.py", "M1 Low-rate matching"),
        ("test_frame_matcher.py", "M1 Low-rate matching"),
        ("test_matching.py", "M1 Low-rate matching"),
        ("test_match_results.py", "M1 Low-rate matching"),
        ("test_features.py", "M1 Low-rate matching"),
        ("test_feature_extraction.py", "M1 Low-rate matching"),
        ("test_vlad.py", "M1 Low-rate matching"),
        # Realism (route)
        ("test_realism_under_route.py", "Realism (route)"),
        # M2 High-rate
        ("test_high_rate_visual_tracker.py", "M2 High-rate"),
        ("test_high_rate_sensor_manager.py", "M2 High-rate"),
        ("test_high_rate_route_replay.py", "M2 High-rate"),
        # M3 Fusion
        ("test_localization_architecture.py", "M3 Fusion"),
        ("test_localization_loop.py", "M3 Fusion"),
        # M4 MAVLink (unit)
        ("test_mavlink_messages.py", "M4 MAVLink (unit)"),
        ("test_mavlink_adapter.py", "M4 MAVLink (unit)"),
        ("test_telemetry_receiver.py", "M4 MAVLink (unit)"),
        ("test_telemetry_router.py", "M4 MAVLink (unit)"),
        ("test_communication_messages.py", "M4 MAVLink (unit)"),
        # M4 MAVLink (SITL)
        ("test_sitl_integration.py", "M4 MAVLink (SITL)"),
        # M6 Camera
        ("test_camera_synthesis.py", "M6 Camera"),
        ("test_frame_source.py", "M6 Camera"),
        ("test_image_effects.py", "M6 Camera"),
        ("test_gsd_scale.py", "M6 Camera"),
        # Scheduler
        ("test_scheduler.py", "Scheduler"),
        # Benchmark
        ("test_controlled_benchmark.py", "Benchmark"),
        ("test_flight_compare_benchmark.py", "Benchmark"),
        ("test_benchmark_report.py", "Benchmark"),
    ]
)

# Stable display order for module cards (mapped buckets first, then catch-alls).
MODULE_ORDER = [
    "Core",
    "M1 Low-rate matching",
    "Realism (route)",
    "M2 High-rate",
    "M3 Fusion",
    "M4 MAVLink (unit)",
    "M4 MAVLink (SITL)",
    "M6 Camera",
    "Scheduler",
    "Benchmark",
    "CLI / runtime",
    "Other",
]


# --------------------------------------------------------------------------- #
# Module classification
# --------------------------------------------------------------------------- #


def module_for_file(file_attr: str, classname: str = "") -> str:
    """Map a JUnit testcase ``file`` (and fallback ``classname``) to a module card.

    JUnit emits ``file="tests/test_core.py"`` style paths (and ``classname`` like
    ``tests.test_core``). We normalise both, prefer an exact relative-path hit, then
    fall back to a basename hit, then to the catch-alls.
    """
    candidates: list[str] = []
    if file_attr:
        norm = file_attr.replace("\\", "/")
        candidates.append(norm)
        candidates.append(os.path.basename(norm))
    if classname:
        # "tests.test_core.TestX" -> "test_core.py"
        first = classname.split(".")
        for part in first:
            if part.startswith("test_"):
                candidates.append(part + ".py")
                break

    # Exact relative-path entries (e.g. "Atlas/tests/test_tiles.py") first.
    for cand in candidates:
        if cand in MODULE_MAP:
            return MODULE_MAP[cand]
    # Then basename entries.
    for cand in candidates:
        base = os.path.basename(cand)
        if base in MODULE_MAP:
            return MODULE_MAP[base]

    # Catch-alls: anything that looks like a project test file goes to CLI/runtime,
    # truly unrecognised testcases go to "Other".
    for cand in candidates:
        base = os.path.basename(cand)
        if base.startswith("test_") and base.endswith(".py"):
            return "CLI / runtime"
    return "Other"


# --------------------------------------------------------------------------- #
# Accepted-value extraction
# --------------------------------------------------------------------------- #

_FLOAT = r"[-+]?\d+(?:\.\d+)?"

# Light regexes against the known printed prefixes. Each maps a key into the
# per-testcase extracted-value dict. These are a FALLBACK; machine-readable
# ``VNS_RESULT {json}`` markers take precedence (merged last so they win).
_REGEX_EXTRACTORS = [
    ("cep50", re.compile(r"CEP50\s*=\s*(" + _FLOAT + r")")),
    ("cep90", re.compile(r"CEP90\s*=\s*(" + _FLOAT + r")")),
    ("success_fraction", re.compile(r"success_fraction\s*[:=]?\s*(" + _FLOAT + r")")),
    ("sent_count", re.compile(r"sent_count\s*=\s*(\d+)")),
    ("fix_type", re.compile(r"fix_type\s*=\s*(\d+)")),
]

# Presence-only prefixes worth surfacing as a tag on the card.
_PREFIX_TAGS = [
    ("sitl_receive", "[SITL RECEIVE]"),
    ("sitl_send", "[SITL SEND]"),
    ("high_rate_route_replay", "HIGH-RATE ROUTE REPLAY"),
    ("m6_route_realism", "M6 route-level realism"),
]


def extract_values(system_out: str) -> dict[str, Any]:
    """Extract accepted values from a testcase's captured stdout.

    1. Machine-readable markers ``VNS_RESULT {json}`` (one per line) are parsed and
       merged (later lines / JSON keys override earlier).
    2. Light regexes on the known printed prefixes provide a fallback for the
       common scalar metrics (CEP50/CEP90, success_fraction, sent_count, fix_type).
    3. Presence of known prefixes is surfaced as boolean tags.

    The regex fallbacks are applied FIRST, then VNS_RESULT JSON merged on top so the
    explicit machine-readable values always win.
    """
    if not system_out:
        return {}
    values: dict[str, Any] = {}

    # 2. regex fallbacks
    for key, rx in _REGEX_EXTRACTORS:
        m = rx.search(system_out)
        if m:
            raw = m.group(1)
            try:
                values[key] = int(raw) if re.fullmatch(r"\d+", raw) else float(raw)
            except ValueError:
                values[key] = raw

    # 3. presence tags
    for key, prefix in _PREFIX_TAGS:
        if prefix in system_out:
            values[key] = True

    # 1. machine-readable markers (highest priority -> merged last)
    for line in system_out.splitlines():
        line = line.strip()
        idx = line.find("VNS_RESULT")
        if idx == -1:
            continue
        payload = line[idx + len("VNS_RESULT") :].strip()
        if not payload:
            continue
        try:
            parsed = json.loads(payload)
        except (json.JSONDecodeError, ValueError):
            continue
        if isinstance(parsed, dict):
            values.update(parsed)

    return values


# --------------------------------------------------------------------------- #
# JUnit XML parsing -> module cards
# --------------------------------------------------------------------------- #


def _testcase_system_out(case: ET.Element) -> str:
    chunks = []
    for tag in ("system-out", "system-err"):
        el = case.find(tag)
        if el is not None and el.text:
            chunks.append(el.text)
    return "\n".join(chunks)


def parse_junit(xml_text: str) -> dict[str, Any]:
    """Parse a JUnit XML document into module cards + a summary.

    Returns ``{"summary": {passed, failed, skipped, total}, "modules": {name: card}}``
    where each card has::

        {
          "module": str,
          "color": "green" | "red" | "yellow" | "gray",
          "passed": int, "failed": int, "skipped": int,
          "values": {...merged accepted values...},
          "failures": [{"test", "message", "traceback"}],
          "skips": [{"test", "reason"}],
          "tests": [{"name", "outcome"}],
        }

    Card color rule (per spec): green iff >=1 pass and 0 fails; red if any fail;
    yellow if only skips (no pass, no fail); gray if a card somehow has nothing.
    """
    root = ET.fromstring(xml_text)
    # Accept either <testsuites><testsuite>..</> or a bare <testsuite>.
    suites = root.findall("testsuite") if root.tag == "testsuites" else [root]

    cards: "OrderedDict[str, dict]" = OrderedDict()

    def card_for(module: str) -> dict:
        if module not in cards:
            cards[module] = {
                "module": module,
                "color": "gray",
                "passed": 0,
                "failed": 0,
                "skipped": 0,
                "values": {},
                "failures": [],
                "skips": [],
                "tests": [],
            }
        return cards[module]

    total_pass = total_fail = total_skip = 0

    for suite in suites:
        for case in suite.findall("testcase"):
            file_attr = case.get("file", "")
            classname = case.get("classname", "")
            name = case.get("name", "")
            module = module_for_file(file_attr, classname)
            card = card_for(module)

            failure_els = case.findall("failure") + case.findall("error")
            skipped_els = case.findall("skipped")

            test_name = f"{file_attr or classname}::{name}".lstrip(":")

            if failure_els:
                el = failure_els[0]
                message = el.get("message", "") or ""
                traceback = el.text or ""
                card["failed"] += 1
                total_fail += 1
                card["failures"].append(
                    {
                        "test": test_name,
                        "message": message.strip(),
                        "traceback": traceback.strip(),
                    }
                )
                card["tests"].append({"name": name, "outcome": "failed"})
            elif skipped_els:
                el = skipped_els[0]
                reason = el.get("message", "") or (el.text or "")
                card["skipped"] += 1
                total_skip += 1
                card["skips"].append({"test": test_name, "reason": reason.strip()})
                card["tests"].append({"name": name, "outcome": "skipped"})
            else:
                card["passed"] += 1
                total_pass += 1
                card["tests"].append({"name": name, "outcome": "passed"})

            # Accepted-value extraction from this testcase's captured stdout.
            extracted = extract_values(_testcase_system_out(case))
            if extracted:
                card["values"].update(extracted)

    # Assign colors per the spec.
    for card in cards.values():
        if card["failed"] > 0:
            card["color"] = "red"
        elif card["passed"] > 0:
            card["color"] = "green"
        elif card["skipped"] > 0:
            card["color"] = "yellow"
        else:
            card["color"] = "gray"

    return {
        "summary": {
            "passed": total_pass,
            "failed": total_fail,
            "skipped": total_skip,
            "total": total_pass + total_fail + total_skip,
        },
        "modules": dict(cards),
    }


def _sorted_cards(modules: dict[str, dict]) -> list[dict]:
    """Return cards in the stable MODULE_ORDER, unknowns appended alphabetically."""
    ordered: list[dict] = []
    seen = set()
    for name in MODULE_ORDER:
        if name in modules:
            ordered.append(modules[name])
            seen.add(name)
    for name in sorted(modules):
        if name not in seen:
            ordered.append(modules[name])
    return ordered


# --------------------------------------------------------------------------- #
# Session
# --------------------------------------------------------------------------- #


class TestRunnerSession:
    """Runs the pytest suite in a detached subprocess; exposes live progress."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.status = "idle"  # idle | running | finished | failed | stopped | timeout
        self.phase = ""
        self.mode = ""
        self.error: str | None = None
        self.logs: deque[str] = deque(maxlen=LOG_RING_CAP)
        self.thread: threading.Thread | None = None
        self.proc: subprocess.Popen | None = None
        self.started_at: float | None = None
        self.finished_at: float | None = None
        self.return_code: int | None = None
        self.summary: dict[str, int] = {"passed": 0, "failed": 0, "skipped": 0}
        self.modules: dict[str, dict] = {}
        self.stop_requested = False
        self.junit_path: str | None = None

    # -- public API -------------------------------------------------------- #

    def start(self, payload: dict | None) -> tuple[dict, int]:
        payload = payload or {}
        mode = str(payload.get("mode", "all")).lower()
        if mode not in {"all", "fast", "sitl"}:
            mode = "all"

        with self.lock:
            if self.status == "running":
                return {"error": "A test run is already in progress."}, 409
            self.status = "running"
            self.phase = "launching pytest"
            self.mode = mode
            self.error = None
            self.logs = deque(maxlen=LOG_RING_CAP)
            self.started_at = time.time()
            self.finished_at = None
            self.return_code = None
            self.summary = {"passed": 0, "failed": 0, "skipped": 0}
            self.modules = {}
            self.stop_requested = False
            self.proc = None
            self.junit_path = None
            self.thread = threading.Thread(target=self._worker, args=(mode,), daemon=True)
            self.thread.start()

        return {"ok": True, "status": "running", "mode": mode}, 202

    def stop(self) -> tuple[dict, int]:
        with self.lock:
            self.stop_requested = True
            proc = self.proc
            running = self.status == "running"
        if proc is not None:
            self._kill_group(proc)
        return {"ok": True, "status": "stopping" if running else self.status}, 200

    def progress(self) -> dict:
        with self.lock:
            elapsed = 0.0
            if self.started_at is not None:
                end = self.finished_at if self.finished_at is not None else time.time()
                elapsed = max(0.0, end - self.started_at)
            return {
                "status": self.status,
                "phase": self.phase,
                "mode": self.mode,
                "error": self.error,
                "return_code": self.return_code,
                "summary": {
                    "passed": self.summary.get("passed", 0),
                    "failed": self.summary.get("failed", 0),
                    "skipped": self.summary.get("skipped", 0),
                    "elapsed": round(elapsed, 1),
                },
                "modules": _sorted_cards(self.modules),
                "logs": list(self.logs)[-LOG_RING_CAP:],
            }

    def sitl_status(self) -> dict:
        """Report whether the SITL prerequisites are present.

        Available iff the arduplane binary exists and is executable AND pymavlink
        imports. The reason string explains an unavailable result.
        """
        if not os.path.isfile(ARDUPLANE_BIN):
            return {"available": False, "reason": f"arduplane binary not found at {ARDUPLANE_BIN}"}
        if not os.access(ARDUPLANE_BIN, os.X_OK):
            return {"available": False, "reason": f"arduplane binary not executable at {ARDUPLANE_BIN}"}
        try:
            import pymavlink  # noqa: F401
        except Exception as exc:  # noqa: BLE001
            return {"available": False, "reason": f"pymavlink import failed: {exc}"}
        return {"available": True, "reason": "arduplane binary + pymavlink present"}

    # -- worker ------------------------------------------------------------ #

    def _filters_for_mode(self, mode: str) -> list[str]:
        if mode == "fast":
            return [
                "-m",
                "not slow and not gpu",
                "--deselect",
                "tests/test_sitl_integration.py",
            ]
        if mode == "sitl":
            # Only the SITL integration file (overrides the default test paths).
            return ["__SITL_ONLY__"]
        return []  # all -> no filter

    def _worker(self, mode: str) -> None:
        junit_fd, junit_path = tempfile.mkstemp(prefix="vns_junit_", suffix=".xml")
        os.close(junit_fd)
        with self.lock:
            self.junit_path = junit_path

        python = str(VENV_PYTHON) if VENV_PYTHON.exists() else "python3"
        filters = self._filters_for_mode(mode)

        if "__SITL_ONLY__" in filters:
            test_paths = ["tests/test_sitl_integration.py"]
            extra: list[str] = []
        else:
            test_paths = ["tests", "Atlas/tests"]
            extra = filters

        # NOTE: default capture stays ON (no -s / --capture=no) so printed
        # accepted-values land in the JUnit <system-out>.
        cmd = [
            python,
            "-m",
            "pytest",
            *test_paths,
            "--junit-xml",
            junit_path,
            "--tb=short",
            "-p",
            "no:cacheprovider",
            *extra,
        ]

        self._append_log(f"$ {' '.join(cmd)}")
        self._set_phase("launching pytest")

        try:
            proc = subprocess.Popen(
                cmd,
                cwd=str(REPO_ROOT),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                start_new_session=True,  # own process group for clean group-kill
            )
        except Exception as exc:  # noqa: BLE001
            with self.lock:
                self.status = "failed"
                self.error = f"failed to launch pytest: {exc}"
                self.phase = "launch failed"
                self.finished_at = time.time()
            self._append_log(f"[error] {exc}")
            self._cleanup_junit(junit_path)
            return

        with self.lock:
            self.proc = proc

        self._set_phase("running tests")

        deadline = time.time() + TIMEOUT_S
        timed_out = False

        # Tail stdout line by line; enforce the timeout via a watchdog thread.
        def _watchdog() -> None:
            nonlocal timed_out
            while proc.poll() is None:
                if time.time() > deadline:
                    timed_out = True
                    self._append_log("[timeout] 15-minute cap reached; terminating process group")
                    self._kill_group(proc)
                    return
                time.sleep(1.0)

        wd = threading.Thread(target=_watchdog, daemon=True)
        wd.start()

        try:
            assert proc.stdout is not None
            for raw in proc.stdout:
                line = raw.rstrip("\n")
                self._append_log(line)
                phase = self._phase_from_line(line)
                if phase:
                    self._set_phase(phase)
        except Exception as exc:  # noqa: BLE001
            self._append_log(f"[tail error] {exc}")

        return_code = proc.wait()
        wd.join(timeout=2.0)

        with self.lock:
            stop_requested = self.stop_requested

        self._set_phase("parsing results")

        parsed = {"summary": {"passed": 0, "failed": 0, "skipped": 0, "total": 0}, "modules": {}}
        parse_error: str | None = None
        try:
            xml_text = Path(junit_path).read_text(encoding="utf-8")
            if xml_text.strip():
                parsed = parse_junit(xml_text)
        except FileNotFoundError:
            parse_error = "JUnit XML not produced (pytest may have failed to start)"
        except ET.ParseError as exc:
            parse_error = f"JUnit XML parse error: {exc}"
        except Exception as exc:  # noqa: BLE001
            parse_error = f"results parse failed: {exc}"

        if timed_out:
            final_status = "timeout"
            final_phase = "timed out (15 min)"
        elif stop_requested:
            final_status = "stopped"
            final_phase = "stopped by user"
        elif parse_error is not None:
            final_status = "failed"
            final_phase = "parse error"
        else:
            # rc 0 = all pass, rc 1 = tests failed (still a completed run),
            # rc 5 = no tests collected. Anything else is an infra failure.
            if return_code in (0, 1, 5):
                final_status = "finished"
                final_phase = "complete"
            else:
                final_status = "failed"
                final_phase = f"pytest exited rc={return_code}"

        with self.lock:
            self.return_code = return_code
            self.summary = {
                "passed": parsed["summary"].get("passed", 0),
                "failed": parsed["summary"].get("failed", 0),
                "skipped": parsed["summary"].get("skipped", 0),
            }
            self.modules = parsed.get("modules", {})
            self.status = final_status
            self.phase = final_phase
            self.finished_at = time.time()
            if parse_error:
                self.error = parse_error
            self.proc = None

        self._append_log(
            f"[done] status={final_status} rc={return_code} "
            f"passed={self.summary['passed']} failed={self.summary['failed']} "
            f"skipped={self.summary['skipped']}"
        )
        self._cleanup_junit(junit_path)

    # -- helpers ----------------------------------------------------------- #

    @staticmethod
    def _phase_from_line(line: str) -> str | None:
        s = line.strip()
        if s.startswith("collecting") or s.startswith("collected"):
            return "collecting tests"
        if "PASSED" in s or "FAILED" in s or "SKIPPED" in s or "ERROR" in s:
            # Surface the most recent test node as the phase.
            node = s.split(" ")[0]
            if "::" in node:
                return f"running {node}"
        if s.startswith("==") and ("passed" in s or "failed" in s or "error" in s):
            return "summarizing"
        return None

    def _append_log(self, line: str) -> None:
        with self.lock:
            self.logs.append(line)

    def _set_phase(self, phase: str) -> None:
        with self.lock:
            if self.status == "running":
                self.phase = phase

    @staticmethod
    def _kill_group(proc: subprocess.Popen) -> None:
        """Terminate the whole process group (SIGTERM, wait, then SIGKILL)."""
        if proc.poll() is not None:
            return
        try:
            pgid = os.getpgid(proc.pid)
        except (ProcessLookupError, OSError):
            return
        try:
            os.killpg(pgid, signal.SIGTERM)
        except (ProcessLookupError, OSError):
            return
        try:
            proc.wait(timeout=10)
            return
        except subprocess.TimeoutExpired:
            pass
        try:
            os.killpg(pgid, signal.SIGKILL)
        except (ProcessLookupError, OSError):
            pass
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass

    @staticmethod
    def _cleanup_junit(path: str | None) -> None:
        if not path:
            return
        try:
            os.unlink(path)
        except OSError:
            pass
