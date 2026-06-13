"""Flight-level benchmark: raw FAISS retrieval vs FAISS + LightGlue verify.

For EACH route in the route set (``routes_dir/*.json``, or a single
``route_path``) this drives the real ``TestFlightRunner`` twice:

1. ``faiss``               -> coarse tile-center retrieval (no verifier)
2. ``faiss`` + verify      -> LightGlue geometric reject/refine of the top-K

producing one ``faiss_raw[route]`` + one ``faiss_verify[route]`` case per route.
The suite passes only if every route's verify case passes — the operational
question is "can we localize anywhere we flew", so coverage routes that sweep
the whole AOI make a green suite mean exactly that.

The point of the benchmark is NOT for raw FAISS to be good. Raw is an
*informational baseline*; only the verify case is graded. The verify case must
(a) be sane in-band (CEP90 floor), (b) not reject everything (held-rate cap),
and (c) reduce false locks relative to raw.

Important: raw commits on every frame while verify commits selectively (it drops
false locks to ``held_verifier``). So error stats live on different denominators
and are NOT directly comparable; ``mean_error_m`` is reported as an informational
delta only. The clean cross-config comparison is ``false_lock_rate``, which both
configs measure over the same ``evaluated_frames`` denominator.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from vns.benchmark.results import BenchmarkCaseResult, BenchmarkSuiteResult
from vns.evaluation.metrics import summarize_errors


@dataclass(frozen=True)
class FlightCompareOptions:
    """Locked scenario for the raw-vs-verify flight benchmark."""

    config: str = "eskisehir_z15_dinov3_vlad"
    # Multi-route: by default every *.json in routes_dir is flown (raw + verify).
    # Set route_path to a single file to run just that one (quick iteration).
    routes_dir: Path = Path("data/benchmarks/faiss_verify/routes")
    route_path: Path | None = None
    output_dir: Path = Path("data/benchmarks/faiss_verify")
    json_path: Path | None = None
    # Fixed flight scenario (GSD band for z15 ~ 2400 ft, before dynamic GSD).
    alt_ft: float = 2400.0
    fov_deg: float = 60.0
    top_k: int = 10
    record_hz: float = 0.008
    route_until_complete: bool = True
    use_gpu: bool = True
    # Verifier params.
    verify_search_radius_m: float = 500.0
    verify_min_inliers: int = 10
    verify_min_score: float = 0.02
    verify_max_candidates: int = 5
    # Resample the map crop to the camera GSD before LightGlue matching (opt-in).
    match_gsd: bool = False
    # An accepted estimate whose error exceeds this is counted as a false lock.
    false_lock_threshold_m: float = 200.0
    # Pass/fail gates for the (graded) verify case.
    max_cep90_m: float = 50.0
    max_held_rate: float = 0.5


def load_route(path: Path | str) -> list[tuple[float, float]]:
    """Load a frozen benchmark route file into a list of (lat, lon)."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, dict):
        raw = data.get("waypoints", data.get("route", data.get("points", [])))
    else:
        raw = data
    points: list[tuple[float, float]] = []
    for item in raw:
        if isinstance(item, dict):
            lat = item.get("lat")
            lon = item.get("lon", item.get("lng"))
        else:
            lat, lon = item[0], item[1]
        points.append((float(lat), float(lon)))
    if len(points) < 2:
        raise ValueError(f"route file {path} must contain at least two waypoints")
    return points


def _natural_key(path: Path) -> list[object]:
    """Sort key so sweep-2 precedes sweep-10 (numeric chunks compared as ints)."""
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", path.stem)]


def discover_routes(options: "FlightCompareOptions") -> list[tuple[str, list[tuple[float, float]]]]:
    """Resolve the route set: a single ``route_path`` if set, else every
    ``*.json`` in ``routes_dir`` (natural-sorted). Returns (name, waypoints)."""
    if options.route_path is not None:
        paths = [Path(options.route_path)]
    else:
        paths = sorted(Path(options.routes_dir).glob("*.json"), key=_natural_key)
    if not paths:
        raise ValueError(
            f"no benchmark routes found (route_path={options.route_path}, "
            f"routes_dir={options.routes_dir})"
        )
    # Fail-fast but name the offending file. We deliberately do NOT skip a bad
    # route: silently dropping one would report a green "works everywhere" suite
    # while covering fewer routes than intended.
    routes: list[tuple[str, list[tuple[float, float]]]] = []
    for path in paths:
        try:
            routes.append((path.stem, list(load_route(path))))
        except Exception as exc:  # noqa: BLE001 - re-raise with the filename for context
            raise ValueError(f"invalid benchmark route file {path}: {exc}") from exc
    return routes


def flight_metrics(
    events: Sequence[Any],
    *,
    elapsed_s: float | None,
    false_lock_threshold_m: float,
) -> dict[str, Any]:
    """Compute standard error metrics plus held/false-lock rates from events.

    Denominators are explicit and kept separate from ``summarize_errors``'
    internal counts:

        total_events     = len(events)
        skipped          = frames whose render was skipped
        evaluated_frames = total_events - skipped
        held_rate        = held        / evaluated_frames
        false_lock_rate  = false_locks / evaluated_frames

    where ``false_locks`` counts only *accepted* frames whose error exceeds the
    threshold (a held frame produced no fix, so it cannot be a false lock).
    """
    total_events = len(events)
    skipped = sum(1 for e in events if str(getattr(e, "status", "")).startswith("skipped"))
    evaluated_frames = total_events - skipped

    accepted = [e for e in events if getattr(e, "estimated_position", None) is not None]
    accepted_frames = len(accepted)
    held = evaluated_frames - accepted_frames

    errors = [float(e.error_m) for e in events if getattr(e, "error_m", None) is not None]
    false_locks = sum(
        1
        for e in accepted
        if getattr(e, "error_m", None) is not None and float(e.error_m) > false_lock_threshold_m
    )

    summary = summarize_errors(
        errors,
        total_frames=total_events,
        skipped_frames=skipped,
        held_frames=held,
        elapsed_s=elapsed_s,
    )
    metrics = _summary_dict(summary)

    def rate(count: int) -> float | None:
        if evaluated_frames <= 0:
            return None
        return count / evaluated_frames

    metrics.update(
        {
            "total_events": total_events,
            "evaluated_frames": evaluated_frames,
            "accepted_frames": accepted_frames,
            "held": held,
            "false_locks": false_locks,
            "false_lock_threshold_m": float(false_lock_threshold_m),
            "held_rate": rate(held),
            "false_lock_rate": rate(false_locks),
            # Secondary, accepted-denominator view: "when it commits, how often wrong".
            "false_commit_rate": (false_locks / accepted_frames) if accepted_frames > 0 else None,
        }
    )

    # Uncertainty calibration over accepted frames that carry a predicted sigma.
    from vns.evaluation.calibration import calibration_metrics

    pairs = [
        (float(e.uncertainty_m), float(e.error_m))
        for e in events
        if getattr(e, "uncertainty_m", None)
        and getattr(e, "error_m", None) is not None
        and getattr(e, "estimated_position", None) is not None
    ]
    metrics["calibration"] = calibration_metrics(pairs)
    return metrics


def build_raw_case(metrics: dict[str, Any], route_name: str | None = None) -> BenchmarkCaseResult:
    """Informational baseline. Always passes; raw being bad is the point."""
    suffix = f"[{route_name}]" if route_name else ""
    return BenchmarkCaseResult(
        name=f"faiss_raw{suffix}",
        tier="benchmark-flight",
        description="Raw FAISS retrieval (no verifier). Informational baseline, not graded.",
        passed=True,
        metrics=metrics,
        thresholds={},
        details={"role": "informational_baseline", "route": route_name},
        records=[],
    )


def build_verify_case(
    metrics: dict[str, Any],
    raw_metrics: dict[str, Any],
    options: FlightCompareOptions,
    route_name: str | None = None,
) -> BenchmarkCaseResult:
    """The graded case. Passes only when verify is sane AND beats raw on false locks."""
    cep90 = metrics.get("cep90_m")
    held_rate = metrics.get("held_rate")
    flr = metrics.get("false_lock_rate")
    raw_flr = raw_metrics.get("false_lock_rate")

    checks = {
        "has_evaluated_frames": int(metrics.get("evaluated_frames", 0)) > 0,
        # Absolute floor: in-band sanity (catches out-of-band / all-broken).
        "cep90_within_floor": cep90 is not None and cep90 <= options.max_cep90_m,
        # Availability guard: rejecting everything must not count as success.
        "held_rate_within_cap": held_rate is not None and held_rate <= options.max_held_rate,
        # Comparative goal: verify must not be worse than raw on false locks.
        "false_lock_not_worse_than_raw": (
            flr is not None and raw_flr is not None and flr <= raw_flr
        ),
    }
    passed = all(checks.values())
    suffix = f"[{route_name}]" if route_name else ""
    return BenchmarkCaseResult(
        name=f"faiss_verify{suffix}",
        tier="benchmark-flight",
        description="FAISS retrieval + LightGlue geometric verification/refinement. Graded case.",
        passed=passed,
        metrics=metrics,
        thresholds={
            "max_cep90_m": options.max_cep90_m,
            "max_held_rate": options.max_held_rate,
            "false_lock_rate_max": raw_flr,
        },
        details={"checks": checks, "raw_false_lock_rate": raw_flr, "route": route_name},
        records=[],
    )


def run_flight_compare_benchmark(
    options: FlightCompareOptions | None = None,
) -> BenchmarkSuiteResult:
    """Run raw + verify flights for every discovered route and grade each verify
    case. The suite passes only if EVERY route's verify case passes (raw cases are
    informational and always pass) — i.e. "localization works anywhere we flew"."""
    options = options or FlightCompareOptions()
    # Lazy import: avoids loading torch/models unless the benchmark actually runs.
    from vns.runtime.test_flight import TestFlightOptions, TestFlightRunner

    routes = discover_routes(options)

    def run(verify: bool, waypoints: Sequence[tuple[float, float]]) -> Any:
        flight_options = TestFlightOptions(
            config=options.config,
            matcher="faiss",
            route_waypoints=tuple(waypoints),
            route_until_complete=options.route_until_complete,
            alt_ft=options.alt_ft,
            fov_deg=options.fov_deg,
            top_k=options.top_k,
            record_hz=options.record_hz,
            no_gate=True,
            use_gpu=options.use_gpu,
            lightglue_verify=verify,
            verify_search_radius_m=options.verify_search_radius_m,
            verify_min_inliers=options.verify_min_inliers,
            verify_min_score=options.verify_min_score,
            verify_max_candidates=options.verify_max_candidates,
            match_gsd=options.match_gsd,
        )
        return TestFlightRunner(flight_options.to_run_config()).run()

    cases: list[BenchmarkCaseResult] = []
    per_route: dict[str, Any] = {}
    for name, waypoints in routes:
        raw_result = run(False, waypoints)
        verify_result = run(True, waypoints)
        raw_metrics = flight_metrics(
            raw_result.events,
            elapsed_s=raw_result.elapsed_s,
            false_lock_threshold_m=options.false_lock_threshold_m,
        )
        verify_metrics = flight_metrics(
            verify_result.events,
            elapsed_s=verify_result.elapsed_s,
            false_lock_threshold_m=options.false_lock_threshold_m,
        )
        verify_case = build_verify_case(verify_metrics, raw_metrics, options, route_name=name)
        cases.append(build_raw_case(raw_metrics, route_name=name))
        cases.append(verify_case)
        per_route[name] = {
            "verify_passed": verify_case.passed,
            "verify_cep90_m": verify_metrics.get("cep90_m"),
            "verify_max_error_m": verify_metrics.get("max_error_m"),
            "verify_false_lock_rate": verify_metrics.get("false_lock_rate"),
            "verify_held_rate": verify_metrics.get("held_rate"),
            "raw_false_lock_rate": raw_metrics.get("false_lock_rate"),
            "evaluated_frames": verify_metrics.get("evaluated_frames"),
            "calibration": verify_metrics.get("calibration"),
            "delta": _delta(verify_metrics, raw_metrics),
        }

    verify_cases = [c for c in cases if c.name.startswith("faiss_verify")]
    summary = {
        "n_routes": len(routes),
        "verify_passed": sum(1 for c in verify_cases if c.passed),
        "verify_total": len(verify_cases),
        "all_passed": all(c.passed for c in verify_cases),
        "failed_routes": [
            c.details.get("route") for c in verify_cases if not c.passed
        ],
    }
    suite = BenchmarkSuiteResult.create(
        name="faiss_verify_compare",
        cases=cases,
        metadata={
            "dataset": options.config,
            # Camera frames are cropped from the same mosaic the verifier matches
            # against, so these numbers are optimistic vs real imagery.
            "camera_realism": "synthetic_same_mosaic",
            "scenario": {
                "alt_ft": options.alt_ft,
                "fov_deg": options.fov_deg,
                "top_k": options.top_k,
                "record_hz": options.record_hz,
                "verify_search_radius_m": options.verify_search_radius_m,
                "verify_min_inliers": options.verify_min_inliers,
                "verify_min_score": options.verify_min_score,
                "verify_max_candidates": options.verify_max_candidates,
                "match_gsd": options.match_gsd,
                "false_lock_threshold_m": options.false_lock_threshold_m,
            },
            "routes": [name for name, _ in routes],
            "per_route": per_route,
            "summary": summary,
        },
    )

    json_path = options.json_path or (options.output_dir / "result.json")
    suite.save_json(json_path)
    return suite


def _delta(verify: dict[str, Any], raw: dict[str, Any]) -> dict[str, Any]:
    def diff(key: str) -> float | None:
        a, b = verify.get(key), raw.get(key)
        if a is None or b is None:
            return None
        return float(a) - float(b)

    return {
        "mean_error_m": diff("mean_error_m"),
        "cep90_m": diff("cep90_m"),
        "false_lock_rate": diff("false_lock_rate"),
        "held_rate": diff("held_rate"),
    }


def _summary_dict(summary: Any) -> dict[str, Any]:
    def finite(value: float | None) -> float | None:
        if value is None or not np.isfinite(value):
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
    }
