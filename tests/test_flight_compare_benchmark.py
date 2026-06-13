"""Unit tests for the faiss-vs-verify flight benchmark metric/grading logic.

The heavy real-data run is a separate, guarded test (needs the DINOv3/VLAD
index + GPU); these fast tests exercise the pure logic with fake events.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from vns.benchmark.flight_compare import (
    FlightCompareOptions,
    build_raw_case,
    build_verify_case,
    discover_routes,
    flight_metrics,
    load_route,
)

pytestmark = pytest.mark.unit


def _event(status: str, error_m: float | None) -> SimpleNamespace:
    estimated = object() if error_m is not None else None
    return SimpleNamespace(status=status, estimated_position=estimated, error_m=error_m)


def test_flight_metrics_denominators_and_rates() -> None:
    events = [
        _event("skipped_frame", None),     # skipped -> not evaluated
        _event("accepted", 5.0),
        _event("accepted", 4.0),
        _event("accepted", 6.0),
        _event("accepted", 500.0),         # accepted but > threshold -> false lock
        _event("held_verifier", None),     # evaluated but no fix -> held
    ]

    m = flight_metrics(events, elapsed_s=None, false_lock_threshold_m=200.0)

    assert m["total_events"] == 6
    assert m["evaluated_frames"] == 5          # 6 total - 1 skipped
    assert m["accepted_frames"] == 4
    assert m["held"] == 1
    assert m["false_locks"] == 1
    # Rates use the evaluated_frames denominator, not summarize_errors counts.
    assert m["held_rate"] == pytest.approx(1 / 5)
    assert m["false_lock_rate"] == pytest.approx(1 / 5)
    assert m["false_commit_rate"] == pytest.approx(1 / 4)
    # Standard summary still reflects all accepted frames.
    assert m["valid_frames"] == 4
    assert m["mean_error_m"] == pytest.approx((5 + 4 + 6 + 500) / 4)


def test_flight_metrics_all_skipped_yields_none_rates() -> None:
    events = [_event("skipped_frame", None), _event("skipped_no_crop", None)]
    m = flight_metrics(events, elapsed_s=None, false_lock_threshold_m=200.0)

    assert m["evaluated_frames"] == 0
    assert m["held_rate"] is None
    assert m["false_lock_rate"] is None
    assert m["false_commit_rate"] is None

    # A verify case with no evaluated frames must not pass.
    case = build_verify_case(m, {"false_lock_rate": 0.0}, FlightCompareOptions())
    assert case.passed is False
    assert case.details["checks"]["has_evaluated_frames"] is False


def test_raw_case_is_informational_and_always_passes() -> None:
    case = build_raw_case({"mean_error_m": 9999.0, "false_lock_rate": 0.9})
    assert case.passed is True
    assert case.details["role"] == "informational_baseline"
    assert case.thresholds == {}


def test_verify_case_passes_when_sane_and_beats_raw() -> None:
    options = FlightCompareOptions()  # max_cep90_m=50, max_held_rate=0.5
    raw = {"false_lock_rate": 0.40}
    verify = {"evaluated_frames": 20, "cep90_m": 10.0, "held_rate": 0.2, "false_lock_rate": 0.05}

    case = build_verify_case(verify, raw, options)
    assert case.passed is True
    assert all(case.details["checks"].values())


@pytest.mark.parametrize(
    "verify, reason",
    [
        ({"evaluated_frames": 20, "cep90_m": 80.0, "held_rate": 0.2, "false_lock_rate": 0.05}, "cep90_within_floor"),
        ({"evaluated_frames": 20, "cep90_m": 10.0, "held_rate": 0.7, "false_lock_rate": 0.05}, "held_rate_within_cap"),
        ({"evaluated_frames": 20, "cep90_m": 10.0, "held_rate": 0.2, "false_lock_rate": 0.50}, "false_lock_not_worse_than_raw"),
    ],
)
def test_verify_case_fails_each_gate(verify: dict, reason: str) -> None:
    case = build_verify_case(verify, {"false_lock_rate": 0.40}, FlightCompareOptions())
    assert case.passed is False
    assert case.details["checks"][reason] is False


def test_load_route_reads_frozen_route() -> None:
    points = load_route("data/benchmarks/faiss_verify/routes/sivri1.json")
    assert len(points) == 4
    assert 39.30 <= points[0][0] <= 39.65  # inside eskisehir AOI


def test_every_real_route_file_loads() -> None:
    # Smoke: a malformed/renamed route under routes/ must be caught by the fast
    # suite, not only by the GPU-gated benchmark.
    route_dir = Path("data/benchmarks/faiss_verify/routes")
    files = sorted(route_dir.glob("*.json"))
    assert files, "expected frozen benchmark routes on disk"
    for f in files:
        points = load_route(f)
        assert len(points) >= 2
        for lat, lon in points:
            assert 39.296 <= lat <= 39.652 and 30.899 <= lon <= 31.657  # indexed AOI


def test_discover_routes_mixed_prefix_order(tmp_path: Path) -> None:
    # Real dir mixes 'sivri1' with 'sweep-N'; assert the exact discovery order.
    for name in ("sivri1", "sweep-1", "sweep-2", "sweep-10"):
        _write_route(tmp_path / f"{name}.json")
    routes = discover_routes(FlightCompareOptions(routes_dir=tmp_path))
    assert [n for n, _ in routes] == ["sivri1", "sweep-1", "sweep-2", "sweep-10"]


def test_discover_routes_malformed_names_offending_file(tmp_path: Path) -> None:
    _write_route(tmp_path / "good.json")
    (tmp_path / "bad.json").write_text("{ not valid json", encoding="utf-8")
    with pytest.raises(ValueError, match=r"bad\.json"):
        discover_routes(FlightCompareOptions(routes_dir=tmp_path))


def test_build_cases_carry_route_name_suffix() -> None:
    raw = build_raw_case({"false_lock_rate": 0.9}, route_name="sweep-3")
    verify = build_verify_case(
        {"evaluated_frames": 5, "cep90_m": 10.0, "held_rate": 0.1, "false_lock_rate": 0.0},
        {"false_lock_rate": 0.5},
        FlightCompareOptions(),
        route_name="sweep-3",
    )
    assert raw.name == "faiss_raw[sweep-3]"
    assert verify.name == "faiss_verify[sweep-3]"
    assert raw.details["route"] == "sweep-3"
    assert verify.details["route"] == "sweep-3"


def _write_route(path: Path, lat: float = 39.4) -> None:
    path.write_text(json.dumps({"waypoints": [[lat, 31.0], [lat + 0.05, 31.1]]}), encoding="utf-8")


def test_discover_routes_natural_sort(tmp_path: Path) -> None:
    for n in (1, 2, 10):
        _write_route(tmp_path / f"sweep-{n}.json")
    routes = discover_routes(FlightCompareOptions(routes_dir=tmp_path))
    assert [name for name, _ in routes] == ["sweep-1", "sweep-2", "sweep-10"]  # not lexicographic
    assert all(len(wps) == 2 for _, wps in routes)


def test_discover_routes_single_override(tmp_path: Path) -> None:
    for n in (1, 2):
        _write_route(tmp_path / f"sweep-{n}.json")
    one = tmp_path / "sweep-2.json"
    routes = discover_routes(FlightCompareOptions(routes_dir=tmp_path, route_path=one))
    assert [name for name, _ in routes] == ["sweep-2"]  # override ignores the rest


def test_discover_routes_empty_dir_raises(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        discover_routes(FlightCompareOptions(routes_dir=tmp_path))


def test_run_flight_compare_aggregates_multiroute(tmp_path: Path, monkeypatch) -> None:
    """Drive run_flight_compare_benchmark with a fake runner over a mixed
    pass/fail route set; assert summary aggregation + JSON round-trip (no GPU)."""
    import vns.runtime.test_flight as tf
    from vns.benchmark.flight_compare import run_flight_compare_benchmark

    _write_route(tmp_path / "a-good.json", lat=39.40)
    _write_route(tmp_path / "b-bad.json", lat=39.50)

    class FakeOptions:
        def __init__(self, **kw):
            self.__dict__.update(kw)

        def to_run_config(self):
            # flight_compare now hands the runner a grouped RunConfig.
            from vns.runtime.run_config import RunConfig

            return RunConfig.from_options(self)

    class FakeResult:
        def __init__(self, events):
            self.events = events
            self.elapsed_s = 1.0

    class FakeRunner:
        def __init__(self, run_config):
            self.run_config = run_config

        def run(self):
            verify = self.run_config.low_rate.lightglue_verify
            bad = abs(self.run_config.sim.route_waypoints[0][0] - 39.50) < 1e-6
            if not verify:
                return FakeResult([_event("accepted", 500.0) for _ in range(5)])  # raw false-locks
            err = 400.0 if bad else 5.0  # bad route: cep90 gate fails; good route: passes
            return FakeResult([_event("accepted", err) for _ in range(5)])

    monkeypatch.setattr(tf, "TestFlightOptions", FakeOptions)
    monkeypatch.setattr(tf, "TestFlightRunner", FakeRunner)

    out = tmp_path / "result.json"
    suite = run_flight_compare_benchmark(
        FlightCompareOptions(routes_dir=tmp_path, output_dir=tmp_path, json_path=out)
    )

    summary = suite.metadata["summary"]
    assert summary["n_routes"] == 2
    assert (summary["verify_passed"], summary["verify_total"]) == (1, 2)
    assert summary["all_passed"] is False
    assert summary["failed_routes"] == ["b-bad"]
    assert suite.metadata["routes"] == ["a-good", "b-bad"]  # discovery order
    assert suite.passed is False

    data = json.loads(out.read_text(encoding="utf-8"))  # full metadata round-trips
    assert data["metadata"]["summary"]["failed_routes"] == ["b-bad"]
    assert set(data["metadata"]["per_route"]) == {"a-good", "b-bad"}


@pytest.mark.benchmark
@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.skipif(
    not os.environ.get("VNS_FLIGHT_BENCHMARK"),
    reason="set VNS_FLIGHT_BENCHMARK=1 (needs DINOv3/VLAD index + GPU) to run the real flight benchmark",
)
def test_faiss_verify_flight_benchmark_real() -> None:
    from vns.benchmark.flight_compare import FlightCompareOptions, run_flight_compare_benchmark

    # Single route keeps the real run bounded; multi-route is the same loop.
    suite = run_flight_compare_benchmark(
        FlightCompareOptions(route_path=Path("data/benchmarks/faiss_verify/routes/sweep-1.json"))
    )
    cases = {c.name: c for c in suite.cases}

    assert cases["faiss_raw[sweep-1]"].passed is True  # informational, never gates
    assert "faiss_verify[sweep-1]" in cases
    assert suite.metadata["summary"]["n_routes"] == 1
    # Verify should not be worse than raw on false locks.
    verify = cases["faiss_verify[sweep-1]"]
    assert verify.metrics["false_lock_rate"] <= cases["faiss_raw[sweep-1]"].metrics["false_lock_rate"]
    assert suite.metadata["per_route"]["sweep-1"]["verify_passed"] == verify.passed
