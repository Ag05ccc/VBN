import json

import pytest

from vns.benchmark.controlled import ControlledBenchmarkOptions, run_controlled_benchmark
from vns.benchmark.fixtures import build_golden_tile_dataset
from vns.tiles.database import TileDatabase


pytestmark = pytest.mark.benchmark


def test_golden_fixture_builds_tile_database(tmp_path):
    fixture = build_golden_tile_dataset(tmp_path / "fixture", grid_size=3)
    db = TileDatabase(fixture.db_path)

    assert db.count(zoom=fixture.zoom) == 9
    assert fixture.center_tile_xy()


def test_controlled_benchmark_passes_and_writes_json(tmp_path):
    json_path = tmp_path / "result.json"

    result = run_controlled_benchmark(
        ControlledBenchmarkOptions(
            output_dir=tmp_path / "golden",
            json_path=json_path,
        )
    )

    assert result.passed
    assert [case.name for case in result.cases] == [
        "exact_tile",
        "crop_from_mosaic",
        "short_route_template",
    ]
    assert all(case.metrics["valid_frames"] == case.metrics["total_frames"] for case in result.cases)

    data = json.loads(json_path.read_text(encoding="utf-8"))
    assert data["name"] == "golden_controlled"
    assert data["passed"] is True
    assert data["metadata"]["camera_realism"] == "none"
