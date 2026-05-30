import json
import subprocess
import sys
from pathlib import Path

from vns.benchmark.fixtures import build_golden_tile_dataset
from vns.tiles.database import TileDatabase


REPO_ROOT = Path(__file__).resolve().parents[1]


def _config(tmp_path: Path) -> Path:
    fixture = build_golden_tile_dataset(tmp_path / "fixture", grid_size=3)
    db = TileDatabase(fixture.db_path)
    tiles = db.get_all_tiles(zoom=fixture.zoom)
    config_path = tmp_path / "runtime.yaml"
    config_path.write_text(
        f"""
area_of_interest:
  name: runtime_cli
  lat_min: {min(tile['lat_center'] for tile in tiles)}
  lat_max: {max(tile['lat_center'] for tile in tiles)}
  lon_min: {min(tile['lon_center'] for tile in tiles)}
  lon_max: {max(tile['lon_center'] for tile in tiles)}
tiles:
  zoom: {fixture.zoom}
database:
  path: "{fixture.db_path}"
features:
  model: dinov2_vitb14
  device: cpu
matching:
  index_path: "{tmp_path / 'missing.index'}"
  metadata_path: "{tmp_path / 'missing.npy'}"
""",
        encoding="utf-8",
    )
    return config_path


def test_run_test_flight_cli_writes_outputs(tmp_path):
    config_path = _config(tmp_path)
    summary_path = tmp_path / "summary.json"
    events_path = tmp_path / "events.jsonl"

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "vns.cli.run_test_flight",
            "--config",
            str(config_path),
            "--duration",
            "1",
            "--json",
            str(summary_path),
            "--jsonl",
            str(events_path),
        ],
        cwd=REPO_ROOT,
        text=True,
        capture_output=True,
        check=True,
    )

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert "Saved summary" in result.stderr
    assert summary["matcher"] == "template"
    assert events_path.exists()


def test_run_test_flight_cli_accepts_route_file(tmp_path):
    config_path = _config(tmp_path)
    route_path = tmp_path / "route.json"
    summary_path = tmp_path / "summary.json"
    events_path = tmp_path / "events.jsonl"
    route_path.write_text(
        json.dumps(
            {
                "waypoints": [
                    {"lat": 37.7750, "lon": -122.4195},
                    {"lat": 37.7760, "lng": -122.4185},
                ]
            }
        ),
        encoding="utf-8",
    )

    subprocess.run(
        [
            sys.executable,
            "-m",
            "vns.cli.run_test_flight",
            "--config",
            str(config_path),
            "--route-file",
            str(route_path),
            "--duration",
            "1",
            "--json",
            str(summary_path),
            "--jsonl",
            str(events_path),
        ],
        cwd=REPO_ROOT,
        text=True,
        capture_output=True,
        check=True,
    )

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["metrics"]["total_frames"] > 0
    assert events_path.exists()
