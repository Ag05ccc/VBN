import json
from pathlib import Path

import numpy as np
import pytest

from vns.benchmark.fixtures import build_golden_tile_dataset
from vns.runtime.test_flight import (
    TestFlightOptions,
    TestFlightRunner,
    _apply_tile_zoom_override,
    _lightglue_match_viz_b64,
    _mosaic_crop_bounds,
)
from vns.matching.lightglue_matcher import LightGlueMatcher
from vns.tiles.database import TileDatabase


def _runtime_config(tmp_path: Path) -> Path:
    fixture = build_golden_tile_dataset(tmp_path / "fixture", grid_size=3)
    db = TileDatabase(fixture.db_path)
    tiles = db.get_all_tiles(zoom=fixture.zoom)
    lat_values = [tile["lat_center"] for tile in tiles]
    lon_values = [tile["lon_center"] for tile in tiles]
    config_path = tmp_path / "runtime.yaml"
    config_path.write_text(
        f"""
area_of_interest:
  name: runtime_test
  lat_min: {min(lat_values)}
  lat_max: {max(lat_values)}
  lon_min: {min(lon_values)}
  lon_max: {max(lon_values)}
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


def test_test_flight_runner_emits_headless_events(tmp_path):
    config_path = _runtime_config(tmp_path)

    result = TestFlightRunner(
        TestFlightOptions(
            config=config_path,
            matcher="template",
            duration_s=2.0,
            record_hz=1.0,
            alt_ft=500.0,
            fov_deg=60.0,
            include_frames=False,
            mosaic_cache_dir=tmp_path,
        )
    ).run()

    assert result.metrics["total_frames"] > 0
    assert result.metrics["valid_frames"] > 0
    first = result.events[0].to_dict()
    assert first["footprint"]
    assert first["estimated_footprint"]
    assert first["camera_frame_b64"] is None


def test_test_flight_runner_accepts_tile_zoom_override(tmp_path):
    config_path = _runtime_config(tmp_path)

    runner = TestFlightRunner(
        TestFlightOptions(
            config=config_path,
            tile_zoom=15,
            matcher="template",
            duration_s=1.0,
            record_hz=1.0,
            mosaic_cache_dir=tmp_path,
        )
    )

    assert runner.cfg["tiles"]["zoom"] == 15
    assert runner.mosaic.zoom == 15


def test_tile_zoom_override_updates_config_without_mutating_source():
    cfg = {
        "tiles": {"zoom": 15},
        "matching": {
            "index_path": "data/faiss_atlas_local.index",
            "metadata_path": "data/faiss_atlas_local_metadata.npy",
        },
    }

    updated = _apply_tile_zoom_override(cfg, 14)

    assert updated["tiles"]["zoom"] == 14
    assert cfg["tiles"]["zoom"] == 15


def test_test_flight_top_k_defaults_to_config_matching_value():
    runner = object.__new__(TestFlightRunner)
    runner.options = TestFlightOptions(top_k=None)
    runner.cfg = {"matching": {"top_k": 10}}

    assert runner._top_k() == 10


def test_test_flight_top_k_option_overrides_config():
    runner = object.__new__(TestFlightRunner)
    runner.options = TestFlightOptions(top_k=3)
    runner.cfg = {"matching": {"top_k": 10}}

    assert runner._top_k() == 3


def test_test_flight_result_writes_json_and_jsonl(tmp_path):
    config_path = _runtime_config(tmp_path)
    result = TestFlightRunner(
        TestFlightOptions(
            config=config_path,
            matcher="template",
            duration_s=1.0,
            record_hz=1.0,
            mosaic_cache_dir=tmp_path,
        )
    ).run()
    json_path = result.save_json(tmp_path / "run.json")
    jsonl_path = result.save_jsonl(tmp_path / "run.jsonl")

    summary = json.loads(json_path.read_text(encoding="utf-8"))
    lines = jsonl_path.read_text(encoding="utf-8").splitlines()
    assert summary["matcher"] == "template"
    assert len(lines) == result.metrics["total_frames"]


def test_test_flight_runner_accepts_custom_route_waypoints(tmp_path):
    config_path = _runtime_config(tmp_path)

    result = TestFlightRunner(
        TestFlightOptions(
            config=config_path,
            matcher="template",
            route_waypoints=(
                (37.7750, -122.4195),
                (37.7760, -122.4185),
                (37.7755, -122.4178),
            ),
            duration_s=1.0,
            record_hz=1.0,
            mosaic_cache_dir=tmp_path,
        )
    ).run()

    assert result.metrics["total_frames"] > 0
    first = result.events[0].to_dict()
    assert first["true_position"]["lat"] > 37.774
    assert first["true_position"]["lon"] < -122.417


def test_test_flight_runner_can_run_until_custom_route_complete(tmp_path):
    config_path = _runtime_config(tmp_path)

    result = TestFlightRunner(
        TestFlightOptions(
            config=config_path,
            matcher="template",
            route_waypoints=(
                (37.7750, -122.4195),
                (37.7760, -122.4185),
            ),
            duration_s=0.1,
            route_until_complete=True,
            record_hz=2.0,
            mosaic_cache_dir=tmp_path,
        )
    ).run()

    assert result.metrics["total_frames"] > 1


def test_lightglue_match_viz_is_generated_backend_side():
    frame = np.zeros((64, 64, 3), dtype=np.uint8)
    frame[20:44, 20:44] = [255, 255, 255]
    mosaic = np.zeros((96, 128, 3), dtype=np.uint8)
    mosaic[30:70, 50:90] = [200, 200, 200]
    match = {
        "score": 0.5,
        "n_matches": 2,
        "n_inliers": 2,
        "n_kp_query": 2,
        "kp_query_all": np.array([[20.0, 20.0], [44.0, 44.0]], dtype=np.float32),
        "kp_query_matched": np.array([[20.0, 20.0], [44.0, 44.0]], dtype=np.float32),
        "kp_mosaic_matched": np.array([[50.0, 30.0], [90.0, 70.0]], dtype=np.float32),
        "mosaic_crop_origin": (0, 0),
        "mosaic_crop_size": (128, 96),
    }

    payload = _lightglue_match_viz_b64(
        frame,
        mosaic,
        match,
        image_format="PNG",
    )

    assert payload


def test_lightglue_draw_matches_rotates_camera_side():
    query = np.zeros((20, 30, 3), dtype=np.uint8)
    query[:, :10] = [255, 0, 0]
    mosaic = np.zeros((20, 30, 3), dtype=np.uint8)
    match = {
        "score": 0.5,
        "n_matches": 0,
        "n_inliers": 0,
        "n_kp_query": 0,
    }

    viz = LightGlueMatcher.draw_matches(
        query,
        mosaic,
        match,
        rotate_query_ccw=True,
    )

    query_side = viz[:, :400]
    assert query_side[280:, :, 2].mean() > query_side[:120, :, 2].mean()


def test_lightglue_draw_matches_uses_matcher_query_image_without_extra_rotation():
    raw_query = np.zeros((20, 30, 3), dtype=np.uint8)
    raw_query[:, :10] = [255, 0, 0]
    matcher_query = np.zeros((20, 30, 3), dtype=np.uint8)
    matcher_query[:, 20:] = [0, 255, 0]
    mosaic = np.zeros((20, 30, 3), dtype=np.uint8)
    match = {
        "score": 0.5,
        "n_matches": 0,
        "n_inliers": 0,
        "n_kp_query": 0,
        "query_viz_image": matcher_query,
    }

    viz = LightGlueMatcher.draw_matches(
        raw_query,
        mosaic,
        match,
        rotate_query_ccw=True,
    )

    query_side = viz[:, :600]
    assert query_side[:, -160:, 1].mean() > query_side[:, :160, 1].mean()
    assert query_side[:, :, 2].mean() < 5.0


def test_mosaic_crop_bounds_are_serializable():
    class FakeMosaic:
        def pixel_to_latlon(self, px, py):
            return 10.0 - py * 0.1, 20.0 + px * 0.1

    bounds = _mosaic_crop_bounds(FakeMosaic(), (2, 3), (4, 5))

    assert bounds["lat_min"] == pytest.approx(9.2)
    assert bounds["lat_max"] == pytest.approx(9.7)
    assert bounds["lon_min"] == pytest.approx(20.2)
    assert bounds["lon_max"] == pytest.approx(20.6)
    assert bounds["polygon"][0]["lat"] == pytest.approx(9.7)
    assert bounds["polygon"][0]["lon"] == pytest.approx(20.2)
