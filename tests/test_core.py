from pathlib import Path

import pytest

from vns.core.config import (
    apply_region_override,
    crop_aoi_by_distance,
    list_config_profiles,
    load_config,
    resolve_config_path,
)
from vns.core.geo import bearing_deg, haversine_m, normalize_heading_error, route_length_m
from vns.core.regions import get_region
from vns.core.types import BoundingBox, MatchCandidate
from vns.evaluation.metrics import summarize_errors


class TestGeoHelpers:
    def test_haversine_known_scale(self):
        # One degree latitude is roughly 111.2 km.
        assert haversine_m(0.0, 0.0, 1.0, 0.0) == pytest.approx(111_195, rel=0.01)

    def test_bearing_cardinal_directions(self):
        assert bearing_deg(0.0, 0.0, 1.0, 0.0) == pytest.approx(0.0)
        assert bearing_deg(0.0, 0.0, 0.0, 1.0) == pytest.approx(90.0)

    def test_normalize_heading_error(self):
        assert normalize_heading_error(190.0) == pytest.approx(-170.0)
        assert normalize_heading_error(-190.0) == pytest.approx(170.0)

    def test_route_length(self):
        route = [(0.0, 0.0), (0.0, 1.0), (1.0, 1.0)]
        assert route_length_m(route) == pytest.approx(222_390, rel=0.01)


class TestCoreTypes:
    def test_bounding_box_center(self):
        bbox = BoundingBox(lat_min=10.0, lat_max=12.0, lon_min=20.0, lon_max=24.0)
        center = bbox.center()
        assert center.lat == pytest.approx(11.0)
        assert center.lon == pytest.approx(22.0)

    def test_match_candidate_from_mapping_defaults(self):
        candidate = MatchCandidate.from_mapping({
            "lat_center": 1,
            "lon_center": 2,
            "distance": 0.5,
        })
        assert candidate.tile_id == -1
        assert candidate.rank == 0
        assert candidate.lat_center == pytest.approx(1.0)


class TestConfigHelpers:
    def test_load_config(self, tmp_path: Path):
        cfg_path = tmp_path / "config.yaml"
        cfg_path.write_text("area_of_interest:\n  name: test\n", encoding="utf-8")
        cfg = load_config(cfg_path)
        assert cfg["area_of_interest"]["name"] == "test"

    def test_resolve_config_profile_name(self):
        assert resolve_config_path("cappadocia") == Path("configs/cappadocia.yaml")

    def test_list_config_profiles(self):
        profiles = list_config_profiles()
        assert "cappadocia" in profiles
        assert "eskisehir_z15_dinov3_vlad" in profiles
        assert "san_francisco" in profiles

    def test_apply_region_override(self):
        cfg = {"tiles": {}, "matching": {}, "features": {}}
        updated = apply_region_override(cfg, "morocco_z15")
        region = get_region("morocco_z15")
        assert updated["area_of_interest"]["name"] == region.name
        assert updated["tiles"]["zoom"] == region.zoom
        assert updated["matching"]["index_path"] == "data/faiss_z15.index"
        assert "area_of_interest" not in cfg

    def test_crop_aoi_by_distance_stays_inside_original(self):
        aoi = {
            "name": "wide",
            "lat_min": 10.0,
            "lat_max": 12.0,
            "lon_min": 20.0,
            "lon_max": 24.0,
        }
        cropped = crop_aoi_by_distance(aoi, 10.0)
        assert aoi["lat_min"] <= cropped["lat_min"] <= cropped["lat_max"] <= aoi["lat_max"]
        assert aoi["lon_min"] <= cropped["lon_min"] <= cropped["lon_max"] <= aoi["lon_max"]


class TestMetrics:
    def test_summarize_errors(self):
        summary = summarize_errors(
            [10.0, 20.0, 300.0],
            total_frames=5,
            skipped_frames=1,
            held_frames=1,
            elapsed_s=0.5,
        )
        assert summary.valid_frames == 3
        assert summary.skipped_frames == 1
        assert summary.held_frames == 1
        assert summary.mean_error_m == pytest.approx(110.0)
        assert summary.cep50_m == pytest.approx(20.0)
        assert summary.under_100m_pct == pytest.approx(66.666, rel=0.01)
        assert summary.fps == pytest.approx(6.0)

    def test_summarize_empty_errors(self):
        summary = summarize_errors([], total_frames=2)
        assert summary.valid_frames == 0
        assert not summary.has_errors
        assert summary.under_100m_pct == 0.0
