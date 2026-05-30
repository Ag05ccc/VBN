import pytest

from vns.pipeline import matcher_factory
from vns.pipeline.matcher_factory import MatcherBundle, MatcherFactoryOptions, build_matcher_bundle
from vns.pipeline.simulation_factory import (
    RouteOptions,
    SimulationOptions,
    build_simulation_bundle,
    build_waypoints,
    resolve_duration_s,
)


def test_matcher_factory_options_defaults():
    opts = MatcherFactoryOptions()
    assert opts.search_radius_m == 500.0
    assert opts.min_score == 0.3
    assert not opts.template
    assert not opts.patch
    assert not opts.lightglue


def test_matcher_bundle_mirrors_loop_variables():
    bundle = MatcherBundle(mode="faiss", faiss_idx=object(), extractor=object())
    assert bundle.mode == "faiss"
    assert bundle.faiss_idx is not None
    assert bundle.extractor is not None
    assert bundle.template_matcher is None


def test_faiss_matcher_uses_configured_descriptor_factory(monkeypatch):
    class FakeExtractor:
        pass

    class FakeFaissIndex:
        def __init__(self, use_gpu=True):
            self.use_gpu = use_gpu

        def load(self, index_path, metadata_path):
            self.index_path = index_path
            self.metadata_path = metadata_path
            self.ntotal = 1

    captured = {}

    def fake_build_descriptor_extractor(cfg):
        captured["cfg"] = cfg
        return FakeExtractor()

    monkeypatch.setattr(matcher_factory, "build_descriptor_extractor", fake_build_descriptor_extractor)
    import vns.matching.faiss_index as faiss_index

    monkeypatch.setattr(faiss_index, "FaissIndex", FakeFaissIndex)

    cfg = {
        "features": {
            "backbone": "dinov3",
            "descriptor": "vlad",
            "model": "dinov3_vitl16_sat493m",
        },
        "matching": {
            "index_path": "fake.index",
            "metadata_path": "fake.npy",
        },
    }

    bundle = build_matcher_bundle(cfg, object(), object(), MatcherFactoryOptions(use_gpu=False))

    assert bundle.mode == "faiss"
    assert isinstance(bundle.extractor, FakeExtractor)
    assert captured["cfg"] is cfg
    assert bundle.faiss_idx.index_path == "fake.index"


def test_build_waypoints_prepends_aoi_center():
    aoi = {"lat_min": 10.0, "lat_max": 12.0, "lon_min": 20.0, "lon_max": 24.0}
    waypoints = build_waypoints(aoi, RouteOptions(route="rectangle", margin=0.1))
    assert len(waypoints) == 5
    assert waypoints[0] == pytest.approx((11.0, 22.0))


def test_resolve_duration_auto_extends_default():
    opts = SimulationOptions(duration_s=600.0, cruise_ms=36.0, duration_margin=1.3)
    assert resolve_duration_s(36_000.0, opts) == pytest.approx(1300.0)


def test_resolve_duration_respects_explicit_duration():
    opts = SimulationOptions(duration_s=42.0)
    assert resolve_duration_s(36_000.0, opts) == pytest.approx(42.0)


def test_build_simulation_bundle_sets_record_cadence():
    aoi = {"lat_min": 10.0, "lat_max": 10.1, "lon_min": 20.0, "lon_max": 20.1}
    bundle = build_simulation_bundle(
        aoi,
        RouteOptions(route="rectangle"),
        SimulationOptions(dt=0.1, record_hz=2.0, duration_s=60.0),
    )
    assert bundle.record_every_n == 5
    assert len(bundle.waypoints) == 5
    assert bundle.duration_s == pytest.approx(60.0)
    assert hasattr(bundle.runner, "run_route")
