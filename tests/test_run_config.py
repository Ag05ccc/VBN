"""Tests for the grouped RunConfig and its round-trip with TestFlightOptions.

These pin the invariant that the structured config is a faithful regrouping of
the flat god-config: every field maps to exactly one group, defaults match, and
flat -> grouped -> flat is the identity. This is what makes adopting RunConfig
inside the runner a behavior-preserving refactor.
"""

from __future__ import annotations

from dataclasses import fields

from vns.runtime.run_config import (
    AtlasConfig,
    DataTestSeamConfig,
    FusionConfig,
    HighRateConfig,
    LowRateConfig,
    RunConfig,
    SchedulerConfig,
    SimConfig,
)
from vns.runtime.test_flight import TestFlightOptions

_GROUPS = (
    SimConfig,
    LowRateConfig,
    HighRateConfig,
    FusionConfig,
    SchedulerConfig,
    AtlasConfig,
    DataTestSeamConfig,
)


def test_every_flat_field_maps_to_exactly_one_group() -> None:
    flat_names = {f.name for f in fields(TestFlightOptions)}
    grouped: dict[str, str] = {}
    for group_cls in _GROUPS:
        for f in fields(group_cls):
            assert f.name not in grouped, f"{f.name} appears in two groups"
            grouped[f.name] = group_cls.__name__
    assert set(grouped) == flat_names, (
        f"missing={flat_names - set(grouped)} extra={set(grouped) - flat_names}"
    )


def test_default_run_config_matches_default_options() -> None:
    opt = TestFlightOptions()
    flat = RunConfig().to_flat()
    for f in fields(TestFlightOptions):
        assert flat[f.name] == getattr(opt, f.name), f"default differs for {f.name}"


def test_round_trip_default_is_identity() -> None:
    opt = TestFlightOptions()
    restored = TestFlightOptions(**opt.to_run_config().to_flat())
    assert restored == opt


def test_round_trip_non_default_is_identity() -> None:
    opt = TestFlightOptions(
        matcher="faiss",
        route="line",
        legs=3,
        duration_s=12.0,
        alt_ft=2400.0,
        fov_deg=55.0,
        search_radius_m=1234.0,
        min_score=0.42,
        top_k=7,
        lightglue_verify=True,
        verify_min_inliers=15,
        verify_fine_zoom=True,
        use_fusion=True,
        fusion_gate_k=2.5,
        fix_min_margin=0.05,
        fix_uncertainty_m=300.0,
        fix_reacquire_after=4,
        low_rate_every_n=5,
        low_rate_uncertainty_m=500.0,
        low_rate_run_on_loss=False,
        no_gate=False,
        gate_select="margin",
        include_frames=True,
        include_match_debug=True,
        frame_format="PNG",
        autopilot_inject=True,
        autopilot_device="udp:127.0.0.1:14551",
        high_rate=True,
        high_rate_backend="lightglue",
        high_rate_match_interval=3,
        camera_realism=True,
        realism_seed=7,
        gaussian_sigma=2.0,
        motion_blur=False,
        external_trajectory=("a", "b"),
        external_frame_source=object(),
        cfg_override={"database": {"path": "x"}},
        route_waypoints=((39.0, 31.0), (39.1, 31.1)),
    )
    restored = TestFlightOptions(**opt.to_run_config().to_flat())
    assert restored == opt


def test_from_options_routes_fields_to_groups() -> None:
    opt = TestFlightOptions(
        matcher="faiss",
        use_fusion=True,
        low_rate_every_n=5,
        high_rate=True,
        autopilot_inject=True,
        external_trajectory=("a",),
    )
    rc = opt.to_run_config()
    assert rc.low_rate.matcher == "faiss"
    assert rc.fusion.use_fusion is True
    assert rc.scheduler.low_rate_every_n == 5
    assert rc.high_rate.high_rate is True
    assert rc.atlas.autopilot_inject is True
    assert rc.datatest.external_trajectory == ("a",)


def test_from_run_config_is_inverse_of_to_run_config() -> None:
    opt = TestFlightOptions(
        matcher="faiss",
        use_fusion=True,
        low_rate_every_n=5,
        high_rate=True,
        autopilot_inject=True,
        external_trajectory=("a",),
        top_k=9,
    )
    rc = opt.to_run_config()
    assert TestFlightOptions.from_run_config(rc) == opt


def test_grouped_to_flat_to_grouped_identity() -> None:
    rc = RunConfig.from_options(
        TestFlightOptions(matcher="faiss", high_rate=True, use_fusion=True)
    )
    round_tripped = TestFlightOptions.from_run_config(rc).to_run_config()
    assert round_tripped == rc


def test_run_config_is_excluded_from_pytest_collection() -> None:
    # RunConfig/groups must not be mistaken for test classes (no __test__=False
    # needed because they don't start with "Test"), but TestFlightOptions does.
    assert getattr(TestFlightOptions, "__test__", True) is False
