"""FAISS + LightGlue verifier wiring in the per-frame matcher dispatch."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from vns.localization.low_rate.lightglue_verifier import LightGlueVerifier
from vns.pipeline.frame_matcher import FrameMatchOptions, _match_faiss
from vns.pipeline.matcher_factory import MatcherBundle


class _FakeExtractor:
    def extract_one(self, frame):
        return np.array([1.0, 0.0], dtype=np.float32)


class _FakeFaiss:
    def query(self, descriptor, top_k):
        return [
            {"rank": 0, "tile_id": 10, "lat_center": 38.10, "lon_center": 34.20, "distance": 0.25},
            {"rank": 1, "tile_id": 11, "lat_center": 38.30, "lon_center": 34.40, "distance": 0.50},
        ]


class _StrongLightGlue:
    """Refines each candidate slightly; second candidate has stronger geometry."""

    def match(self, frame, *, ref_lat, ref_lon, **kwargs):
        if ref_lat < 38.2:
            return {
                "lat_center": 38.11, "lon_center": 34.21, "score": 0.2,
                "n_matches": 30, "n_inliers": 20, "search_radius_m": kwargs["search_radius_m"],
                "mosaic_crop_origin": (0, 0), "mosaic_crop_size": (256, 256),
            }
        return {
            "lat_center": 38.31, "lon_center": 34.41, "score": 0.8,
            "n_matches": 60, "n_inliers": 45, "search_radius_m": kwargs["search_radius_m"],
            "mosaic_crop_origin": (10, 10), "mosaic_crop_size": (256, 256),
        }


class _WeakLightGlue:
    def match(self, frame, *, ref_lat, ref_lon, **kwargs):
        return {"lat_center": ref_lat, "lon_center": ref_lon, "score": 0.01,
                "n_matches": 8, "n_inliers": 3}


def _state():
    return SimpleNamespace(t_sec=1.0, alt_m=700.0, heading_deg=0.0,
                           lat=38.3, lon=34.4, pitch_deg=0.0, roll_deg=0.0)


def _bundle(matcher):
    return MatcherBundle(
        mode="faiss",
        faiss_idx=_FakeFaiss(),
        extractor=_FakeExtractor(),
        lightglue_matcher=matcher,
        verifier=LightGlueVerifier(matcher, search_radius_m=250.0, min_inliers=10, min_score=0.1),
    )


def test_faiss_verify_accepts_reranks_and_refines() -> None:
    result = _match_faiss(
        frame=np.zeros((16, 16, 3), dtype=np.uint8),
        state=_state(),
        matchers=_bundle(_StrongLightGlue()),
        gate=None,
        options=FrameMatchOptions(fov_deg=60.0, top_k=5),
    )

    assert result.status == "accepted"
    assert result.best is not None
    # Stronger-geometry candidate (rank 1, tile 11) wins after reranking.
    assert result.best["tile_id"] == 11
    # Estimate is the LightGlue-refined continuous position, not the FAISS tile center.
    assert result.best["lat_center"] == 38.31
    assert result.best["lon_center"] == 34.41
    # Refined best carries geometric fields so downstream debug/record works.
    assert result.best["n_matches"] == 60
    assert result.best["n_inliers"] == 45
    # Raw FAISS top-K are preserved as candidates (the coarse retrieval markers).
    assert len(result.candidates) == 2
    assert {c["tile_id"] for c in result.candidates} == {10, 11}
    assert result.debug is not None and result.debug["type"] == "faiss_verify"


def test_faiss_verify_holds_on_weak_geometry() -> None:
    result = _match_faiss(
        frame=np.zeros((16, 16, 3), dtype=np.uint8),
        state=_state(),
        matchers=_bundle(_WeakLightGlue()),
        gate=None,
        options=FrameMatchOptions(fov_deg=60.0, top_k=5),
    )

    assert result.best is None
    assert result.status == "held_verifier"
    # Even when held, the coarse FAISS candidates remain available.
    assert len(result.candidates) == 2


def test_faiss_verify_emits_per_candidate_checks() -> None:
    # Accepted frame: both candidates pass -> per-candidate checks all accepted.
    accepted = _match_faiss(
        frame=np.zeros((16, 16, 3), dtype=np.uint8),
        state=_state(),
        matchers=_bundle(_StrongLightGlue()),
        gate=None,
        options=FrameMatchOptions(fov_deg=60.0, top_k=5),
    )
    checks = accepted.debug["verification"]["checks"]
    assert len(checks) == 2
    assert all(c["accepted"] for c in checks)
    assert {c["rank"] for c in checks} == {0, 1}
    assert {c["source_id"] for c in checks} == {10, 11}
    assert all(c["n_inliers"] >= 10 for c in checks)

    # Held frame: all candidates fail geometry -> checks all rejected with reason.
    held = _match_faiss(
        frame=np.zeros((16, 16, 3), dtype=np.uint8),
        state=_state(),
        matchers=_bundle(_WeakLightGlue()),
        gate=None,
        options=FrameMatchOptions(fov_deg=60.0, top_k=5),
    )
    wchecks = held.debug["verification"]["checks"]
    assert len(wchecks) == 2
    assert all((not c["accepted"]) and c["reason"] == "weak_geometry" for c in wchecks)
    assert held.debug["verification"]["accepted"] == 0


def test_faiss_without_verifier_is_unchanged() -> None:
    bundle = MatcherBundle(mode="faiss", faiss_idx=_FakeFaiss(), extractor=_FakeExtractor())
    result = _match_faiss(
        frame=np.zeros((16, 16, 3), dtype=np.uint8),
        state=_state(),
        matchers=bundle,
        gate=None,
        options=FrameMatchOptions(fov_deg=60.0, top_k=5),
    )

    assert result.status == "accepted"
    # No verifier => plain FAISS top-1 tile center (coarse).
    assert result.best["tile_id"] == 10
    assert result.best["lat_center"] == 38.10
