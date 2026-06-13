from __future__ import annotations

from typing import Any

import numpy as np

from vns.core.geo import haversine_m
from vns.localization.fusion.measurements import (
    AbsolutePositionCandidate,
    FusedNavigationState,
    HighRateMeasurement,
    LowRateMeasurement,
)
from vns.localization.fusion.simple_fusion import SimpleFusionEstimator
from vns.localization.high_rate.base import HighRateTrackerProtocol
from vns.localization.low_rate.base import LowRateRelocalizerProtocol
from vns.localization.low_rate.dinov2_faiss_relocalizer import DINOv2FaissRelocalizer
from vns.localization.low_rate.dinov3_vlad_relocalizer import DINOv3VladRelocalizer
from vns.localization.low_rate.lightglue_verifier import LightGlueVerifier


class FakeHighRateTracker:
    name = "fake_high_rate"

    def reset(self, state: FusedNavigationState | None = None) -> None:
        self.seed = state

    def update(
        self,
        frame: Any,
        *,
        timestamp_s: float,
        prior_state: FusedNavigationState | None = None,
    ) -> HighRateMeasurement:
        return HighRateMeasurement(
            timestamp_s=timestamp_s,
            delta_north_m=10.0,
            confidence=0.9,
            status="accepted",
        )


class FakeLowRateRelocalizer:
    name = "fake_low_rate"

    def reset(self) -> None:
        self.reset_called = True

    def localize(
        self,
        frame: Any,
        *,
        timestamp_s: float,
        prior_state: FusedNavigationState | None = None,
    ) -> LowRateMeasurement:
        return LowRateMeasurement(
            timestamp_s=timestamp_s,
            candidates=(
                AbsolutePositionCandidate(
                    lat=38.1,
                    lon=34.2,
                    confidence=0.95,
                    uncertainty_m=5.0,
                ),
            ),
            confidence=0.95,
            status="accepted",
        )


def test_protocol_backends_can_be_used_through_contracts() -> None:
    high_rate: HighRateTrackerProtocol = FakeHighRateTracker()
    low_rate: LowRateRelocalizerProtocol = FakeLowRateRelocalizer()

    high = high_rate.update(None, timestamp_s=1.0)
    low = low_rate.localize(None, timestamp_s=2.0)

    assert high.accepted
    assert high.delta_north_m == 10.0
    assert low.accepted
    assert low.best is not None
    assert low.best.lat == 38.1


def test_simple_fusion_corrects_to_low_rate_candidate() -> None:
    fusion = SimpleFusionEstimator()
    state = fusion.correct(
        LowRateMeasurement(
            timestamp_s=2.0,
            candidates=(
                AbsolutePositionCandidate(
                    lat=38.1,
                    lon=34.2,
                    confidence=0.95,
                    uncertainty_m=5.0,
                ),
            ),
            status="accepted",
        )
    )

    assert state.lat == 38.1
    assert state.lon == 34.2
    assert state.uncertainty_m == 5.0
    assert state.status == "corrected"
    assert state.source == "low_rate"


def test_simple_fusion_predicts_with_high_rate_delta() -> None:
    fusion = SimpleFusionEstimator(
        FusedNavigationState(
            timestamp_s=0.0,
            lat=38.0,
            lon=34.0,
            heading_deg=90.0,
            status="initialized",
        )
    )

    state = fusion.predict(
        HighRateMeasurement(
            timestamp_s=1.0,
            delta_north_m=25.0,
            delta_east_m=10.0,
            delta_heading_deg=5.0,
            confidence=0.8,
            status="accepted",
        )
    )

    assert state.status == "predicted"
    assert state.source == "high_rate"
    assert state.heading_deg == 95.0
    assert state.lat is not None
    assert state.lon is not None
    assert 26.0 <= haversine_m(38.0, 34.0, state.lat, state.lon) <= 28.0


def test_dinov3_vlad_relocalizer_uses_verifier_stage() -> None:
    class FakeDescriptor:
        def extract_one(self, frame):
            return np.array([1.0, 0.0], dtype=np.float32)

    class FakeIndex:
        def query(self, descriptor, top_k):
            return [
                {
                    "rank": 0,
                    "tile_id": 10,
                    "lat_center": 38.1,
                    "lon_center": 34.2,
                    "distance": 0.25,
                },
                {
                    "rank": 1,
                    "tile_id": 11,
                    "lat_center": 38.3,
                    "lon_center": 34.4,
                    "distance": 0.5,
                },
            ]

    class FakeVerifier:
        name = "fake_lightglue_verifier"

        def verify(self, frame, candidates, *, timestamp_s, prior_state=None):
            from vns.localization.low_rate.base import CandidateVerificationResult

            return CandidateVerificationResult(
                candidates=(candidates[1],),
                status="accepted",
                debug={"picked": "second"},
            )

    relocalizer = DINOv3VladRelocalizer(
        FakeDescriptor(),
        FakeIndex(),
        verifier=FakeVerifier(),
        top_k=2,
    )

    measurement = relocalizer.localize(None, timestamp_s=5.0)

    assert measurement.accepted
    assert measurement.best is not None
    assert measurement.best.source_id == 11
    assert measurement.debug is not None
    assert measurement.debug.details["verifier"] == "fake_lightglue_verifier"


def test_dinov2_faiss_relocalizer_names_existing_baseline() -> None:
    class FakeDescriptor:
        def extract_one(self, frame):
            return np.array([1.0, 0.0], dtype=np.float32)

    class FakeIndex:
        def query(self, descriptor, top_k):
            return [
                {
                    "rank": 0,
                    "tile_id": 7,
                    "lat_center": 38.1,
                    "lon_center": 34.2,
                    "distance": 0.0,
                },
            ]

    relocalizer = DINOv2FaissRelocalizer(FakeDescriptor(), FakeIndex(), top_k=1)
    measurement = relocalizer.localize(None, timestamp_s=1.0)

    assert measurement.accepted
    assert measurement.best is not None
    assert measurement.best.source_id == 7
    assert measurement.debug is not None
    assert measurement.debug.backend == "dinov2_faiss"


def test_lightglue_verifier_accepts_and_reranks_verified_candidates() -> None:
    class FakeLightGlueMatcher:
        def match(self, frame, *, ref_lat, ref_lon, **kwargs):
            if ref_lat < 38.2:
                return {
                    "lat_center": 38.11,
                    "lon_center": 34.21,
                    "score": 0.2,
                    "n_matches": 30,
                    "n_inliers": 20,
                    "search_radius_m": kwargs["search_radius_m"],
                }
            return {
                "lat_center": 38.31,
                "lon_center": 34.41,
                "score": 0.8,
                "n_matches": 60,
                "n_inliers": 45,
                "search_radius_m": kwargs["search_radius_m"],
            }

    candidates = (
        AbsolutePositionCandidate(lat=38.1, lon=34.2, confidence=0.9, source_id=1),
        AbsolutePositionCandidate(lat=38.3, lon=34.4, confidence=0.8, source_id=2),
    )
    verifier = LightGlueVerifier(
        FakeLightGlueMatcher(),
        search_radius_m=250.0,
        min_inliers=10,
        min_score=0.1,
    )

    result = verifier.verify(np.zeros((16, 16, 3), dtype=np.uint8), candidates, timestamp_s=1.0)

    assert result.status == "accepted"
    assert len(result.candidates) == 2
    assert result.candidates[0].source_id == 2
    assert result.candidates[0].lat == 38.31
    assert result.candidates[0].debug["verified_by"] == "lightglue"


def test_lightglue_verifier_holds_when_geometry_is_weak() -> None:
    class FakeLightGlueMatcher:
        def match(self, frame, *, ref_lat, ref_lon, **kwargs):
            return {
                "lat_center": ref_lat,
                "lon_center": ref_lon,
                "score": 0.01,
                "n_matches": 8,
                "n_inliers": 3,
            }

    verifier = LightGlueVerifier(
        FakeLightGlueMatcher(),
        min_inliers=10,
        min_score=0.1,
    )
    result = verifier.verify(
        np.zeros((16, 16, 3), dtype=np.uint8),
        (AbsolutePositionCandidate(lat=38.1, lon=34.2, confidence=0.9),),
        timestamp_s=1.0,
    )

    assert result.status == "held_verifier"
    assert result.candidates == ()
    assert result.debug is not None
    assert result.debug["accepted"] == 0


def test_fusion_innovation_gate_rejects_outlier() -> None:
    fusion = SimpleFusionEstimator(
        FusedNavigationState(timestamp_s=0.0, lat=39.5, lon=31.0, status="seeded")
    )
    # A good fix close to the prior, tight uncertainty -> accepted (corrected).
    good = LowRateMeasurement(
        timestamp_s=1.0,
        candidates=(AbsolutePositionCandidate(lat=39.5001, lon=31.0001, uncertainty_m=5.0, confidence=1.0),),
        uncertainty_m=5.0,
        status="accepted",
    )
    assert fusion.correct(good, gate_k=3.0).status == "corrected"

    # An outlier ~133 m away with tight 5 m uncertainty: innovation 133 > 3*5 -> rejected.
    outlier = LowRateMeasurement(
        timestamp_s=2.0,
        candidates=(AbsolutePositionCandidate(lat=39.5013, lon=31.0, uncertainty_m=5.0, confidence=1.0),),
        uncertainty_m=5.0,
        status="accepted",
    )
    s2 = fusion.correct(outlier, gate_k=3.0)
    assert s2.status == "rejected_outlier"
    # Position did NOT jump to the outlier — it held near the good fix.
    assert haversine_m(s2.lat, s2.lon, 39.5001, 31.0001) < 5.0

    # Without the gate (gate_k=None) the same outlier IS accepted (back-compat).
    s3 = fusion.correct(outlier, gate_k=None)
    assert s3.status == "corrected"
    assert abs(s3.lat - 39.5013) < 1e-6


class _FakeDescriptor:
    def extract_one(self, frame):
        return np.array([1.0, 0.0], dtype=np.float32)


class _FakeIndex:
    def query(self, descriptor, top_k):
        return [
            {"rank": 0, "tile_id": 7, "lat_center": 38.1, "lon_center": 34.2, "distance": 0.0},
        ]


def test_registry_lists_known_backends() -> None:
    from vns.localization.low_rate.registry import available_low_rate_relocalizers

    names = available_low_rate_relocalizers()
    assert "descriptor_faiss" in names
    assert "dinov2_faiss" in names
    assert "dinov3_vlad" in names


def test_registry_builds_protocol_satisfying_backend() -> None:
    from vns.localization.low_rate.base import LowRateRelocalizerProtocol
    from vns.localization.low_rate.registry import build_low_rate_relocalizer

    # Default name -> descriptor_faiss; usable through the protocol surface.
    reloc: LowRateRelocalizerProtocol = build_low_rate_relocalizer(
        extractor=_FakeDescriptor(), index=_FakeIndex(), top_k=1
    )
    assert reloc.name == "descriptor_faiss"
    measurement = reloc.localize(None, timestamp_s=1.0)
    assert measurement.accepted
    assert measurement.best is not None
    assert measurement.best.source_id == 7


def test_registry_named_backend_matches_direct_construction() -> None:
    from vns.localization.low_rate.registry import build_low_rate_relocalizer

    reloc = build_low_rate_relocalizer(
        "dinov2_faiss", extractor=_FakeDescriptor(), index=_FakeIndex(), top_k=1
    )
    assert isinstance(reloc, DINOv2FaissRelocalizer)
    assert reloc.name == "dinov2_faiss"


def test_registry_rejects_unknown_name() -> None:
    import pytest

    from vns.localization.low_rate.registry import build_low_rate_relocalizer

    with pytest.raises(ValueError):
        build_low_rate_relocalizer(
            "does_not_exist", extractor=_FakeDescriptor(), index=_FakeIndex()
        )


def test_registry_allows_runtime_registration() -> None:
    from vns.localization.low_rate.registry import (
        available_low_rate_relocalizers,
        build_low_rate_relocalizer,
        register_low_rate_relocalizer,
    )

    sentinel = object()
    register_low_rate_relocalizer(
        "_test_custom", lambda extractor, index, verifier, top_k: sentinel
    )
    try:
        assert "_test_custom" in available_low_rate_relocalizers()
        assert (
            build_low_rate_relocalizer(
                "_test_custom", extractor=_FakeDescriptor(), index=_FakeIndex()
            )
            is sentinel
        )
    finally:
        # Keep the global registry clean for other tests.
        from vns.localization.low_rate import registry as _registry

        _registry._REGISTRY.pop("_test_custom", None)
