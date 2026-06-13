"""Unit tests for the F2 fix gates: margin gate (ambiguous fix -> held) and the
uncertainty fallback that arms SimpleFusionEstimator's innovation gate.

Defaults-off is the critical regression guarantee: with fix_min_margin=None and
fix_uncertainty_m=None nothing in the fusion path changes.
"""

from types import SimpleNamespace

from vns.localization.fusion.measurements import (
    AbsolutePositionCandidate,
    LowRateMeasurement,
)
from vns.localization.fusion.simple_fusion import SimpleFusionEstimator
from vns.runtime.test_flight import TestFlightOptions, TestFlightRunner


def _event(candidates):
    return SimpleNamespace(candidates=candidates)


def _cand(distance):
    return {"distance": distance, "lat": 0.0, "lon": 0.0, "rank": 0}


class TestFixMargin:
    def test_margin_is_top2_minus_top1(self):
        ev = _event([_cand(0.40), _cand(0.55)])
        assert abs(TestFlightRunner._fix_margin(ev) - 0.15) < 1e-9

    def test_none_with_single_candidate(self):
        assert TestFlightRunner._fix_margin(_event([_cand(0.4)])) is None

    def test_none_with_missing_distance(self):
        ev = _event([_cand(0.4), {"distance": None, "lat": 0, "lon": 0}])
        assert TestFlightRunner._fix_margin(ev) is None

    def test_object_candidates_supported(self):
        ev = _event([SimpleNamespace(distance=0.3), SimpleNamespace(distance=0.42)])
        assert abs(TestFlightRunner._fix_margin(ev) - 0.12) < 1e-9


class TestOptionsDefaults:
    def test_gates_default_off(self):
        opts = TestFlightOptions()
        assert opts.fix_min_margin is None
        assert opts.fix_uncertainty_m is None


class TestInnovationGateArming:
    """The estimator's gate engages only with a positive uncertainty -- the
    fix_uncertainty_m fallback exists to provide exactly that."""

    def _seeded(self):
        est = SimpleFusionEstimator()
        est.correct(
            LowRateMeasurement(
                timestamp_s=0.0,
                candidates=(AbsolutePositionCandidate(lat=10.0, lon=10.0, confidence=1.0),),
                uncertainty_m=100.0,
                status="accepted",
            ),
            gate_k=3.0,
        )
        return est

    def _fix(self, lat, lon, uncertainty):
        return LowRateMeasurement(
            timestamp_s=1.0,
            candidates=(AbsolutePositionCandidate(lat=lat, lon=lon, confidence=1.0),),
            uncertainty_m=uncertainty,
            status="accepted",
        )

    def test_outlier_rejected_when_uncertainty_set(self):
        est = self._seeded()
        # ~11 km jump >> 3 * 250 m
        state = est.correct(self._fix(10.1, 10.0, 250.0), gate_k=3.0)
        assert state.status == "rejected_outlier"
        assert abs(state.lat - 10.0) < 1e-9  # position held

    def test_outlier_accepted_when_uncertainty_missing(self):
        est = self._seeded()
        state = est.correct(self._fix(10.1, 10.0, None), gate_k=3.0)
        assert state.status == "corrected"  # gate inert without sigma (the F2 finding)

    def test_inlier_accepted_with_uncertainty(self):
        est = self._seeded()
        # ~110 m move < 3 * 250 m
        state = est.correct(self._fix(10.001, 10.0, 250.0), gate_k=3.0)
        assert state.status == "corrected"


class TestReacquisition:
    """After N consecutive innovation rejections the next fix must be accepted
    unconditionally -- otherwise a drifted estimate deadlocks (F1c P09)."""

    def _est(self, reacquire_after):
        est = SimpleFusionEstimator(reacquire_after=reacquire_after)
        est.correct(
            LowRateMeasurement(
                timestamp_s=0.0,
                candidates=(AbsolutePositionCandidate(lat=10.0, lon=10.0, confidence=1.0),),
                uncertainty_m=100.0,
                status="accepted",
            ),
            gate_k=3.0,
        )
        return est

    def _outlier(self, t):
        return LowRateMeasurement(
            timestamp_s=t,
            candidates=(AbsolutePositionCandidate(lat=10.1, lon=10.0, confidence=1.0),),
            uncertainty_m=250.0,
            status="accepted",
        )

    def test_deadlock_broken_after_n_rejects(self):
        est = self._est(reacquire_after=2)
        assert est.correct(self._outlier(1.0), gate_k=3.0).status == "rejected_outlier"
        assert est.correct(self._outlier(2.0), gate_k=3.0).status == "rejected_outlier"
        state = est.correct(self._outlier(3.0), gate_k=3.0)  # reacquire
        assert state.status == "corrected"
        assert abs(state.lat - 10.1) < 1e-9

    def test_counter_resets_on_accept(self):
        est = self._est(reacquire_after=2)
        est.correct(self._outlier(1.0), gate_k=3.0)
        # inlier accepted -> counter resets
        inlier = LowRateMeasurement(
            timestamp_s=2.0,
            candidates=(AbsolutePositionCandidate(lat=10.0005, lon=10.0, confidence=1.0),),
            uncertainty_m=250.0,
            status="accepted",
        )
        assert est.correct(inlier, gate_k=3.0).status == "corrected"
        # next two outliers must again be rejected (counter restarted)
        assert est.correct(self._outlier(3.0), gate_k=3.0).status == "rejected_outlier"
        assert est.correct(self._outlier(4.0), gate_k=3.0).status == "rejected_outlier"

    def test_off_by_default_keeps_deadlock_semantics(self):
        est = self._est(reacquire_after=None)
        for t in range(1, 6):
            assert est.correct(self._outlier(float(t)), gate_k=3.0).status == "rejected_outlier"
