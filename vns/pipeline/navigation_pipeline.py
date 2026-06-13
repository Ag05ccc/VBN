"""Composition root for the three-module localization architecture.

This is the thin orchestrator the architecture asks for (see
``docs/LOCALIZATION_ARCHITECTURE.md`` "Runtime Flow"): it owns the predict/correct
loop and nothing else. It is constructed from the three swappable protocols plus
the schedule policy:

- a :class:`HighRateTrackerProtocol`   (frame-to-frame relative motion)
- a :class:`LowRateRelocalizerProtocol` (absolute map relocalization)
- a :class:`FusionEstimatorProtocol`    (owns the final navigation state)
- a :class:`LowRateScheduler`           (decides *when* the low-rate fix runs)

Each :meth:`step` does: high-rate predict every frame, then — when the scheduler
says so — a low-rate absolute correction. Fusion owns the state; the modules only
emit measurements. The result is a neutral :class:`PipelineStepResult` that a
runtime (Atlas/CLI/DataTest) can adapt into its own event type.

Design intent: ``vns/runtime/test_flight.py`` should eventually shrink to "build
the 3 modules + hand to this pipeline + adapt events to Atlas". This module is the
seed for that; it is deliberately runtime-agnostic (no Atlas/base64/sim coupling)
and fully unit-testable with fake modules, so it can be adopted incrementally
without disturbing the existing god-object loop. The clean per-frame loop in
``vns/pipeline/localization_loop.py`` remains the matcher-only legacy path.

Every module is optional so the pipeline can run partial compositions (e.g.
low-rate only, the current default behavior) while the others are wired in.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from vns.localization.fusion.measurements import (
    FusedNavigationState,
    HighRateMeasurement,
    LowRateMeasurement,
)
from vns.localization.fusion.state_estimator import FusionEstimatorProtocol
from vns.localization.high_rate.base import HighRateTrackerProtocol
from vns.localization.low_rate.base import LowRateRelocalizerProtocol
from vns.localization.scheduler import LowRateScheduler


@dataclass(frozen=True)
class PipelineStepResult:
    """Neutral result of one pipeline step, ready for a runtime to adapt.

    Holds the fused state plus the raw measurements and the scheduler reason, so
    a runtime can build its own event (Atlas, CLI, benchmark) without the
    pipeline knowing anything about those presentation layers.
    """

    frame_index: int
    timestamp_s: float
    state: FusedNavigationState
    high_rate: HighRateMeasurement | None = None
    low_rate: LowRateMeasurement | None = None
    ran_low_rate: bool = False
    schedule_reason: str = ""

    @property
    def status(self) -> str:
        return self.state.status


class NavigationPipeline:
    """Assemble the three localization modules and run the predict/correct loop."""

    def __init__(
        self,
        *,
        fusion: FusionEstimatorProtocol,
        high_rate: HighRateTrackerProtocol | None = None,
        low_rate: LowRateRelocalizerProtocol | None = None,
        scheduler: LowRateScheduler | None = None,
        gate_k: float | None = None,
    ) -> None:
        self.fusion = fusion
        self.high_rate = high_rate
        self.low_rate = low_rate
        self.scheduler = scheduler or LowRateScheduler()
        # Innovation-gate strictness handed to fusion.correct (None = off).
        self.gate_k = gate_k
        self._last_status: str | None = None
        self._frame_index = 0

    def reset(self, state: FusedNavigationState | None = None) -> None:
        """Reset fusion + tracker + scheduler for a fresh run."""
        self.fusion.reset(state)
        if self.high_rate is not None:
            self.high_rate.reset(state)
        if self.low_rate is not None:
            self.low_rate.reset()
        self.scheduler = LowRateScheduler(self.scheduler.options)
        self._last_status = None
        self._frame_index = 0

    def step(
        self,
        frame: Any,
        *,
        timestamp_s: float,
        frame_index: int | None = None,
    ) -> PipelineStepResult:
        """Run one frame: high-rate predict, then optional low-rate correct.

        ``frame`` is whatever the injected modules consume (image or pre-extracted
        grid). The pipeline never inspects it.
        """
        idx = self._frame_index if frame_index is None else int(frame_index)
        self._frame_index = idx + 1

        # 1) High-rate predict (relative motion) — coasts the state every frame.
        high_rate_meas: HighRateMeasurement | None = None
        if self.high_rate is not None:
            high_rate_meas = self.high_rate.update(
                frame, timestamp_s=timestamp_s, prior_state=self.fusion.state
            )
            self.fusion.predict(high_rate_meas)

        # 2) Low-rate correct (absolute fix) — only when the scheduler says so.
        low_rate_meas: LowRateMeasurement | None = None
        ran_low_rate = False
        reason = "coast"
        if self.low_rate is not None:
            ran_low_rate, reason = self.scheduler.should_run(
                idx, timestamp_s, self.fusion.state, self._last_status
            )
            if ran_low_rate:
                low_rate_meas = self.low_rate.localize(
                    frame, timestamp_s=timestamp_s, prior_state=self.fusion.state
                )
                self.fusion.correct(low_rate_meas, gate_k=self.gate_k)
                self.scheduler.mark_ran(idx, timestamp_s)

        state = self.fusion.state
        self._last_status = state.status
        return PipelineStepResult(
            frame_index=idx,
            timestamp_s=timestamp_s,
            state=state,
            high_rate=high_rate_meas,
            low_rate=low_rate_meas,
            ran_low_rate=ran_low_rate,
            schedule_reason=reason,
        )

    def step_with_measurements(
        self,
        *,
        timestamp_s: float,
        high_rate: HighRateMeasurement | None = None,
        low_rate: LowRateMeasurement | None = None,
        ran_low_rate: bool = False,
        schedule_reason: str = "",
        frame_index: int | None = None,
    ) -> PipelineStepResult:
        """Run the fusion bookkeeping from *pre-computed* measurements.

        This is the seam a runtime adopts when it must produce the measurements
        itself (e.g. ``test_flight`` drives the absolute fix through the procedural
        ``match_frame`` so it can also build the Atlas debug payload, which the
        ``LowRateRelocalizerProtocol`` does not carry). The pipeline still owns the
        predict-then-(optionally)-correct order and the fused state, so it is the
        single composition root for the fusion state machine even though the
        modules were invoked outside it.

        - ``high_rate`` (when given) drives ``fusion.predict`` — the per-frame
          coast/dead-reckon step.
        - ``low_rate`` drives ``fusion.correct`` only when ``ran_low_rate`` — the
          scheduler decision is made by the caller and passed in, so the caller's
          own gating (margin gate, uncertainty fallback) stays authoritative.
        """
        idx = self._frame_index if frame_index is None else int(frame_index)
        self._frame_index = idx + 1

        if high_rate is not None:
            self.fusion.predict(high_rate)
        if ran_low_rate and low_rate is not None:
            self.fusion.correct(low_rate, gate_k=self.gate_k)

        state = self.fusion.state
        self._last_status = state.status
        return PipelineStepResult(
            frame_index=idx,
            timestamp_s=timestamp_s,
            state=state,
            high_rate=high_rate,
            low_rate=low_rate,
            ran_low_rate=ran_low_rate,
            schedule_reason=schedule_reason,
        )


__all__ = ["NavigationPipeline", "PipelineStepResult"]
