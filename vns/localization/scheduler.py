"""Low-rate relocalization scheduler.

Gates the expensive FAISS + LightGlue relocalizer behind a pure, side-effect-free
``should_run`` policy: a fixed every-N cadence plus on-demand triggers (at start,
when the track is lost/rejected, when the fused uncertainty grows past a threshold).
Between runs the fusion layer coasts on dead-reckoning. ``every_n_frames=1``
reproduces every-frame behaviour, so the scheduler is a pure opt-in layer.

``should_run`` is deterministic and has NO side effects (no torch/IO) so it is
trivially unit-testable; call ``mark_ran`` after an actual relocalization.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

_LOSS_MARKERS = ("held", "lost", "rejected")


@dataclass(frozen=True)
class LowRateScheduleOptions:
    every_n_frames: int = 1
    run_at_start: bool = True
    run_on_loss: bool = True
    uncertainty_trigger_m: float | None = None  # run when fused sigma >= this


class LowRateScheduler:
    """Decide when the expensive low-rate relocalizer should run."""

    def __init__(self, options: LowRateScheduleOptions | None = None) -> None:
        self.options = options or LowRateScheduleOptions()
        self._last_run_frame: int | None = None

    @property
    def last_run_frame(self) -> int | None:
        return self._last_run_frame

    def should_run(
        self,
        frame_index: int,
        t_sec: float = 0.0,
        fused_state: Any | None = None,
        last_status: str | None = None,
    ) -> tuple[bool, str]:
        opt = self.options
        # Bootstrap: always run the first frame so fusion has an initial fix.
        if self._last_run_frame is None:
            return True, "start" if opt.run_at_start else "periodic"
        # Track lost / last fix rejected -> relocalize immediately (overrides cadence).
        if opt.run_on_loss and last_status and any(m in str(last_status) for m in _LOSS_MARKERS):
            return True, "track_lost"
        # Fused uncertainty grew too large -> get a fresh fix.
        if opt.uncertainty_trigger_m is not None and fused_state is not None:
            sigma = getattr(fused_state, "uncertainty_m", None)
            if sigma is not None and sigma >= opt.uncertainty_trigger_m:
                return True, "uncertainty"
        # Periodic cadence.
        if (frame_index - self._last_run_frame) >= max(1, opt.every_n_frames):
            return True, "periodic"
        return False, "coast"

    def mark_ran(self, frame_index: int, t_sec: float = 0.0) -> None:
        self._last_run_frame = frame_index
