"""Position-quality gate for autopilot ``GPS_INPUT`` injection (Faz 4 / M8).

This module decides whether a VNS estimate is *safe to inject into a real
autopilot* as a usable GPS fix. It is the missing safety policy flagged in both
roadmaps: today :meth:`AutopilotAdapter.send` would transmit on every frame that
carries any ``estimated_position``, and ``status_to_fix_type`` even maps a
``held`` status to a 3D fix. Driving a real autopilot that way is unsafe.

The gate is intentionally a *pure, dependency-free* policy function so it can be
unit-tested in isolation and reused by any egress path. :mod:`autopilot_adapter`
consults it before transmitting; an estimate that fails the gate is **not sent**
(no-send), which is strictly safer than sending a packet whose ``fix_type`` the
autopilot might trust.

Policy (all must hold for an estimate to be injectable):

* ``status`` is one of :attr:`InjectionGateConfig.eligible_statuses`
  (default ``accepted`` / ``corrected``). ``held`` / ``coast_predicted`` /
  ``rejected_outlier`` / ``lost`` / unknown are NOT injectable.
* a finite horizontal uncertainty is available, and it is
  ``<= max_horizontal_uncertainty_m``.

The threshold default is conservative: injection should use *better* fixes than
the false-lock threshold (200 m). Operators should tune it per mission.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field


# Statuses that represent a freshly committed absolute fix usable as GPS.
DEFAULT_ELIGIBLE_STATUSES = frozenset({"accepted", "corrected"})

# Conservative default: do not inject a fix whose horizontal uncertainty exceeds
# this (metres). Tunable per mission; injection should beat the 200 m false-lock
# band by a wide margin.
DEFAULT_MAX_HORIZONTAL_UNCERTAINTY_M = 50.0


@dataclass(frozen=True)
class InjectionGateConfig:
    """Configuration for the autopilot injection quality gate."""

    enabled: bool = True
    max_horizontal_uncertainty_m: float = DEFAULT_MAX_HORIZONTAL_UNCERTAINTY_M
    eligible_statuses: frozenset[str] = field(default_factory=lambda: DEFAULT_ELIGIBLE_STATUSES)
    # When True, an estimate with NO finite uncertainty value is rejected
    # (fail-closed). When False, a missing uncertainty is allowed through (only
    # the status check applies). Default fail-closed for safety.
    require_uncertainty: bool = True


@dataclass(frozen=True)
class InjectionDecision:
    """Result of evaluating the injection gate."""

    eligible: bool
    reason: str


def _finite_or_none(value: float | None) -> float | None:
    if value is None:
        return None
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def evaluate_injection(
    *,
    status: str | None,
    horizontal_uncertainty_m: float | None,
    config: InjectionGateConfig | None = None,
) -> InjectionDecision:
    """Decide whether an estimate may be injected as a usable GPS fix.

    Parameters
    ----------
    status:
        The localizer/fusion status string (e.g. ``"accepted"``, ``"held"``,
        ``"coast_predicted"``, ``"rejected_outlier"``, ``"lost"``).
    horizontal_uncertainty_m:
        Best available horizontal uncertainty in metres. Callers typically pass
        the command ``error_m`` and fall back to the fused state
        ``uncertainty_m`` (see :func:`horizontal_uncertainty`).
    config:
        Gate configuration. Defaults to a conservative :class:`InjectionGateConfig`.

    Returns
    -------
    InjectionDecision
        ``eligible`` and a human-readable ``reason`` (useful for logging /
        Atlas surfacing and for explaining no-sends).
    """
    cfg = config or InjectionGateConfig()

    if not cfg.enabled:
        return InjectionDecision(True, "gate_disabled")

    if status not in cfg.eligible_statuses:
        return InjectionDecision(
            False, f"status_not_eligible:{status!r}"
        )

    unc = _finite_or_none(horizontal_uncertainty_m)
    if unc is None:
        if cfg.require_uncertainty:
            return InjectionDecision(False, "no_finite_uncertainty")
        return InjectionDecision(True, "eligible_no_uncertainty_check")

    if unc < 0.0:
        return InjectionDecision(False, "negative_uncertainty")

    if unc > cfg.max_horizontal_uncertainty_m:
        return InjectionDecision(
            False,
            f"uncertainty_above_threshold:{unc:.1f}>{cfg.max_horizontal_uncertainty_m:.1f}",
        )

    return InjectionDecision(True, "eligible")


def horizontal_uncertainty(
    error_m: float | None,
    fused_uncertainty_m: float | None,
) -> float | None:
    """Pick the best available horizontal uncertainty (command first, then fused).

    Mirrors :func:`build_gps_input`'s accuracy resolution so the gate scores the
    same number that ends up in the packet's ``horiz_accuracy``.
    """
    e = _finite_or_none(error_m)
    if e is not None:
        return e
    return _finite_or_none(fused_uncertainty_m)


__all__ = [
    "DEFAULT_ELIGIBLE_STATUSES",
    "DEFAULT_MAX_HORIZONTAL_UNCERTAINTY_M",
    "InjectionGateConfig",
    "InjectionDecision",
    "evaluate_injection",
    "horizontal_uncertainty",
]
