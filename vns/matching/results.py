"""Shared matcher result objects."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol


@dataclass(frozen=True)
class MatchResult:
    """Normalized result returned by matcher adapters."""

    best: dict[str, Any] | None
    candidates: list[dict[str, Any]]
    status: str
    gate_radius_m: float | None = None
    skipped: bool = False
    debug: dict[str, Any] | None = None

    @classmethod
    def accepted(
        cls,
        best: dict[str, Any],
        candidates: list[dict[str, Any]] | None = None,
        gate_radius_m: float | None = None,
        debug: dict[str, Any] | None = None,
    ) -> "MatchResult":
        return cls(
            best=best,
            candidates=candidates if candidates is not None else [best],
            status="accepted",
            gate_radius_m=gate_radius_m,
            debug=debug,
        )

    @classmethod
    def held(
        cls,
        status: str,
        candidates: list[dict[str, Any]] | None = None,
        gate_radius_m: float | None = None,
        debug: dict[str, Any] | None = None,
    ) -> "MatchResult":
        return cls(
            best=None,
            candidates=candidates or [],
            status=status,
            gate_radius_m=gate_radius_m,
            debug=debug,
        )

    @classmethod
    def skipped_frame(cls, status: str) -> "MatchResult":
        return cls(best=None, candidates=[], status=status, skipped=True)


class FrameMatcherProtocol(Protocol):
    """Protocol for future frame matcher adapters."""

    def match(self, **kwargs: Any) -> MatchResult:
        """Return a normalized match result."""
        ...
