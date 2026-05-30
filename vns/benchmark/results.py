"""Serializable benchmark result objects."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _json_safe(value: Any) -> Any:
    if isinstance(value, float) and math.isnan(value):
        return None
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    return value


@dataclass(frozen=True)
class BenchmarkCaseResult:
    """Result for one benchmark case."""

    name: str
    tier: str
    description: str
    passed: bool
    metrics: dict[str, Any]
    thresholds: dict[str, Any] = field(default_factory=dict)
    details: dict[str, Any] = field(default_factory=dict)
    records: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return _json_safe(
            {
                "name": self.name,
                "tier": self.tier,
                "description": self.description,
                "passed": self.passed,
                "metrics": self.metrics,
                "thresholds": self.thresholds,
                "details": self.details,
                "records": self.records,
            }
        )


@dataclass(frozen=True)
class BenchmarkSuiteResult:
    """Result for a benchmark suite run."""

    name: str
    created_at: str
    cases: list[BenchmarkCaseResult]
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return all(case.passed for case in self.cases)

    @classmethod
    def create(
        cls,
        *,
        name: str,
        cases: list[BenchmarkCaseResult],
        metadata: dict[str, Any] | None = None,
    ) -> "BenchmarkSuiteResult":
        return cls(
            name=name,
            created_at=datetime.now(timezone.utc).isoformat(),
            cases=cases,
            metadata=metadata or {},
        )

    def to_dict(self) -> dict[str, Any]:
        return _json_safe(
            {
                "name": self.name,
                "created_at": self.created_at,
                "passed": self.passed,
                "metadata": self.metadata,
                "cases": [case.to_dict() for case in self.cases],
            }
        )

    def save_json(self, path: Path | str) -> Path:
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        return output_path
