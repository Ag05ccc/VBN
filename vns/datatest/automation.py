"""Automated DataTest smoke checks.

This module orchestrates the manual validation flow used from the Atlas
DataTest tab:

1. verify raw dataset camera frames can be decoded at the requested FPS budget;
2. run low-rate, high-rate, and fusion DataTest flights with the same dataset
   and reference-map settings;
3. write one JSON report that is easy to inspect or surface from Atlas later.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

from PIL import Image

from vns.datatest.config import DataTestConfig
from vns.datatest.inspect import config_for, inspect_frame_path, inspect_payload
from vns.datatest.runner import DataTestResult, run_datatest_pipeline

RunMode = Callable[[DataTestConfig, str], DataTestResult]

DEFAULT_MODES = ("low_rate", "high_rate", "fusion")


@dataclass(frozen=True)
class CameraStreamCheck:
    dataset: str
    sequence_id: str | None
    requested_fps: float
    requested_frames: int
    checked_frames: int
    frame_budget_ms: float
    mean_decode_ms: float | None
    max_decode_ms: float | None
    missing_frames: list[int] = field(default_factory=list)
    decode_errors: list[dict[str, Any]] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        if self.checked_frames <= 0:
            return False
        if self.missing_frames or self.decode_errors:
            return False
        if self.mean_decode_ms is None:
            return False
        return self.mean_decode_ms <= self.frame_budget_ms

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "dataset": self.dataset,
            "sequence_id": self.sequence_id,
            "requested_fps": self.requested_fps,
            "requested_frames": self.requested_frames,
            "checked_frames": self.checked_frames,
            "frame_budget_ms": self.frame_budget_ms,
            "mean_decode_ms": self.mean_decode_ms,
            "max_decode_ms": self.max_decode_ms,
            "missing_frames": self.missing_frames,
            "decode_errors": self.decode_errors,
        }


@dataclass(frozen=True)
class ModeCheck:
    mode: str
    passed: bool
    run_dir: Path | None
    reference_dir: Path | None
    n_frames: int | None = None
    evaluated_frames: int | None = None
    cep50_m: float | None = None
    cep90_m: float | None = None
    held_rate: float | None = None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "passed": self.passed,
            "run_dir": None if self.run_dir is None else str(self.run_dir),
            "reference_dir": None if self.reference_dir is None else str(self.reference_dir),
            "n_frames": self.n_frames,
            "evaluated_frames": self.evaluated_frames,
            "cep50_m": self.cep50_m,
            "cep90_m": self.cep90_m,
            "held_rate": self.held_rate,
            "error": self.error,
        }


@dataclass(frozen=True)
class DataTestAutomationOptions:
    dataset: str = "uav_visloc_sample"
    sequence_id: str | None = "03"
    reference_source: str = "atlas_esri"
    zoom: int = 15
    matcher: str = "faiss"
    modes: tuple[str, ...] = DEFAULT_MODES
    max_frames: int = 30
    camera_frames: int = 30
    camera_fps: float = 4.0
    result_root: Path = Path("data/datatest")
    search_radius_m: float = 2000.0
    max_search_radius_m: float | None = 3000.0
    top_k: int = 10
    use_gate: bool = False
    gate_select: str = "rank"
    query_preprocess: bool = False
    lightglue_verify: bool = False
    include_match_debug: bool = True
    high_rate_backend: str = "lightglue"
    high_rate_match_interval: int = 5
    fusion_gate_k: float = 8.0
    low_rate_every_n: int = 5
    low_rate_uncertainty_m: float | None = None
    low_rate_run_on_loss: bool = True
    rebuild: bool = False
    report_path: Path | None = None


@dataclass(frozen=True)
class DataTestAutomationReport:
    options: DataTestAutomationOptions
    camera: CameraStreamCheck
    modes: list[ModeCheck]
    report_path: Path

    @property
    def passed(self) -> bool:
        return self.camera.passed and all(m.passed for m in self.modes)

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "dataset": self.options.dataset,
            "sequence_id": self.options.sequence_id,
            "reference_source": self.options.reference_source,
            "zoom": self.options.zoom,
            "matcher": self.options.matcher,
            "max_frames": self.options.max_frames,
            "camera": self.camera.to_dict(),
            "modes": [m.to_dict() for m in self.modes],
        }


def check_camera_stream(
    dataset: str,
    sequence_id: str | None,
    *,
    fps: float = 4.0,
    frames: int = 30,
) -> CameraStreamCheck:
    """Decode the first N raw dataset camera frames and compare with FPS budget."""
    if fps <= 0:
        raise ValueError("fps must be positive")
    if frames <= 0:
        raise ValueError("frames must be positive")

    payload = inspect_payload(dataset, sequence_id, max_points=1)
    if payload.get("error"):
        return CameraStreamCheck(
            dataset=dataset,
            sequence_id=sequence_id,
            requested_fps=float(fps),
            requested_frames=int(frames),
            checked_frames=0,
            frame_budget_ms=1000.0 / float(fps),
            mean_decode_ms=None,
            max_decode_ms=None,
            decode_errors=[{"error": str(payload["error"])}],
        )

    total = int(payload.get("n_frames") or 0)
    requested = min(int(frames), total)
    missing: list[int] = []
    errors: list[dict[str, Any]] = []
    durations: list[float] = []

    for i in range(requested):
        path = inspect_frame_path(dataset, sequence_id, i)
        if path is None:
            missing.append(i)
            continue
        started = time.perf_counter()
        try:
            with Image.open(path) as img:
                img.load()
        except Exception as exc:  # pragma: no cover - exact decoder failures vary.
            errors.append({"frame": i, "path": str(path), "error": f"{type(exc).__name__}: {exc}"})
            continue
        durations.append((time.perf_counter() - started) * 1000.0)

    return CameraStreamCheck(
        dataset=dataset,
        sequence_id=str(payload.get("sequence_id") or sequence_id) if total else sequence_id,
        requested_fps=float(fps),
        requested_frames=int(frames),
        checked_frames=len(durations),
        frame_budget_ms=1000.0 / float(fps),
        mean_decode_ms=_mean(durations),
        max_decode_ms=max(durations) if durations else None,
        missing_frames=missing,
        decode_errors=errors,
    )


def run_datatest_automation(
    options: DataTestAutomationOptions,
    *,
    run_mode: RunMode | None = None,
) -> DataTestAutomationReport:
    """Run the camera check and all requested DataTest modes, then write JSON."""
    runner = run_mode or _run_pipeline
    result_root = Path(options.result_root)
    result_root.mkdir(parents=True, exist_ok=True)

    camera = check_camera_stream(
        options.dataset,
        options.sequence_id,
        fps=options.camera_fps,
        frames=options.camera_frames,
    )

    mode_results: list[ModeCheck] = []
    for mode in options.modes:
        cfg = _config_for_mode(options, mode)
        try:
            result = runner(cfg, mode)
        except Exception as exc:
            mode_results.append(
                ModeCheck(
                    mode=mode,
                    passed=False,
                    run_dir=cfg.result_dir,
                    reference_dir=cfg.work_dir,
                    error=f"{type(exc).__name__}: {exc}",
                )
            )
            continue
        mode_results.append(
            ModeCheck(
                mode=mode,
                passed=bool(result.passed),
                run_dir=cfg.result_dir,
                reference_dir=cfg.work_dir,
                n_frames=result.n_frames,
                evaluated_frames=result.evaluated_frames,
                cep50_m=result.cep50_m,
                cep90_m=result.cep90_m,
                held_rate=result.held_rate,
            )
        )

    report_path = options.report_path or (
        result_root
        / _slugify(
            "_".join(
                [
                    "auto",
                    options.dataset,
                    str(options.sequence_id or "first"),
                    f"z{options.zoom}",
                    options.reference_source,
                    f"n{options.max_frames}",
                ]
            )
        )
        / "datatest_auto_report.json"
    )
    report = DataTestAutomationReport(options=options, camera=camera, modes=mode_results, report_path=report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
    return report


def _run_pipeline(cfg: DataTestConfig, mode: str) -> DataTestResult:
    return run_datatest_pipeline(cfg, mode)


def _config_for_mode(options: DataTestAutomationOptions, mode: str) -> DataTestConfig:
    cfg = config_for(
        options.dataset,
        options.sequence_id,
        matcher=options.matcher,
        zoom=options.zoom,
        reference_source=options.reference_source,
        use_gate=options.use_gate,
        gate_select=options.gate_select,
        search_radius_m=options.search_radius_m,
        max_search_radius_m=options.max_search_radius_m,
        top_k=options.top_k,
        lightglue_verify=options.lightglue_verify,
        include_match_debug=options.include_match_debug,
        query_preprocess=options.query_preprocess,
        high_rate_backend=options.high_rate_backend,
        high_rate_match_interval=options.high_rate_match_interval,
        fusion_gate_k=options.fusion_gate_k,
        low_rate_every_n=options.low_rate_every_n,
        low_rate_uncertainty_m=options.low_rate_uncertainty_m,
        low_rate_run_on_loss=options.low_rate_run_on_loss,
        max_frames=options.max_frames,
        rebuild=options.rebuild,
    )
    cfg.work_dir = Path(options.result_root) / _slugify(
        "_".join(
            [
                cfg.dataset,
                str(cfg.sequence_id or options.sequence_id or "first"),
                f"z{cfg.zoom}",
                cfg.reference_source,
            ]
        )
    )
    cfg.result_dir = Path(options.result_root) / _slugify(
        "_".join(
            [
                cfg.dataset,
                str(cfg.sequence_id or options.sequence_id or "first"),
                f"z{cfg.zoom}",
                mode,
                cfg.matcher,
                cfg.reference_source,
                "gate" if cfg.use_gate else "nogate",
                f"s{cfg.search_radius_m:g}",
                f"k{cfg.top_k}",
                f"n{cfg.max_frames or 'all'}",
            ]
        )
    )
    return cfg


def _mean(values: Sequence[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)


def _slugify(value: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", value.strip())
    return slug.strip("._") or "datatest"
