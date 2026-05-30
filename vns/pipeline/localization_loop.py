"""End-to-end frame matching loop for localization runs."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from vns.core.geo import haversine_m
from vns.pipeline.frame_matcher import FrameMatchOptions, FrameMatchState, match_frame

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class LocalizationLoopOptions:
    fov_deg: float
    search_radius_m: float = 500.0
    max_speed_ms: float = 80.0
    tile_aligned: bool = False
    show_lightglue_viz: bool = False
    top_k: int = 5
    progress_interval: int = 20


@dataclass
class LocalizationLoopResult:
    results: list[dict[str, Any] | None]
    skipped: int
    match_elapsed_s: float
    last_frame: Any | None
    total_frames: int
    stopped_early: bool = False

    @property
    def valid(self) -> list[dict[str, Any]]:
        return [record for record in self.results if record is not None]

    @property
    def errors(self) -> np.ndarray:
        return np.array([record["error_m"] for record in self.valid], dtype=np.float64)

    @property
    def held_count(self) -> int:
        return max(0, self.total_frames - len(self.valid) - self.skipped)


def run_localization_loop(
    *,
    trajectory: list[Any],
    camera: Any,
    mosaic: Any,
    matchers: Any,
    gate: Any | None,
    waypoints: list[tuple[float, float]],
    route_length_m: float,
    options: LocalizationLoopOptions,
    viewer: Any | None = None,
    db: Any | None = None,
    crop_meta: dict | None = None,
) -> LocalizationLoopResult:
    """Match every trajectory frame and optionally update a live viewer."""
    if not trajectory:
        return LocalizationLoopResult(
            results=[],
            skipped=0,
            match_elapsed_s=0.0,
            last_frame=None,
            total_frames=0,
        )

    results: list[dict[str, Any] | None] = []
    skipped = 0
    last_frame = None
    dist_traveled_m = 0.0
    stopped_early = False
    t_match_start = time.perf_counter()
    match_state = FrameMatchState(
        last_good_lat=waypoints[0][0],
        last_good_lon=waypoints[0][1],
    )
    frame_options = FrameMatchOptions(
        fov_deg=options.fov_deg,
        search_radius_m=options.search_radius_m,
        max_speed_ms=options.max_speed_ms,
        tile_aligned=options.tile_aligned,
        show_lightglue_viz=options.show_lightglue_viz,
        top_k=options.top_k,
    )

    for i, state in enumerate(trajectory):
        if i > 0:
            prev = trajectory[i - 1]
            dist_traveled_m += haversine_m(prev.lat, prev.lon, state.lat, state.lon)

        match_output = match_frame(
            state=state,
            frame_index=i,
            previous_state=trajectory[i - 1] if i > 0 else None,
            camera=camera,
            mosaic=mosaic,
            matchers=matchers,
            gate=gate,
            options=frame_options,
            match_state=match_state,
        )
        if match_output.skipped:
            if match_output.frame is not None:
                last_frame = match_output.frame
            skipped += 1
            results.append(None)
            continue

        frame = match_output.frame
        best = match_output.best
        matches = match_output.matches
        status = match_output.status
        error_m = match_output.error_m
        last_frame = frame
        results.append(match_output.record)

        if viewer is not None:
            elapsed_match = time.perf_counter() - t_match_start
            fps = (i + 1) / max(0.01, elapsed_match)
            keep_running = viewer.update(
                frame=frame,
                db=db,
                best=best,
                matches=matches,
                mosaic=mosaic,
                state=state,
                error_m=error_m,
                frame_idx=i,
                total_frames=len(trajectory),
                gate=gate,
                status=status,
                waypoints=waypoints,
                crop_meta=crop_meta,
                dist_traveled_m=dist_traveled_m,
                total_route_m=route_length_m,
                fps=fps,
            )
            if not keep_running:
                logger.info("User pressed 'q' - stopping early.")
                stopped_early = True
                break

        if options.progress_interval > 0 and (i + 1) % options.progress_interval == 0:
            logger.info(
                "  Matched %d / %d  (skipped=%d, held=%d)",
                i + 1,
                len(trajectory),
                skipped,
                gate._n_held if gate else 0,
            )

    if viewer is not None:
        viewer.show_final_summary(
            results=results,
            skipped=skipped,
            last_frame=last_frame,
            db=db,
            mosaic=mosaic,
            trajectory=trajectory,
            gate=gate,
            waypoints=waypoints,
        )

    return LocalizationLoopResult(
        results=results,
        skipped=skipped,
        match_elapsed_s=time.perf_counter() - t_match_start,
        last_frame=last_frame,
        total_frames=len(trajectory),
        stopped_early=stopped_early,
    )
