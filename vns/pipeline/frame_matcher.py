"""Per-frame rendering and matcher dispatch for localization runs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable

import numpy as np

from vns.core.geo import haversine_m
from vns.matching.results import MatchResult
from vns.pipeline.matcher_factory import MatcherBundle

if TYPE_CHECKING:
    from vns.simulation.frame_source import FrameSource


@dataclass(frozen=True)
class FrameMatchOptions:
    fov_deg: float
    search_radius_m: float = 500.0
    max_search_radius_m: float | None = None
    max_speed_ms: float = 80.0
    tile_aligned: bool = False
    show_lightglue_viz: bool = False
    show_lightglue_viz_every_n: int = 1
    show_lightglue_viz_wait_ms: int = 50
    top_k: int = 5


@dataclass
class FrameMatchState:
    last_good_lat: float
    last_good_lon: float
    last_good_t_sec: float = 0.0


@dataclass
class FrameMatchOutput:
    frame: Any | None
    best: dict | None
    matches: list[dict]
    status: str
    gate_radius_m: float | None
    error_m: float | None
    record: dict | None
    debug: dict[str, Any] | None = None
    skipped: bool = False


MatcherHandler = Callable[..., MatchResult]


def match_frame(
    *,
    state: Any,
    frame_index: int,
    previous_state: Any | None,
    camera: Any,
    mosaic: Any,
    matchers: MatcherBundle,
    gate: Any | None,
    options: FrameMatchOptions,
    match_state: FrameMatchState,
    frame_source: "FrameSource | None" = None,
) -> FrameMatchOutput:
    """Render one UAV frame and dispatch it to the configured matcher.

    When ``frame_source`` is ``None`` (the default) the frame is produced by the
    existing ``CameraModel`` render path and behavior is byte-identical to the
    pre-seam pipeline. When a ``FrameSource`` is supplied, the per-pose frame is
    delegated to it instead (STEP-0 runtime-wiring seam); the matcher dispatch
    and event schema are unchanged regardless of which path produced the frame.
    """
    frame = _render_frame(camera, mosaic, state, options.tile_aligned, frame_source)
    if frame is None:
        return FrameMatchOutput(
            frame=None,
            best=None,
            matches=[],
            status="skipped_frame",
            gate_radius_m=None,
            error_m=None,
            record=None,
            skipped=True,
        )

    result = _dispatch_matcher(
        frame=frame,
        frame_index=frame_index,
        state=state,
        previous_state=previous_state,
        camera=camera,
        mosaic=mosaic,
        matchers=matchers,
        gate=gate,
        options=options,
        match_state=match_state,
    )

    return _with_record(_output_from_result(result, frame), frame, state)


def _dispatch_matcher(
    *,
    frame: Any,
    frame_index: int,
    state: Any,
    previous_state: Any | None,
    camera: Any,
    mosaic: Any,
    matchers: MatcherBundle,
    gate: Any | None,
    options: FrameMatchOptions,
    match_state: FrameMatchState,
) -> MatchResult:
    handler = _MATCHER_HANDLERS.get(matchers.mode)
    if handler is None:
        raise ValueError(f"Unknown matcher mode: {matchers.mode}")
    return handler(
        frame=frame,
        frame_index=frame_index,
        state=state,
        previous_state=previous_state,
        camera=camera,
        mosaic=mosaic,
        matchers=matchers,
        gate=gate,
        options=options,
        match_state=match_state,
    )


def _render_frame(
    camera: Any,
    mosaic: Any,
    state: Any,
    tile_aligned: bool,
    frame_source: "FrameSource | None" = None,
) -> Any | None:
    if frame_source is not None:
        # STEP-0 seam: delegate frame production to the external source, keyed by
        # the pose. The pose is the canonical NavigationState boundary message.
        from vns.communication.messages import NavigationState

        pose = NavigationState.from_sim_state(state)
        return frame_source.get_frame(pose)
    if tile_aligned:
        return camera.render_tile_aligned(mosaic, state.lat, state.lon)
    return camera.render(
        mosaic,
        state.lat,
        state.lon,
        state.alt_m,
        state.heading_deg,
        state.pitch_deg,
        state.roll_deg,
    )


def _match_template(
    *,
    frame: Any,
    camera: Any,
    mosaic: Any,
    state: Any,
    matchers: MatcherBundle,
    gate: Any | None,
    options: FrameMatchOptions,
    **_: Any,
) -> MatchResult:
    raw_crop = camera.render_raw(
        mosaic,
        state.lat,
        state.lon,
        state.alt_m,
        state.heading_deg,
    )
    if raw_crop is None:
        return MatchResult.skipped_frame("skipped_raw_crop")

    ref_lat = gate.position[0] if (gate and gate.position) else state.lat
    ref_lon = gate.position[1] if (gate and gate.position) else state.lon
    result = matchers.template_matcher.match(
        raw_crop,
        alt_m=state.alt_m,
        fov_deg=options.fov_deg,
        ref_lat=ref_lat,
        ref_lon=ref_lon,
        raw=True,
    )
    if result is None:
        return MatchResult.held("held_no_match", gate_radius_m=_search_radius(options))
    return MatchResult.accepted(result, gate_radius_m=_search_radius(options))


def _match_lightglue(
    *,
    frame: Any,
    frame_index: int,
    mosaic: Any,
    state: Any,
    previous_state: Any | None,
    matchers: MatcherBundle,
    options: FrameMatchOptions,
    match_state: FrameMatchState,
    **_: Any,
) -> MatchResult:
    frame_arr = np.array(frame)
    elapsed_since_good_s = _elapsed_since_last_good(match_state, state)
    search_radius_m = _dynamic_search_radius(options, elapsed_since_good_s)
    debug = {
        "type": "lightglue",
        "search_radius_m": search_radius_m,
        "search_center_lat": match_state.last_good_lat,
        "search_center_lon": match_state.last_good_lon,
        "elapsed_since_last_good_s": elapsed_since_good_s,
    }
    result = matchers.lightglue_matcher.match(
        frame_arr,
        ref_lat=match_state.last_good_lat,
        ref_lon=match_state.last_good_lon,
        alt_m=state.alt_m,
        fov_deg=options.fov_deg,
        heading_deg=state.heading_deg,
        search_radius_m=search_radius_m,
    )
    gate_radius = search_radius_m
    if result is None:
        return MatchResult.held("held_no_match", gate_radius_m=gate_radius, debug=debug)

    if _should_show_lightglue_viz(options, frame_index):
        _show_lightglue_viz(
            frame_arr,
            mosaic,
            result,
            wait_ms=options.show_lightglue_viz_wait_ms,
        )

    jump_m = haversine_m(
        match_state.last_good_lat,
        match_state.last_good_lon,
        result["lat_center"],
        result["lon_center"],
    )
    max_jump = _max_jump_m(options, elapsed_since_good_s)
    if jump_m < max_jump:
        match_state.last_good_lat = result["lat_center"]
        match_state.last_good_lon = result["lon_center"]
        match_state.last_good_t_sec = float(state.t_sec)
        return MatchResult.accepted(result, gate_radius_m=gate_radius, debug=debug)

    return MatchResult.held(f"held_jump_{jump_m:.0f}m", [result], gate_radius, debug=debug)


def _match_patch(
    *,
    frame: Any,
    state: Any,
    matchers: MatcherBundle,
    gate: Any | None,
    options: FrameMatchOptions,
    **_: Any,
) -> MatchResult:
    query_patches = matchers.patch_extractor.extract_patches(frame)
    ref_lat = gate.position[0] if (gate and gate.position) else state.lat
    ref_lon = gate.position[1] if (gate and gate.position) else state.lon
    result = matchers.patch_matcher.match(
        query_patches,
        alt_m=state.alt_m,
        fov_deg=options.fov_deg,
        ref_lat=ref_lat,
        ref_lon=ref_lon,
    )
    if result is None:
        return MatchResult.held("held_no_match", gate_radius_m=_search_radius(options))
    return MatchResult.accepted(result, gate_radius_m=_search_radius(options))


def _match_faiss(
    *,
    frame: Any,
    state: Any,
    matchers: MatcherBundle,
    gate: Any | None,
    options: FrameMatchOptions,
    **_: Any,
) -> MatchResult:
    """Single FAISS path: drive the relocalizer's localize() (retrieval + optional
    verify) and adapt its LowRateMeasurement back into the runtime MatchResult the
    GUI + benchmark consume.

    Because the relocalizer holds the SAME faiss_idx + extractor (and the SAME
    verifier), the raw top-K and the verified/refined winner are identical to the
    previous inline path — this is a pure path-unification, not a behavior change.
    Raw FAISS top-K stay as MatchResult.candidates (coarse retrieval markers); the
    verified winner becomes 'best' (sub-tile lat/lon). The no-verifier path keeps
    the spatial gate selecting from the raw top-K, unchanged.
    """
    from vns.localization.fusion.measurements import FusedNavigationState

    relocalizer = matchers.relocalizer
    if relocalizer is None:
        # Lazy fallback (e.g. unit tests that build a bundle without a relocalizer).
        # Go through the same registry seam the factory uses so there is one place
        # that decides which low-rate backend is constructed.
        from vns.localization.low_rate.registry import build_low_rate_relocalizer

        relocalizer = build_low_rate_relocalizer(
            extractor=matchers.extractor,
            index=matchers.faiss_idx,
            verifier=matchers.verifier,
        )
    relocalizer.top_k = options.top_k  # runtime retrieval depth
    query_frame = frame
    if matchers.query_preprocessor is not None:
        query_frame = matchers.query_preprocessor(frame, state)

    prior_state = FusedNavigationState(
        timestamp_s=float(state.t_sec),
        alt_m=float(state.alt_m),
        heading_deg=float(state.heading_deg),
    )
    measurement = relocalizer.localize(
        query_frame,
        timestamp_s=float(state.t_sec),
        prior_state=prior_state,
    )
    details = measurement.debug.details if measurement.debug is not None else {}
    raw_matches = list(details.get("retrieval_matches", []))
    gate_radius = gate.gate_radius_m(state.t_sec) if gate is not None else None
    preprocess_debug = getattr(matchers.query_preprocessor, "last_debug", None)
    retrieval_debug = _retrieval_debug(raw_matches, state, matchers)

    if matchers.verifier is not None:
        # Verify path: the relocalizer ran the LightGlue verifier. Mirror the old
        # MatchResult shape exactly (debug.type == 'faiss_verify' + verification).
        debug = {
            "type": "faiss_verify",
            "verifier": getattr(matchers.verifier, "name", "verifier"),
            "verification": details.get("verification_debug") or {},
        }
        if preprocess_debug:
            debug["query_preprocess"] = preprocess_debug
        if retrieval_debug:
            debug["retrieval"] = retrieval_debug
        if not measurement.accepted or measurement.best is None:
            return MatchResult.held(
                measurement.status or "held_verifier", raw_matches, gate_radius, debug=debug
            )
        refined = _refined_match_from_candidate(measurement.best)
        return MatchResult.accepted(refined, raw_matches, gate_radius, debug=debug)

    # No-verifier path: spatial gate selects 'best' from the raw FAISS top-K.
    debug = {"type": "faiss"}
    if preprocess_debug:
        debug["query_preprocess"] = preprocess_debug
    if retrieval_debug:
        debug["retrieval"] = retrieval_debug
    if gate is not None:
        best, _, status = gate.filter(raw_matches, t_sec=state.t_sec)
    else:
        best = raw_matches[0] if raw_matches else None
        status = "accepted" if best is not None else "held_no_match"

    if best is None:
        return MatchResult.held(status, raw_matches, gate_radius, debug=debug)
    return MatchResult.accepted(best, raw_matches, gate_radius, debug=debug)


def _retrieval_debug(raw_matches: list[dict], state: Any, matchers: MatcherBundle) -> dict[str, Any]:
    if not raw_matches:
        return {"top_k": 0}
    out: dict[str, Any] = {"top_k": len(raw_matches)}

    candidate_errors: list[float] = []
    best_i = -1
    best_err = float("inf")
    for i, match in enumerate(raw_matches):
        err = haversine_m(state.lat, state.lon, match["lat_center"], match["lon_center"])
        candidate_errors.append(float(err))
        if err < best_err:
            best_err = float(err)
            best_i = i
    out["top1_error_m"] = candidate_errors[0]
    out["topk_best_error_m"] = best_err
    out["topk_best_rank"] = int(raw_matches[best_i].get("rank", best_i)) if best_i >= 0 else None
    out["topk_best_tile_id"] = raw_matches[best_i].get("tile_id") if best_i >= 0 else None

    faiss_idx = getattr(matchers, "faiss_idx", None)
    tile_ids = getattr(faiss_idx, "_tile_ids", None)
    lats = getattr(faiss_idx, "_lat_centers", None)
    lons = getattr(faiss_idx, "_lon_centers", None)
    if tile_ids is None or lats is None or lons is None or len(tile_ids) == 0:
        return out

    nearest_idx = 0
    nearest_err = float("inf")
    for i, (lat, lon) in enumerate(zip(lats, lons)):
        err = haversine_m(state.lat, state.lon, float(lat), float(lon))
        if err < nearest_err:
            nearest_err = float(err)
            nearest_idx = i

    nearest_tile_id = int(tile_ids[nearest_idx])
    nearest_rank = None
    for i, match in enumerate(raw_matches):
        if int(match.get("tile_id", -1)) == nearest_tile_id:
            nearest_rank = int(match.get("rank", i))
            break

    out["gt_nearest_tile_id"] = nearest_tile_id
    out["gt_nearest_error_m"] = nearest_err
    out["gt_nearest_rank"] = nearest_rank
    out["gt_nearest_in_topk"] = nearest_rank is not None
    out["gt_nearest_top1"] = nearest_rank == 0
    return out


def _refined_match_from_candidate(candidate: Any) -> dict:
    """Rebuild a match-dict 'best' from a verified candidate for the runtime/GUI.

    Prefers the full geometric match dict the verifier stashed (it carries the
    refined lat/lon, keypoints, and crop bounds). Falls back to a minimal dict.
    """
    raw = dict(candidate.debug or {})
    match = raw.get("lightglue_match")
    if isinstance(match, dict):
        match = dict(match)
    else:
        match = {
            "lat_center": candidate.lat,
            "lon_center": candidate.lon,
            "score": float(raw.get("score", 0.0)),
            "distance": 1.0 - float(raw.get("score", 0.0)),
            "n_matches": int(raw.get("n_matches", 0)),
            "n_inliers": int(raw.get("n_inliers", 0)),
        }
    match["lat_center"] = float(candidate.lat)
    match["lon_center"] = float(candidate.lon)
    if candidate.uncertainty_m is not None:
        match["uncertainty_m"] = float(candidate.uncertainty_m)
    match.setdefault("distance", 1.0 - float(match.get("score", 0.0)))
    if candidate.source_id is not None:
        match["tile_id"] = candidate.source_id
    else:
        match.setdefault("tile_id", -1)
    match.setdefault("rank", 0)
    return match


def _output_from_result(result: MatchResult, frame: Any) -> FrameMatchOutput:
    return FrameMatchOutput(
        frame=frame,
        best=result.best,
        matches=result.candidates,
        status=result.status,
        gate_radius_m=result.gate_radius_m,
        error_m=None,
        record=None,
        debug=result.debug,
        skipped=result.skipped,
    )


def _with_record(output: FrameMatchOutput, frame: Any, state: Any) -> FrameMatchOutput:
    if output.best is None:
        output.frame = frame
        return output

    best = output.best
    error_m = haversine_m(
        state.lat,
        state.lon,
        best["lat_center"],
        best["lon_center"],
    )
    output.error_m = error_m
    output.record = {
        "t_sec": state.t_sec,
        "true_lat": state.lat,
        "true_lon": state.lon,
        "est_lat": best["lat_center"],
        "est_lon": best["lon_center"],
        "error_m": error_m,
        "distance": best["distance"],
        "rank1_id": best["tile_id"],
        "alt_m": state.alt_m,
        "heading": state.heading_deg,
        "pitch": state.pitch_deg,
        "roll": state.roll_deg,
        "gate_radius": output.gate_radius_m,
        "status": output.status,
        "top5_ids": [m["tile_id"] for m in output.matches],
        "top5_lats": [m["lat_center"] for m in output.matches],
        "top5_lons": [m["lon_center"] for m in output.matches],
        "top5_dists": [m["distance"] for m in output.matches],
    }
    return output


def _search_radius(options: FrameMatchOptions) -> float | None:
    return options.search_radius_m if options.search_radius_m > 0 else None


def _elapsed_since_last_good(match_state: FrameMatchState, state: Any) -> float:
    return max(0.0, float(state.t_sec) - float(match_state.last_good_t_sec))


def _max_jump_m(options: FrameMatchOptions, elapsed_since_good_s: float) -> float:
    return options.max_speed_ms * elapsed_since_good_s * 2.0 + 500.0


def _dynamic_search_radius(options: FrameMatchOptions, elapsed_since_good_s: float) -> float | None:
    base = _search_radius(options)
    if base is None:
        return None

    max_radius = options.max_search_radius_m
    if max_radius is None or max_radius <= 0:
        max_radius = base
    max_radius = max(base, float(max_radius))
    if elapsed_since_good_s <= 0.0 or max_radius <= base:
        return base

    step_m = 250.0
    growth_m = options.max_speed_ms * elapsed_since_good_s
    stepped_growth_m = np.ceil(growth_m / step_m) * step_m
    return min(max_radius, base + stepped_growth_m)


def _should_show_lightglue_viz(options: FrameMatchOptions, frame_index: int) -> bool:
    if not options.show_lightglue_viz:
        return False
    every_n = max(1, options.show_lightglue_viz_every_n)
    return frame_index % every_n == 0


_LIGHTGLUE_WINDOW_NAME = "SuperPoint Matches"
_LIGHTGLUE_WINDOW_READY = False


def _show_lightglue_viz(
    frame_arr: np.ndarray,
    mosaic: Any,
    result: dict,
    *,
    wait_ms: int = 50,
) -> None:
    import cv2
    from vns.matching.lightglue_matcher import LightGlueMatcher
    global _LIGHTGLUE_WINDOW_READY

    origin = result.get("mosaic_crop_origin", (0, 0))
    crop_sz = result.get("mosaic_crop_size", (256, 256))
    mosaic_crop = mosaic.image[
        origin[1]:origin[1] + crop_sz[1],
        origin[0]:origin[0] + crop_sz[0],
    ]
    match_viz = LightGlueMatcher.draw_matches(frame_arr, mosaic_crop, result)
    mh, mw = match_viz.shape[:2]
    scale = max(1, 800 // mh)
    if scale > 1:
        match_viz = cv2.resize(
            match_viz,
            (mw * scale, mh * scale),
            interpolation=cv2.INTER_NEAREST,
        )
    if not _LIGHTGLUE_WINDOW_READY:
        try:
            cv2.startWindowThread()
        except cv2.error:
            pass
        cv2.namedWindow(_LIGHTGLUE_WINDOW_NAME, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(
            _LIGHTGLUE_WINDOW_NAME,
            min(1400, match_viz.shape[1]),
            min(700, match_viz.shape[0]),
        )
        _LIGHTGLUE_WINDOW_READY = True
    cv2.imshow(_LIGHTGLUE_WINDOW_NAME, match_viz)
    cv2.waitKey(max(1, int(wait_ms)))


_MATCHER_HANDLERS: dict[str, MatcherHandler] = {
    "template": _match_template,
    "lightglue": _match_lightglue,
    "patch": _match_patch,
    "faiss": _match_faiss,
}
