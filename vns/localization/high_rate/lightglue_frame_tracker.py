"""LightGlue frame-to-frame relative-motion tracker (high-rate, alternative backend).

Why this exists
---------------
The default high-rate backend (:class:`~vns.localization.high_rate.visual_frame_tracker.VisualFrameTracker`)
correlates DINOv3 *patch grids* between consecutive frames. That resolves motion
only to ~one-patch granularity (a 16x16 grid over a 224 px frame -> ~14 px/patch),
so the integrated displacement carries a coarse, quantized scale bias (the
"integrated-drift-magnitude" issue seen in route-replay).

This backend instead matches **SuperPoint keypoints with LightGlue** between two
camera frames and estimates a *sub-pixel* 2D similarity transform (translation +
in-plane rotation) by RANSAC. Sub-pixel keypoint displacement -> finer metric
displacement than an integer patch shift.

Parametric ``match_interval``
-----------------------------
SuperPoint+LightGlue is expensive, and between two *consecutive* frames the
camera barely moves (tiny baseline -> tiny, noisy displacement). So instead of
matching every consecutive pair we match frames that are ``match_interval``
apart (e.g. 5 or 10). The reported delta then covers that whole interval.

On the *in-between* frames (where no match is run this call) the tracker returns
a constant-velocity EXTRAPOLATED delta, propagated from the last matched
velocity via :func:`~vns.localization.high_rate.motion_model.propagate_constant_velocity`,
tagged with a *lower* confidence so fusion keeps coasting smoothly rather than
stalling. ``match_interval=1`` matches every consecutive pair (no extrapolation).

Frame / sign conventions (must match VisualFrameTracker)
--------------------------------------------------------
``CameraModel.render`` emits a **north-up** BEV (it rotates the crop by
``-heading``), so the image axes are already world-aligned and the tracker is
driven with heading=0 (its image->NED rotation is then identity). The ground
texture displacement in pixels between prev and cur frames maps to NED exactly
as in :class:`VisualFrameTracker`:

* image +col (texture moves right) -> camera moved **west** -> ``east = -dx_px * gsd``
* image +row (texture moves down)  -> camera moved toward grid-**north** -> ``north = +dy_px * gsd``

Here ``gsd`` is metres-per-IMAGE-pixel (not per patch); the displacement is
already in image pixels, so we multiply directly. In-plane rotation of the
similarity transform is reported as ``delta_heading_deg``.

The output is a frozen :class:`HighRateMeasurement` and the class satisfies
:class:`~vns.localization.high_rate.base.HighRateTrackerProtocol` (``name`` /
``reset`` / ``update``), so it can feed ``fusion.predict`` directly — exactly
like the patch backend.

Heavy deps (torch + lightglue) are imported lazily inside the constructor, and
guarded the same way the low-rate :mod:`vns.matching.lightglue_matcher` guards
them; a clear ``ImportError`` is raised if the ``lightglue`` package is missing.
"""

from __future__ import annotations

import logging
import math
from collections import deque
from typing import Any

import numpy as np

from vns.localization.fusion.measurements import (
    Covariance,
    FusedNavigationState,
    HighRateMeasurement,
    LocalizerDebugInfo,
)
from vns.localization.high_rate.motion_model import propagate_constant_velocity

logger = logging.getLogger(__name__)

# Starting constants — calibrate later against real flight/sim error.
DEFAULT_GSD_M = 1.0
DEFAULT_MAX_KEYPOINTS = 1024
# Minimum matched (inlier) keypoints to trust the estimated transform.
DEFAULT_MIN_INLIERS = 8
# Confidence floor below which a matched frame is reported but not accepted.
DEFAULT_MIN_CONFIDENCE = 0.1
# Multiplier applied to a matched frame's confidence when the value is instead
# produced by constant-velocity EXTRAPOLATION on an in-between frame, so fusion
# trusts a coasted prediction less than a real measurement.
DEFAULT_EXTRAPOLATION_CONFIDENCE = 0.3
# Isotropic position-noise scale (m) at unit confidence, before the
# 1/confidence inflation. Mirrors VisualFrameTracker so fusion sees comparable
# covariance magnitudes regardless of backend.
BASE_POSITION_SIGMA_M = 2.0
BASE_HEADING_SIGMA_DEG = 1.0
MAX_CONFIDENCE_INFLATION = 1.0e4


class LightGlueFrameTracker:
    """Estimate frame-to-frame NED motion from SuperPoint+LightGlue matches.

    Parameters
    ----------
    match_interval
        Match ``frame[-match_interval]`` against the current frame and report a
        delta covering that interval. In-between frames return a
        constant-velocity extrapolation (lower confidence). ``1`` matches every
        consecutive pair. Must be ``>= 1``.
    gsd_m
        Ground sample distance (metres per IMAGE pixel) used to convert a
        pixel displacement to metres. Falls back to :data:`DEFAULT_GSD_M`.
    superpoint, lightglue
        Pre-built SuperPoint / LightGlue model objects (e.g. reused from an
        already-loaded :class:`~vns.matching.lightglue_matcher.LightGlueMatcher`
        via ``.superpoint`` / ``.lightglue``). Left ``None`` -> built lazily on
        first use with ``max_keypoints`` keypoints on the auto-selected device.
    device
        ``"auto"`` (cuda if available else cpu), ``"cuda"`` or ``"cpu"``.
    max_keypoints, min_inliers, min_confidence
        SuperPoint cap, RANSAC inlier floor and acceptance floor.
    """

    name = "lightglue_frame_tracker"

    def __init__(
        self,
        *,
        match_interval: int = 5,
        gsd_m: float = DEFAULT_GSD_M,
        superpoint: Any | None = None,
        lightglue: Any | None = None,
        device: str = "auto",
        max_keypoints: int = DEFAULT_MAX_KEYPOINTS,
        min_inliers: int = DEFAULT_MIN_INLIERS,
        min_confidence: float = DEFAULT_MIN_CONFIDENCE,
        extrapolation_confidence: float = DEFAULT_EXTRAPOLATION_CONFIDENCE,
    ) -> None:
        self.match_interval = max(1, int(match_interval))
        self.gsd_m = float(gsd_m)
        self.max_keypoints = int(max_keypoints)
        self.min_inliers = int(min_inliers)
        self.min_confidence = float(min_confidence)
        self.extrapolation_confidence = float(extrapolation_confidence)

        self._device = device
        self.superpoint = superpoint
        self.lightglue = lightglue
        # True when both models were supplied -> never build a default.
        self._models_provided = superpoint is not None and lightglue is not None

        # Ring buffer of recent (gray_frame, timestamp) deep enough to reach
        # ``match_interval`` frames back (+1 for the current frame).
        self._frames: deque[tuple[np.ndarray, float]] = deque(maxlen=self.match_interval + 1)
        self._frames_since_match = 0
        self._heading_deg: float | None = None
        # Last accepted matched velocity (m/s NED) + heading rate (deg/s), used to
        # extrapolate the in-between frames with a constant-velocity model.
        self._last_velocity: tuple[float, float, float] | None = None  # (vn, ve, vheading)
        # Timestamp of the previously emitted frame, so an in-between extrapolation
        # is a per-frame INCREMENT (motion since the last frame), not a re-counted
        # gap-from-ref. Without this, summing extrapolations over a window would
        # multiply the motion by the interval length.
        self._prev_frame_ts: float | None = None
        # Sum of deltas already emitted since the last MATCH (N, E, heading). At a
        # match the full interval motion is known, so the match frame emits only
        # the RESIDUAL (interval_motion - already_emitted), making the cumulative
        # position track the matched interval exactly while the in-between frames
        # still coast smoothly. Reset to zero each match.
        self._emitted_since_match: tuple[float, float, float] = (0.0, 0.0, 0.0)

    # ------------------------------------------------------------------
    # Protocol surface
    # ------------------------------------------------------------------

    def reset(self, state: FusedNavigationState | None = None) -> None:
        """Drop frame history, optionally seeding heading from a fused state."""
        self._frames.clear()
        self._frames_since_match = 0
        self._last_velocity = None
        self._prev_frame_ts = None
        self._emitted_since_match = (0.0, 0.0, 0.0)
        self._heading_deg = state.heading_deg if state is not None else None

    def update(
        self,
        frame: Any,
        *,
        timestamp_s: float,
        prior_state: FusedNavigationState | None = None,
    ) -> HighRateMeasurement:
        """Return a relative-motion measurement for one frame.

        ``frame`` is a PIL/array RGB or grayscale image (camera frame). If
        ``match_interval`` frames have elapsed since the last match AND a frame
        that far back exists, SuperPoint+LightGlue is run between that frame and
        the current one. Otherwise a constant-velocity extrapolation from the
        last matched velocity is returned (lower confidence).
        """
        if prior_state is not None and prior_state.heading_deg is not None:
            self._heading_deg = prior_state.heading_deg

        gray = self._to_gray(frame)
        if gray is None:
            return self._unavailable(timestamp_s, "no_frame")

        # Timestamp of the buffer slot ``match_interval`` back BEFORE we append
        # the current frame (so an interval-back frame, if present, is at index 0
        # when the deque is full at maxlen = interval + 1).
        ref: tuple[np.ndarray, float] | None = None
        if len(self._frames) >= self.match_interval:
            ref = self._frames[-self.match_interval]

        prev_frame_ts = self._prev_frame_ts
        self._frames.append((gray, timestamp_s))
        self._frames_since_match += 1
        self._prev_frame_ts = timestamp_s

        if ref is None:
            # Not enough history yet to reach an interval-back frame.
            return self._unavailable(timestamp_s, "initializing")

        # Previous-frame timestamp for per-frame extrapolation increments.
        prev_ts = prev_frame_ts if prev_frame_ts is not None else ref[1]

        if self._frames_since_match < self.match_interval:
            # In-between frame: coast on the last matched velocity. The emitted
            # delta is a per-frame INCREMENT (motion since the previous frame) so
            # the window's increments sum to one interval of motion, not N.
            return self._extrapolate(timestamp_s, prev_ts)

        # Boundary reached -> run a real match against the interval-back frame.
        self._frames_since_match = 0
        return self._match(ref[0], ref[1], gray, timestamp_s, prev_ts)

    # ------------------------------------------------------------------
    # Matching
    # ------------------------------------------------------------------

    def _match(
        self,
        ref_gray: np.ndarray,
        ref_ts: float,
        cur_gray: np.ndarray,
        timestamp_s: float,
        prev_frame_ts: float,
    ) -> HighRateMeasurement:
        # dt over the whole interval (ref -> cur) for the interval velocity; a
        # soft match failure falls back to a per-frame extrapolation increment.
        dt = max(0.0, timestamp_s - ref_ts)
        self._ensure_models()

        feats0 = self._extract(ref_gray)
        feats1 = self._extract(cur_gray)
        n_kp0 = int(feats0["keypoints"].shape[1])
        n_kp1 = int(feats1["keypoints"].shape[1])
        if n_kp0 < 5 or n_kp1 < 5:
            return self._extrapolate(timestamp_s, prev_frame_ts, reason="too_few_keypoints")

        import torch

        with torch.no_grad():
            out = self.lightglue({"image0": feats0, "image1": feats1})
        matches = out["matches"][0].cpu()
        matches = matches[matches[:, 0] >= 0]
        n_matches = int(len(matches))
        if n_matches < self.min_inliers:
            return self._extrapolate(timestamp_s, prev_frame_ts, reason="too_few_matches")

        kp0 = feats0["keypoints"][0].cpu().numpy()[matches[:, 0]]
        kp1 = feats1["keypoints"][0].cpu().numpy()[matches[:, 1]]

        dx_px, dy_px, rot_deg, n_inliers = self._estimate_motion(kp0, kp1)
        if n_inliers < self.min_inliers or dx_px is None:
            return self._extrapolate(timestamp_s, prev_frame_ts, reason="weak_geometry")

        # Pixel texture displacement (ref->cur, over the whole interval) -> metres
        # -> NED.  Same sign convention as VisualFrameTracker: +col texture motion
        # -> camera went west (-east); +row texture motion -> camera went
        # grid-north (+north). This is the FULL interval motion.
        gsd = self.gsd_m if self.gsd_m > 0 else DEFAULT_GSD_M
        move_east_img_m = -float(dx_px) * gsd
        move_north_img_m = float(dy_px) * gsd
        interval_north_m, interval_east_m = self._image_to_ned(move_north_img_m, move_east_img_m)
        interval_heading_deg = float(rot_deg)

        # The in-between frames already emitted per-frame increments for this same
        # [ref, now] window. Emit only the RESIDUAL so the cumulative position
        # tracks the matched interval exactly (no double counting); reset the
        # window accumulator for the next interval.
        em_n, em_e, em_h = self._emitted_since_match
        delta_north_m = interval_north_m - em_n
        delta_east_m = interval_east_m - em_e
        delta_heading_deg = interval_heading_deg - em_h
        delta_down_m = 0.0  # scale-change / altitude deferred (Phase 2)
        self._emitted_since_match = (0.0, 0.0, 0.0)

        # Confidence: inlier yield among the query keypoints, mapped to [0, 1].
        confidence = float(np.clip(n_inliers / max(n_kp0, 1), 0.0, 1.0))
        status = "accepted" if confidence >= self.min_confidence else "held_low_confidence"

        # Velocity reported to fusion / used to coast the next window is the
        # FULL-interval velocity (interval motion / interval dt), not the residual.
        vel_n = interval_north_m / dt if dt > 0.0 else None
        vel_e = interval_east_m / dt if dt > 0.0 else None
        if status == "accepted" and dt > 0.0:
            self._last_velocity = (
                interval_north_m / dt,
                interval_east_m / dt,
                interval_heading_deg / dt,
            )

        debug = LocalizerDebugInfo(
            backend=self.name,
            details={
                "mode": "match",
                "match_interval": self.match_interval,
                "pixel_shift": (float(dx_px), float(dy_px)),
                "rotation_deg": float(rot_deg),
                "interval_north_m": interval_north_m,
                "interval_east_m": interval_east_m,
                "n_matches": n_matches,
                "n_inliers": int(n_inliers),
                "n_kp_prev": n_kp0,
                "n_kp_cur": n_kp1,
                "dt_s": float(dt),
            },
        )
        return HighRateMeasurement(
            timestamp_s=timestamp_s,
            delta_north_m=delta_north_m,
            delta_east_m=delta_east_m,
            delta_down_m=delta_down_m,
            delta_heading_deg=delta_heading_deg,
            velocity_north_ms=vel_n,
            velocity_east_ms=vel_e,
            velocity_down_ms=0.0 if dt > 0.0 else None,
            confidence=confidence if status == "accepted" else 0.0,
            covariance=self._covariance(confidence),
            status=status,
            debug=debug,
        )

    @staticmethod
    def _estimate_motion(
        kp0: np.ndarray, kp1: np.ndarray
    ) -> tuple[float | None, float | None, float, int]:
        """RANSAC partial-affine (similarity: translation + rotation + scale) of
        ``kp0 -> kp1``. Returns (dx_px, dy_px, rotation_deg, n_inliers).

        ``(dx, dy)`` is the median inlier translation (sub-pixel), the texture
        displacement prev->cur. ``rotation_deg`` is the in-plane rotation of the
        estimated 2x3 affine. Returns ``(None, None, 0.0, 0)`` if RANSAC fails.
        """
        import cv2

        if len(kp0) < 3:
            return None, None, 0.0, 0
        matrix, inlier_mask = cv2.estimateAffinePartial2D(
            kp0, kp1, method=cv2.RANSAC, ransacReprojThreshold=3.0
        )
        if matrix is None or inlier_mask is None:
            return None, None, 0.0, 0
        inliers = inlier_mask.ravel().astype(bool)
        n_inliers = int(inliers.sum())
        if n_inliers < 3:
            return None, None, 0.0, 0
        # Sub-pixel translation = median inlier displacement (robust, and the
        # affine's own translation column already folds in rotation about the
        # origin; the median offset is the cleaner per-frame translation).
        offsets = kp1[inliers] - kp0[inliers]
        dx = float(np.median(offsets[:, 0]))
        dy = float(np.median(offsets[:, 1]))
        # In-plane rotation from the affine's upper-left 2x2.
        rot_deg = float(math.degrees(math.atan2(matrix[1, 0], matrix[0, 0])))
        return dx, dy, rot_deg, n_inliers

    # ------------------------------------------------------------------
    # Extrapolation (in-between frames / soft match failures)
    # ------------------------------------------------------------------

    def _extrapolate(
        self, timestamp_s: float, prev_frame_ts: float, *, reason: str = "interval"
    ) -> HighRateMeasurement:
        """Per-frame constant-velocity INCREMENT from the last matched velocity.

        Used on the in-between frames (no match this call) and as a soft fallback
        when a match is too weak, so fusion keeps coasting. The delta covers only
        the gap since the PREVIOUS frame (not since the match reference), so the
        window's increments sum to one interval of motion; the increment is also
        accumulated into ``_emitted_since_match`` so the next match can emit just
        the residual. Confidence is scaled down by
        :data:`extrapolation_confidence` relative to a matched frame.
        """
        if self._last_velocity is None:
            # No matched velocity yet -> nothing to propagate.
            return self._unavailable(timestamp_s, reason)
        vn, ve, vheading = self._last_velocity
        dt = max(0.0, timestamp_s - prev_frame_ts)
        delta = propagate_constant_velocity(vn, ve, dt)
        delta_heading_deg = vheading * dt
        confidence = float(np.clip(self.extrapolation_confidence, 0.0, 1.0))
        status = "accepted" if confidence >= self.min_confidence else "held_low_confidence"
        if status == "accepted":
            em_n, em_e, em_h = self._emitted_since_match
            self._emitted_since_match = (
                em_n + delta.delta_north_m,
                em_e + delta.delta_east_m,
                em_h + delta_heading_deg,
            )
        debug = LocalizerDebugInfo(
            backend=self.name,
            details={
                "mode": "extrapolated",
                "match_interval": self.match_interval,
                "reason": reason,
                "dt_s": float(dt),
                "velocity_ned": (vn, ve),
            },
        )
        return HighRateMeasurement(
            timestamp_s=timestamp_s,
            delta_north_m=delta.delta_north_m,
            delta_east_m=delta.delta_east_m,
            delta_down_m=0.0,
            delta_heading_deg=delta_heading_deg,
            velocity_north_ms=vn,
            velocity_east_ms=ve,
            velocity_down_ms=0.0,
            confidence=confidence if status == "accepted" else 0.0,
            covariance=self._covariance(confidence),
            status=status,
            debug=debug,
        )

    # ------------------------------------------------------------------
    # Models / frame coercion
    # ------------------------------------------------------------------

    def _ensure_models(self) -> None:
        """Lazily build SuperPoint + LightGlue if they were not supplied.

        Imports are guarded exactly like ``vns.matching.lightglue_matcher``; a
        missing ``lightglue`` package surfaces as a clear ImportError.
        """
        if self.superpoint is not None and self.lightglue is not None:
            # Provided (e.g. bundle) models: sync our device to where the weights
            # actually live and put LightGlue on the same device as SuperPoint, so
            # inputs + extracted features all match (avoids CPU/CUDA mismatch).
            try:
                dev = next(self.superpoint.parameters()).device
                self._device = str(dev)
                self.lightglue = self.lightglue.to(dev)
            except StopIteration:
                pass
            return
        import torch
        from lightglue import LightGlue, SuperPoint

        device = self._device
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self._device = device
        logger.info("Lazily building SuperPoint+LightGlue for high-rate frame tracker (device=%s).", device)
        self.superpoint = SuperPoint(max_num_keypoints=self.max_keypoints).eval().to(device)
        self.lightglue = LightGlue(features="superpoint").eval().to(device)

    def _extract(self, gray: np.ndarray) -> dict:
        """SuperPoint features from a grayscale image (mirrors LightGlueMatcher)."""
        import torch

        if gray.dtype != np.float32:
            gray = gray.astype(np.float32) / 255.0
        # Move the input to the SAME device as the (possibly externally-provided,
        # e.g. bundle) SuperPoint weights — otherwise a CUDA model + CPU input
        # raises "Input type ... and weight type ... should be the same".
        model_device = next(self.superpoint.parameters()).device
        tensor = torch.from_numpy(gray)[None, None].to(model_device)
        with torch.no_grad():
            return self.superpoint.extract(tensor)

    def _resolved_device(self) -> str:
        if self._device == "auto":
            import torch

            self._device = "cuda" if torch.cuda.is_available() else "cpu"
        return self._device

    @staticmethod
    def _to_gray(frame: Any) -> np.ndarray | None:
        """Coerce a PIL/array RGB or grayscale frame to a 2D grayscale array."""
        if frame is None:
            return None
        import cv2

        arr = frame if isinstance(frame, np.ndarray) else np.asarray(frame)
        if arr.ndim == 3:
            if arr.shape[2] == 4:
                arr = cv2.cvtColor(arr, cv2.COLOR_RGBA2GRAY)
            elif arr.shape[2] == 3:
                arr = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
            else:
                arr = arr[:, :, 0]
        elif arr.ndim != 2:
            return None
        return arr

    # ------------------------------------------------------------------
    # Shared helpers (mirror VisualFrameTracker)
    # ------------------------------------------------------------------

    def _image_to_ned(self, north_img_m: float, east_img_m: float) -> tuple[float, float]:
        """Rotate an image-frame displacement into NED by current heading.

        With heading=0 (or unknown) the image y-axis is north and x-axis is east
        (frames are north-up, so this is the identity used in route replay).
        """
        h = self._heading_deg
        if h is None:
            return north_img_m, east_img_m
        theta = math.radians(h)
        cos_t, sin_t = math.cos(theta), math.sin(theta)
        north = cos_t * north_img_m - sin_t * east_img_m
        east = sin_t * north_img_m + cos_t * east_img_m
        return north, east

    def _covariance(self, confidence: float) -> Covariance:
        """3x3 NED+heading covariance that grows as confidence falls (mirrors
        VisualFrameTracker so fusion sees comparable magnitudes per backend)."""
        c = max(float(confidence), 1.0 / MAX_CONFIDENCE_INFLATION)
        inflation = min(1.0 / c, MAX_CONFIDENCE_INFLATION)
        pos_var = (BASE_POSITION_SIGMA_M * inflation) ** 2
        head_var = (BASE_HEADING_SIGMA_DEG * inflation) ** 2
        return (
            (pos_var, 0.0, 0.0),
            (0.0, pos_var, 0.0),
            (0.0, 0.0, head_var),
        )

    def _unavailable(self, timestamp_s: float, reason: str) -> HighRateMeasurement:
        return HighRateMeasurement(
            timestamp_s=timestamp_s,
            confidence=0.0,
            covariance=self._covariance(0.0),
            status="unavailable",
            debug=LocalizerDebugInfo(backend=self.name, details={"reason": reason}),
        )
