"""Frame-to-frame visual relative-motion tracker (high-rate, Phase 1).

This is the visual base of the rate-first high-rate estimator. It wraps a
``DINOv2PatchExtractor`` (per-frame for now; patch caching is a Phase-2
deferral) and reuses the same DINOv2 patch-token grids that the low-rate
:class:`~vns.matching.patch_matcher.PatchMatcher` correlates spatially — but
here the correlation is *between consecutive frames* rather than against a
satellite mosaic. The peak of the cross-correlation gives the integer patch
shift (drow, dcol) of the ground texture between frames; converting that shift
through the patch pixel size and ground-sample-distance yields a metric
displacement, which is rotated by the current heading into a NED
delta_north/east. Frame-to-frame altitude/heading change is reported as
delta_down / delta_heading.

The output is a frozen :class:`HighRateMeasurement` and the class satisfies
:class:`HighRateTrackerProtocol` (``name`` / ``reset`` / ``update``), so it can
feed ``fusion.predict`` directly.

Pure NumPy at correlation time; the only heavy dependency (DINOv2) is injected
and never touched in unit tests, which feed synthetic 16x16x768 patch grids.
"""

from __future__ import annotations

import logging
import math
from typing import Any

import numpy as np

from vns.localization.fusion.measurements import (
    Covariance,
    FusedNavigationState,
    HighRateMeasurement,
    LocalizerDebugInfo,
)
from vns.matching.patch_maps import TILE_PX

logger = logging.getLogger(__name__)

# Starting constants — calibrate later against real flight/sim error.
DEFAULT_PATCH_PX = 14
# Ground sample distance (m per source pixel) used to turn a patch-shift into
# metres when the caller does not supply one. Deliberately conservative.
DEFAULT_GSD_M = 1.0
# Max integer patch shift searched per axis (frame-to-frame motion is small).
DEFAULT_MAX_SHIFT = 6
# Confidence floor below which a frame is reported but not accepted.
DEFAULT_MIN_CONFIDENCE = 0.1
# EMA factor for temporal smoothing of the reported delta (0 = no smoothing).
DEFAULT_SMOOTHING = 0.0
# Isotropic position-noise scale (m) at unit confidence, before the
# 1/confidence inflation. Heading variance uses its own scale.
BASE_POSITION_SIGMA_M = 2.0
BASE_HEADING_SIGMA_DEG = 1.0
MAX_CONFIDENCE_INFLATION = 1.0e4


class VisualFrameTracker:
    """Estimate frame-to-frame NED motion from DINOv2 patch grids.

    Parameters
    ----------
    patch_extractor
        Object exposing ``extract_patches(image) -> (G, G, D)`` (a
        :class:`DINOv2PatchExtractor`). Optional: if ``None``, callers must pass
        pre-extracted patch grids to :meth:`update` via ``frame=`` (the test
        path) — the tracker accepts either an image or an ``np.ndarray`` grid.
    patch_matcher
        Optional :class:`PatchMatcher` kept for parity with the wider pipeline
        (its ``patch_px`` is reused when present). Frame-to-frame correlation is
        done internally, so this may be ``None``.
    gsd_m
        Ground sample distance (metres per source pixel) for shift->metre
        conversion. Falls back to :data:`DEFAULT_GSD_M`.
    """

    name = "visual_frame_tracker"

    def __init__(
        self,
        patch_extractor: Any | None = None,
        patch_matcher: Any | None = None,
        *,
        gsd_m: float = DEFAULT_GSD_M,
        max_shift: int = DEFAULT_MAX_SHIFT,
        min_confidence: float = DEFAULT_MIN_CONFIDENCE,
        smoothing: float = DEFAULT_SMOOTHING,
    ) -> None:
        self.patch_extractor = patch_extractor
        self.patch_matcher = patch_matcher
        self.gsd_m = float(gsd_m)
        self.max_shift = int(max_shift)
        self.min_confidence = float(min_confidence)
        self.smoothing = float(np.clip(smoothing, 0.0, 1.0))

        self.patch_px = DEFAULT_PATCH_PX
        if patch_matcher is not None and getattr(patch_matcher, "patch_px", None):
            self.patch_px = int(patch_matcher.patch_px)
        elif patch_extractor is not None and getattr(patch_extractor, "patch_size", None):
            self.patch_px = int(patch_extractor.patch_size)

        self._prev_patches: np.ndarray | None = None
        self._prev_ts: float | None = None
        self._heading_deg: float | None = None
        self._smoothed: tuple[float, float, float] | None = None  # (dn, de, dheading)

    # ------------------------------------------------------------------
    # Protocol surface
    # ------------------------------------------------------------------

    def reset(self, state: FusedNavigationState | None = None) -> None:
        """Drop frame history, optionally seeding heading from a fused state."""
        self._prev_patches = None
        self._prev_ts = None
        self._smoothed = None
        self._heading_deg = state.heading_deg if state is not None else None

    def update(
        self,
        frame: Any,
        *,
        timestamp_s: float,
        prior_state: FusedNavigationState | None = None,
    ) -> HighRateMeasurement:
        """Return a relative-motion measurement for one frame.

        ``frame`` may be a PIL/array image (extracted via ``patch_extractor``)
        or a pre-extracted ``(G, G, D)`` patch grid.
        """
        if prior_state is not None and prior_state.heading_deg is not None:
            self._heading_deg = prior_state.heading_deg

        patches = self._to_patches(frame)
        if patches is None:
            return self._unavailable(timestamp_s, "no_frame")

        prev = self._prev_patches
        prev_ts = self._prev_ts
        # Advance history regardless of outcome so the *next* call has a prior.
        self._prev_patches = patches
        self._prev_ts = timestamp_s

        if prev is None:
            # First frame: nothing to correlate against yet.
            return self._unavailable(timestamp_s, "initializing")

        dt = max(0.0, timestamp_s - (prev_ts if prev_ts is not None else timestamp_s))

        drow, dcol, score = self._correlate_shift(prev, patches)
        confidence = self._confidence(score)

        # Convert integer patch shift -> metres in image axes. A shift of the
        # ground texture by +dcol patches to the right means the camera moved
        # left, hence the sign inversion. Image +row is "down" in the frame.
        gsd = self.gsd_m if self.gsd_m > 0 else DEFAULT_GSD_M
        metres_per_patch = self.patch_px * gsd
        move_x_m = -float(dcol) * metres_per_patch  # camera east-ish in image frame
        move_y_m = -float(drow) * metres_per_patch  # camera north-ish in image frame

        delta_north_m, delta_east_m = self._image_to_ned(move_y_m, move_x_m)
        delta_down_m = 0.0  # frame-to-frame scale change deferred (Phase 2)
        delta_heading_deg = 0.0  # rotational correlation deferred (Phase 2)

        delta_north_m, delta_east_m, delta_heading_deg = self._smooth(
            delta_north_m, delta_east_m, delta_heading_deg
        )

        status = "accepted" if confidence >= self.min_confidence else "held_low_confidence"
        covariance = self._covariance(confidence)

        vel_n = delta_north_m / dt if dt > 0.0 else None
        vel_e = delta_east_m / dt if dt > 0.0 else None
        vel_d = delta_down_m / dt if dt > 0.0 else None

        debug = LocalizerDebugInfo(
            backend=self.name,
            details={
                "patch_shift": (int(drow), int(dcol)),
                "corr_score": float(score),
                "dt_s": float(dt),
                "metres_per_patch": float(metres_per_patch),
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
            velocity_down_ms=vel_d,
            confidence=confidence if status == "accepted" else 0.0,
            covariance=covariance,
            status=status,
            debug=debug,
        )

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _to_patches(self, frame: Any) -> np.ndarray | None:
        """Coerce a frame into a normalized ``(G, G, D)`` patch grid."""
        if frame is None:
            return None
        if isinstance(frame, np.ndarray):
            if frame.ndim != 3:
                return None
            return frame.astype(np.float32, copy=False)
        if self.patch_extractor is None:
            return None
        return np.asarray(self.patch_extractor.extract_patches(frame), dtype=np.float32)

    def _correlate_shift(
        self, prev: np.ndarray, cur: np.ndarray
    ) -> tuple[int, int, float]:
        """Best integer (drow, dcol) shift of ``cur`` relative to ``prev``.

        Cosine-similarity-style score over the overlapping region for every
        candidate shift in ``[-max_shift, max_shift]^2``; returns the argmax and
        its mean per-patch similarity in ``[0, 1]``-ish range.
        """
        g = prev.shape[0]
        max_shift = min(self.max_shift, g - 1)
        best = (0, 0, -math.inf)

        for drow in range(-max_shift, max_shift + 1):
            for dcol in range(-max_shift, max_shift + 1):
                score = self._overlap_score(prev, cur, drow, dcol)
                if score > best[2]:
                    best = (drow, dcol, score)

        drow, dcol, raw = best
        return drow, dcol, float(raw)

    @staticmethod
    def _overlap_score(
        prev: np.ndarray, cur: np.ndarray, drow: int, dcol: int
    ) -> float:
        """Mean dot-product over the region where ``cur`` shifted by (drow,dcol)
        overlaps ``prev``. Patches are L2-normalized so a dot is a cosine."""
        g = prev.shape[0]
        # cur is shifted by (drow, dcol): cur patch at (r, c) aligns with prev
        # at (r - drow, c - dcol). Compute the valid overlap window.
        r0 = max(0, drow)
        c0 = max(0, dcol)
        r1 = min(g, g + drow)
        c1 = min(g, g + dcol)
        if r1 <= r0 or c1 <= c0:
            return -math.inf

        cur_win = cur[r0:r1, c0:c1, :]
        prev_win = prev[r0 - drow:r1 - drow, c0 - dcol:c1 - dcol, :]
        # Sum over feature dim then mean over the overlap window.
        sims = np.sum(cur_win * prev_win, axis=-1)
        return float(np.mean(sims))

    def _confidence(self, score: float) -> float:
        """Map a mean cosine similarity in ~[-1, 1] to confidence in [0, 1]."""
        if not math.isfinite(score):
            return 0.0
        return float(np.clip(score, 0.0, 1.0))

    def _image_to_ned(self, north_img_m: float, east_img_m: float) -> tuple[float, float]:
        """Rotate an image-frame displacement into NED by current heading.

        With heading=0 (or unknown) the image y-axis is north and x-axis is
        east. A heading of ``h`` degrees rotates the body/image frame, so we
        rotate the displacement back into the world NED frame.
        """
        h = self._heading_deg
        if h is None:
            return north_img_m, east_img_m
        theta = math.radians(h)
        cos_t, sin_t = math.cos(theta), math.sin(theta)
        north = cos_t * north_img_m - sin_t * east_img_m
        east = sin_t * north_img_m + cos_t * east_img_m
        return north, east

    def _smooth(
        self, dn: float, de: float, dh: float
    ) -> tuple[float, float, float]:
        """Exponential moving average of the reported delta (temporal smoothing)."""
        if self.smoothing <= 0.0 or self._smoothed is None:
            self._smoothed = (dn, de, dh)
            return dn, de, dh
        a = self.smoothing
        pn, pe, ph = self._smoothed
        out = (a * pn + (1 - a) * dn, a * pe + (1 - a) * de, a * ph + (1 - a) * dh)
        self._smoothed = out
        return out

    def _covariance(self, confidence: float) -> Covariance:
        """3x3 NED+heading-less position/attitude covariance.

        Diagonal ``[north, east, down/heading]`` variance that *grows* as
        confidence falls: ``sigma = base / max(confidence, eps)``. Higher
        confidence -> tighter covariance.
        """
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
