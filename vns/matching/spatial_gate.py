"""Spatial gating + confidence filter for FAISS match candidates."""
from __future__ import annotations

import logging

from vns.core.geo import haversine_m

logger = logging.getLogger(__name__)


class SpatialGate:
    """
    Two-stage filter for FAISS match candidates:

    1. **Confidence gate** — reject matches whose FAISS distance exceeds a
       threshold (embedding too different = not a reliable match).
    2. **Spatial gate** — reject matches that are physically impossible given
       max UAV speed and elapsed time.

    When no candidate passes both gates, the position is HELD (not updated).
    This prevents a single bad match from dragging the estimate off-track
    and corrupting all future gates.

    Parameters
    ----------
    max_speed_ms        : maximum UAV ground speed in m/s
    margin              : safety multiplier on spatial radius
    min_gate_radius_m   : floor on gate radius (tile diagonal + margin)
    conf_threshold      : max acceptable FAISS L2 distance (on L2-normalised
                          embeddings, range is 0–4; ~0.5 = very similar,
                          ~1.5 = marginal, >2.0 = unrelated)
    conf_ratio          : reject if best_distance / second_distance > ratio
                          (i.e., top match is not clearly better than runner-up)
    """

    def __init__(
        self,
        max_speed_ms: float = 80.0,
        margin: float = 1.5,
        min_gate_radius_m: float = 150.0,
        conf_threshold: float = 1.2,
        conf_ratio: float = 0.95,
        select: str = "rank",
    ) -> None:
        self.max_speed_ms = max_speed_ms
        self.margin = margin
        self.min_gate_radius_m = min_gate_radius_m
        self.conf_threshold = conf_threshold
        self.conf_ratio = conf_ratio
        if select not in {"rank", "nearest"}:
            raise ValueError("select must be 'rank' or 'nearest'")
        self.select = select

        # State
        self._lat: float | None = None
        self._lon: float | None = None
        self._t: float | None = None

        # Counters
        self._n_total = 0
        self._n_conf_rejected = 0   # rejected by confidence
        self._n_spatial_rejected = 0  # rejected by spatial gate
        self._n_held = 0            # held position (no candidate passed)

    def init(self, lat: float, lon: float, t_sec: float = 0.0) -> None:
        """Set the known starting position."""
        self._lat = lat
        self._lon = lon
        self._t = t_sec
        logger.info("SpatialGate init at (%.5f, %.5f), t=%.1f s  |  "
                    "conf_thresh=%.2f  conf_ratio=%.2f  max_speed=%.0f m/s  "
                    "margin=%.1f×  min_radius=%.0f m",
                    lat, lon, t_sec, self.conf_threshold, self.conf_ratio,
                    self.max_speed_ms, self.margin, self.min_gate_radius_m)

    @property
    def position(self) -> tuple[float, float] | None:
        if self._lat is None:
            return None
        return (self._lat, self._lon)

    @property
    def stats(self) -> dict:
        return {
            "total": self._n_total,
            "conf_rejected": self._n_conf_rejected,
            "spatial_rejected": self._n_spatial_rejected,
            "held": self._n_held,
            "accepted_pct": (
                100.0 * (self._n_total - self._n_held) / self._n_total
                if self._n_total > 0 else 0.0
            ),
        }

    def gate_radius_m(self, t_sec: float) -> float:
        """Compute the spatial gate radius for a given timestamp."""
        if self._t is None:
            return self.min_gate_radius_m
        dt = max(0.0, t_sec - self._t)
        return max(self.min_gate_radius_m, self.max_speed_ms * dt * self.margin)

    def filter(
        self,
        matches: list[dict],
        t_sec: float,
    ) -> tuple[dict | None, list[dict], str]:
        """
        Filter a ranked list of FAISS matches.

        Returns
        -------
        best       : the accepted match dict, or None if position is held
        accepted   : list of candidates that passed both gates
        status     : "accepted" | "held_conf" | "held_spatial" | "held_both"
        """
        self._n_total += 1

        if not matches:
            self._n_held += 1
            return None, [], "held_empty"

        # ── Stage 1: Confidence filter ────────────────────────────────
        # Absolute threshold: reject embeddings that are too far apart
        conf_passed = [m for m in matches if m["distance"] <= self.conf_threshold]

        # Ratio test: best match must be clearly better than second
        if len(conf_passed) >= 2:
            ratio = conf_passed[0]["distance"] / conf_passed[1]["distance"]
            if ratio > self.conf_ratio:
                # Top two are too similar — ambiguous match, not confident
                conf_passed = []

        if not conf_passed:
            self._n_conf_rejected += 1
            self._n_held += 1
            # Don't update position — hold last known
            logger.debug(
                "  t=%.1f  CONF REJECT: best_dist=%.3f (thresh=%.2f), "
                "holding position",
                t_sec, matches[0]["distance"], self.conf_threshold,
            )
            return None, [], "held_conf"

        # ── Stage 2: Spatial gate ─────────────────────────────────────
        if self._lat is None:
            # First frame — accept best confident match
            best = conf_passed[0]
            self._lat = best["lat_center"]
            self._lon = best["lon_center"]
            self._t = t_sec
            return best, conf_passed, "accepted"

        radius_m = self.gate_radius_m(t_sec)

        # Annotate with distance from last accepted position
        for m in conf_passed:
            m["gate_dist_m"] = haversine_m(
                self._lat, self._lon, m["lat_center"], m["lon_center"]
            )

        spatial_passed = [m for m in conf_passed if m["gate_dist_m"] <= radius_m]

        if not spatial_passed:
            self._n_spatial_rejected += 1
            self._n_held += 1
            # Don't update position — hold last known
            nearest = min(conf_passed, key=lambda m: m["gate_dist_m"])
            logger.debug(
                "  t=%.1f  SPATIAL REJECT: %d confident matches all outside "
                "gate (%.0f m). Nearest=%.0f m. Holding position.",
                t_sec, len(conf_passed), radius_m, nearest["gate_dist_m"],
            )
            return None, [], "held_spatial"

        # ── Accept best match that passed both gates ──────────────────
        best = (
            min(spatial_passed, key=lambda m: m["gate_dist_m"])
            if self.select == "nearest"
            else spatial_passed[0]
        )
        self._lat = best["lat_center"]
        self._lon = best["lon_center"]
        self._t = t_sec

        return best, spatial_passed, "accepted"
