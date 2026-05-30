"""Persistence helpers for simulation pipeline outputs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


def serialize_uav_state(state: Any) -> dict[str, float]:
    """Convert a simulator state object into a stable dict for npy output."""
    return {
        "t_sec": state.t_sec,
        "lat": state.lat,
        "lon": state.lon,
        "alt_m": state.alt_m,
        "heading": state.heading_deg,
        "pitch": state.pitch_deg,
        "roll": state.roll_deg,
        "vel_n": state.vel_north_ms,
        "vel_e": state.vel_east_ms,
    }


def save_run_outputs(
    trajectory: list[Any],
    results: list[dict[str, Any] | None],
    output_dir: str | Path = "data",
) -> tuple[Path, Path]:
    """Save trajectory and accepted estimate records for a simulation run."""
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)

    trajectory_path = output_path / "jsbsim_trajectory.npy"
    estimates_path = output_path / "jsbsim_estimates.npy"

    np.save(
        trajectory_path,
        [serialize_uav_state(state) for state in trajectory],
        allow_pickle=True,
    )
    np.save(estimates_path, [record for record in results if record], allow_pickle=True)
    return trajectory_path, estimates_path
