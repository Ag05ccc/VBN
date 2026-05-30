"""Experiment profile loading and command construction."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


EXPERIMENTS_DIR = Path("experiments")

ALLOWED_JSBSIM_ARGS = {
    "duration",
    "dt",
    "alt_ft",
    "fov",
    "record_hz",
    "no_attitude_warp",
    "jsbsim",
    "viz",
    "delay",
    "max_speed",
    "gate_margin",
    "conf_threshold",
    "conf_ratio",
    "no_gate",
    "use_crops",
    "template",
    "search_radius",
    "min_score",
    "patch",
    "lightglue",
    "tile_aligned",
    "route",
    "legs",
    "region",
    "zoom",
    "distance",
    "no_final_window",
}


class ExperimentProfileError(ValueError):
    """Raised when an experiment profile is invalid."""


@dataclass(frozen=True)
class ExperimentProfile:
    name: str
    description: str
    parameters: dict[str, Any]
    path: Path


def resolve_experiment_path(name_or_path: str | Path, profiles_dir: str | Path = EXPERIMENTS_DIR) -> Path:
    """Resolve an experiment profile path or name."""
    profile_path = Path(name_or_path)
    if profile_path.exists():
        return profile_path

    if profile_path.suffix:
        raise FileNotFoundError(f"Experiment profile not found: {profile_path}")

    profiles_path = Path(profiles_dir)
    candidates = [
        profiles_path / f"{profile_path.name}.yaml",
        profiles_path / f"{profile_path.name}.yml",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate

    raise FileNotFoundError(
        f"Experiment profile not found: {profile_path} "
        f"(also checked {', '.join(str(candidate) for candidate in candidates)})"
    )


def list_experiment_profiles(profiles_dir: str | Path = EXPERIMENTS_DIR) -> list[str]:
    """Return available experiment profile names."""
    profiles_path = Path(profiles_dir)
    if not profiles_path.exists():
        return []
    return sorted(
        path.stem
        for path in profiles_path.iterdir()
        if path.is_file() and path.suffix in {".yaml", ".yml"}
    )


def load_experiment_profile(name_or_path: str | Path) -> ExperimentProfile:
    """Load and validate an experiment profile."""
    path = resolve_experiment_path(name_or_path)
    with path.open(encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}

    if not isinstance(data, dict):
        raise ExperimentProfileError(f"Experiment profile must be a YAML mapping: {path}")

    name = data.get("name", path.stem)
    description = data.get("description", "")
    parameters = data.get("parameters", {})

    if not isinstance(name, str) or not name:
        raise ExperimentProfileError(f"Experiment profile name must be a non-empty string: {path}")
    if not isinstance(description, str):
        raise ExperimentProfileError(f"Experiment profile description must be a string: {path}")
    if not isinstance(parameters, dict):
        raise ExperimentProfileError(f"Experiment profile parameters must be a mapping: {path}")

    unknown = sorted(set(parameters) - ALLOWED_JSBSIM_ARGS)
    if unknown:
        raise ExperimentProfileError(
            f"Unknown experiment parameter(s) in {path}: {', '.join(unknown)}"
        )

    return ExperimentProfile(
        name=name,
        description=description,
        parameters=parameters,
        path=path,
    )


def parameter_to_cli_args(name: str, value: Any) -> list[str]:
    """Convert one profile parameter to run_jsbsim_loop CLI args."""
    flag = f"--{name.replace('_', '-')}"
    if isinstance(value, bool):
        return [flag] if value else []
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        args = [flag]
        args.extend(str(item) for item in value)
        return args
    return [flag, str(value)]


def profile_to_cli_args(profile: ExperimentProfile) -> list[str]:
    """Convert an experiment profile to run_jsbsim_loop CLI args."""
    args: list[str] = []
    for name, value in profile.parameters.items():
        args.extend(parameter_to_cli_args(name, value))
    return args
