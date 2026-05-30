"""Configuration loading and normalization helpers."""

from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any

import yaml

from .regions import get_region


class ConfigError(ValueError):
    """Raised when a config file is missing required values."""


def resolve_config_path(path: str | Path, profiles_dir: str | Path = "configs") -> Path:
    """Resolve a config file path or a named profile from the profiles directory."""
    config_path = Path(path)
    if config_path.exists():
        return config_path

    if config_path.suffix:
        raise FileNotFoundError(f"Config not found: {config_path}")

    profiles_path = Path(profiles_dir)
    candidates = [
        profiles_path / f"{config_path.name}.yaml",
        profiles_path / f"{config_path.name}.yml",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate

    raise FileNotFoundError(
        f"Config not found: {config_path} "
        f"(also checked {', '.join(str(candidate) for candidate in candidates)})"
    )


def list_config_profiles(profiles_dir: str | Path = "configs") -> list[str]:
    """Return available config profile names without YAML suffixes."""
    profiles_path = Path(profiles_dir)
    if not profiles_path.exists():
        return []
    names = [
        path.stem
        for path in profiles_path.iterdir()
        if path.is_file() and path.suffix in {".yaml", ".yml"}
    ]
    return sorted(names)


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML config file or named profile into a plain dict."""
    config_path = resolve_config_path(path)
    with config_path.open() as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ConfigError(f"Config must contain a YAML mapping: {config_path}")
    return data


def apply_region_override(config: dict[str, Any], region_key: str) -> dict[str, Any]:
    """Return a config copy with area, zoom, feature, and index paths set for a region."""
    cfg = copy.deepcopy(config)
    region = get_region(region_key)
    cfg.setdefault("area_of_interest", {})
    cfg.setdefault("tiles", {})
    cfg.setdefault("matching", {})
    cfg.setdefault("features", {})

    cfg["area_of_interest"] = region.as_aoi()
    cfg["tiles"]["zoom"] = region.zoom
    cfg["matching"]["index_path"] = f"data/faiss_z{region.zoom}.index"
    cfg["matching"]["metadata_path"] = f"data/faiss_z{region.zoom}_metadata.npy"
    cfg["features"]["store_path"] = f"data/features_z{region.zoom}.h5"
    return cfg


def crop_aoi_by_distance(aoi: dict[str, Any], distance_km: float) -> dict[str, Any]:
    """Return an AOI copy cropped to a square-ish distance around its center."""
    cropped = copy.deepcopy(aoi)
    center_lat = (float(aoi["lat_min"]) + float(aoi["lat_max"])) / 2.0
    center_lon = (float(aoi["lon_min"]) + float(aoi["lon_max"])) / 2.0
    dlat = distance_km / 111.0
    dlon = distance_km / (111.0 * math.cos(math.radians(center_lat)))
    cropped["lat_min"] = max(float(aoi["lat_min"]), center_lat - dlat / 2.0)
    cropped["lat_max"] = min(float(aoi["lat_max"]), center_lat + dlat / 2.0)
    cropped["lon_min"] = max(float(aoi["lon_min"]), center_lon - dlon / 2.0)
    cropped["lon_max"] = min(float(aoi["lon_max"]), center_lon + dlon / 2.0)
    return cropped
