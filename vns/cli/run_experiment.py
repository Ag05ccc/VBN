"""CLI for running VNS experiment profiles."""

from __future__ import annotations

import argparse
import logging
import subprocess
import sys
from pathlib import Path

from vns.core.config import list_config_profiles, load_config, resolve_config_path
from vns.features.store import FeatureStore
from vns.pipeline.experiment_profiles import (
    ExperimentProfile,
    ExperimentProfileError,
    list_experiment_profiles,
    load_experiment_profile,
    profile_to_cli_args,
)
from vns.tiles.database import TileDatabase

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run run_jsbsim_loop.py with dataset and experiment profiles."
    )
    parser.add_argument(
        "--dataset",
        default="atlas_local",
        help="Dataset config path or profile name. Default: atlas_local",
    )
    parser.add_argument(
        "--experiment",
        default="quick_faiss",
        help="Experiment profile path or name. Default: quick_faiss",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the resolved command without running it.",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List available dataset and experiment profiles.",
    )
    parser.add_argument(
        "extra_args",
        nargs=argparse.REMAINDER,
        help="Extra run_jsbsim_loop.py args appended after the profile args.",
    )
    return parser.parse_args()


def build_experiment_command(
    *,
    dataset_config: str | Path,
    experiment_name: str | Path,
    extra_args: list[str] | None = None,
) -> list[str]:
    """Build the run_jsbsim_loop.py command for a dataset + experiment pair."""
    dataset_path = resolve_config_path(dataset_config)
    profile = load_experiment_profile(experiment_name)
    command = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "run_jsbsim_loop.py"),
        "--config",
        str(dataset_path),
    ]
    command.extend(profile_to_cli_args(profile))
    if extra_args:
        if extra_args and extra_args[0] == "--":
            extra_args = extra_args[1:]
        command.extend(extra_args)
    return command


def _command_text(command: list[str]) -> str:
    return " ".join(command)


def _preflight_dataset(dataset_config: str | Path, profile: ExperimentProfile) -> str | None:
    """Return a user-facing error if the dataset cannot support this experiment."""
    dataset_path = resolve_config_path(dataset_config)
    cfg = load_config(dataset_path)
    db_path = Path(cfg.get("database", {}).get("path", "data/tile_db.sqlite"))
    zoom = int(cfg.get("tiles", {}).get("zoom", 17))

    if not db_path.exists():
        return f"Tile DB not found: {db_path}. Open Atlas/download tiles first."

    db = TileDatabase(db_path)
    tiles = db.get_all_tiles(zoom=zoom)
    if not tiles:
        return (
            f"No tiles found for configured zoom={zoom} in {db_path}. "
            f"Available zooms: {_available_zoom_summary(db) or 'none'}."
        )

    if _profile_needs_faiss(profile):
        feat_cfg = cfg.get("features", {})
        match_cfg = cfg.get("matching", {})
        store_path = Path(feat_cfg.get("store_path", "data/features.h5"))
        index_path = Path(match_cfg.get("index_path", "data/faiss.index"))
        metadata_path = Path(match_cfg.get("metadata_path", "data/faiss_metadata.npy"))
        store = FeatureStore(store_path)
        missing = [
            str(path)
            for path, exists in [
                (store_path, store.exists()),
                (index_path, index_path.exists()),
                (metadata_path, metadata_path.exists()),
            ]
            if not exists
        ]
        if missing:
            return (
                "This experiment uses FAISS, but prepared artifacts are missing: "
                f"{', '.join(missing)}. Run `vns-prepare-dataset --config {dataset_config}` first."
            )

    return None


def _profile_needs_faiss(profile: ExperimentProfile) -> bool:
    params = profile.parameters
    return not (params.get("template") or params.get("patch") or params.get("lightglue"))


def _available_zoom_summary(db: TileDatabase) -> str:
    counts: dict[int, int] = {}
    for tile in db.get_all_tiles():
        zoom = int(tile["zoom"])
        counts[zoom] = counts.get(zoom, 0) + 1
    return ", ".join(f"z{zoom}={count}" for zoom, count in sorted(counts.items()))


def main() -> None:
    args = parse_args()

    if args.list:
        logger.info("Dataset profiles: %s", ", ".join(list_config_profiles()) or "none")
        logger.info("Experiment profiles: %s", ", ".join(list_experiment_profiles()) or "none")
        return

    try:
        profile = load_experiment_profile(args.experiment)
        command = build_experiment_command(
            dataset_config=args.dataset,
            experiment_name=args.experiment,
            extra_args=args.extra_args,
        )
    except (FileNotFoundError, ExperimentProfileError) as exc:
        logger.error("%s", exc)
        sys.exit(1)

    logger.info("Experiment command:")
    logger.info("%s", _command_text(command))

    if not args.dry_run:
        preflight_error = _preflight_dataset(args.dataset, profile)
        if preflight_error:
            logger.error("%s", preflight_error)
            sys.exit(1)
        subprocess.run(command, cwd=REPO_ROOT, check=True)


if __name__ == "__main__":
    main()
