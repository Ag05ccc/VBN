"""CLI for preparing VNS dataset artifacts."""

from __future__ import annotations

import argparse
import logging
import subprocess
import sys
from pathlib import Path

from vns.pipeline.dataset_preparation import (
    DatasetPreparationError,
    DatasetPreparationOptions,
    FaissIndexOptions,
    FeatureExtractionOptions,
    load_preparation_config,
    prepare_dataset,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare feature stores and FAISS indexes from a VNS/Atlas tile dataset."
    )
    parser.add_argument(
        "--config",
        default="atlas_local",
        help="Config path or profile name. Default: atlas_local",
    )
    parser.add_argument("--zoom", type=int, help="Override tile zoom for feature extraction.")
    parser.add_argument("--model", help="Override descriptor model name.")
    parser.add_argument("--batch-size", type=int, help="Override feature extraction batch size.")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], help="Override extraction device.")
    parser.add_argument("--index-type", choices=["flat", "ivf"], help="Override FAISS index type.")
    parser.add_argument("--overwrite", action="store_true", help="Recompute feature store if it exists.")
    parser.add_argument("--no-gpu", action="store_true", help="Build FAISS index on CPU.")
    parser.add_argument("--skip-features", action="store_true", help="Skip feature extraction.")
    parser.add_argument("--skip-index", action="store_true", help="Skip FAISS index build.")
    parser.add_argument("--crop-index", action="store_true", help="Also build the crop index.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the planned work without running it.",
    )
    return parser.parse_args()


def build_options(args: argparse.Namespace) -> DatasetPreparationOptions:
    """Convert CLI args to reusable pipeline options."""
    return DatasetPreparationOptions(
        features=FeatureExtractionOptions(
            zoom=args.zoom,
            model_name=args.model,
            batch_size=args.batch_size,
            device=args.device,
            overwrite=args.overwrite,
        ),
        index=FaissIndexOptions(
            index_type=args.index_type,
            use_gpu=not args.no_gpu,
        ),
        skip_features=args.skip_features,
        skip_index=args.skip_index,
        dry_run=args.dry_run,
    )


def build_crop_index_command(args: argparse.Namespace, config_path: Path) -> list[str] | None:
    """Build the optional crop-index command."""
    if args.crop_index:
        cmd = [
            sys.executable,
            str(REPO_ROOT / "scripts" / "build_crop_index.py"),
            "--config",
            str(config_path),
        ]
        if args.device:
            cmd += ["--device", args.device]
        if args.batch_size is not None:
            cmd += ["--batch-size", str(args.batch_size)]
        return cmd
    return None


def _command_text(command: list[str]) -> str:
    return " ".join(command)


def log_plan(args: argparse.Namespace, config_path: Path) -> None:
    """Log the preparation steps without running heavy work."""
    if not args.skip_features:
        logger.info("Would extract tile features using %s", config_path)
    if not args.skip_index:
        logger.info("Would build FAISS index using %s", config_path)
    crop_cmd = build_crop_index_command(args, config_path)
    if crop_cmd:
        logger.info("Would run crop-index command: %s", _command_text(crop_cmd))
    if args.skip_features and args.skip_index and crop_cmd is None:
        logger.info("Nothing to do. All preparation steps are skipped.")


def run_crop_index_command(command: list[str] | None, *, dry_run: bool = False) -> None:
    """Run optional crop-index script."""
    if command is None:
        return
    logger.info("%s", _command_text(command))
    if not dry_run:
        subprocess.run(command, cwd=REPO_ROOT, check=True)


def main() -> None:
    args = parse_args()
    config_path, cfg = load_preparation_config(args.config)

    logger.info("Preparing dataset with config: %s", config_path)
    logger.info("Tile DB: %s", cfg.get("database", {}).get("path", "data/tile_db.sqlite"))
    logger.info("Feature store: %s", cfg.get("features", {}).get("store_path", "data/features.h5"))
    logger.info("FAISS index: %s", cfg.get("matching", {}).get("index_path", "data/faiss.index"))

    if args.dry_run:
        log_plan(args, config_path)
        return

    try:
        prepare_dataset(cfg, build_options(args))
        run_crop_index_command(build_crop_index_command(args, config_path))
        logger.info("Dataset preparation complete.")
    except DatasetPreparationError as exc:
        logger.error("%s", exc)
        sys.exit(1)


if __name__ == "__main__":
    main()
