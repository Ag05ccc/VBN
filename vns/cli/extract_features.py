"""CLI for extracting tile features."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from vns.pipeline.dataset_preparation import (
    DatasetPreparationError,
    FeatureExtractionOptions,
    extract_tile_features,
    load_preparation_config,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract DINOv2 features for tile DB.")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--zoom", type=int)
    parser.add_argument("--model", help="DINOv2 model name (e.g. dinov2_vitb14)")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--db-path", type=Path)
    parser.add_argument("--store-path", type=Path)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        _, cfg = load_preparation_config(args.config)
        extract_tile_features(
            cfg,
            FeatureExtractionOptions(
                zoom=args.zoom,
                model_name=args.model,
                batch_size=args.batch_size,
                device=args.device,
                db_path=args.db_path,
                store_path=args.store_path,
                overwrite=args.overwrite,
            ),
        )
    except DatasetPreparationError as exc:
        logger.error("%s", exc)
        sys.exit(1)


if __name__ == "__main__":
    main()
