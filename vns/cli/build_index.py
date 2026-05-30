"""CLI for building the tile FAISS index."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from vns.pipeline.dataset_preparation import (
    DatasetPreparationError,
    FaissIndexOptions,
    build_faiss_index,
    load_preparation_config,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build FAISS index from tile features.")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--index-type", choices=["flat", "ivf"])
    parser.add_argument("--db-path", type=Path)
    parser.add_argument("--store-path", type=Path)
    parser.add_argument("--index-path", type=Path)
    parser.add_argument("--metadata-path", type=Path)
    parser.add_argument("--no-gpu", action="store_true", help="Force CPU even if GPU available")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        _, cfg = load_preparation_config(args.config)
        build_faiss_index(
            cfg,
            FaissIndexOptions(
                index_type=args.index_type,
                db_path=args.db_path,
                store_path=args.store_path,
                index_path=args.index_path,
                metadata_path=args.metadata_path,
                use_gpu=not args.no_gpu,
            ),
        )
    except DatasetPreparationError as exc:
        logger.error("%s", exc)
        sys.exit(1)


if __name__ == "__main__":
    main()
