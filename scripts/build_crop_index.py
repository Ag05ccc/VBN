#!/usr/bin/env python3
"""
Build a multi-scale overlapping crop database from the tile mosaic.

Generates dense overlapping crops at multiple scales (matching different
camera altitudes), extracts DINOv2 embeddings, and builds a FAISS index.

This replaces the 80-tile index with ~1400 overlapping crops so that
camera frames always have a close match in the database.

Usage:
    python scripts/build_crop_index.py
    python scripts/build_crop_index.py --scales 150,224,300 --overlap 0.5
"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent.parent))

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)-8s  %(message)s",
                    datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)


def parse_args():
    p = argparse.ArgumentParser(description="Build multi-scale crop FAISS index")
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--scales", default="128,192,256",
                   help="Comma-separated crop sizes in pixels (default: 128,192,256)")
    p.add_argument("--overlap", type=float, default=0.5,
                   help="Overlap fraction between crops (default: 0.5 = 50%%)")
    p.add_argument("--min-coverage", type=float, default=0.7,
                   help="Skip crops with less than this fraction inside mosaic")
    p.add_argument("--device", default="auto")
    p.add_argument("--batch-size", type=int, default=32)
    return p.parse_args()


def main():
    args = parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    crop_sizes = [int(s) for s in args.scales.split(",")]

    # ── Build mosaic ──────────────────────────────────────────────────
    from vns.tiles.database import TileDatabase
    from vns.simulation.mosaic import TileMosaic

    db = TileDatabase(cfg["database"]["path"])
    mosaic = TileMosaic.build(db, zoom=cfg["tiles"]["zoom"])
    logger.info("Mosaic: %d x %d px, GSD=%.3f m/px", mosaic.width, mosaic.height, mosaic.gsd_m)

    # ── Generate crops ────────────────────────────────────────────────
    crops_dir = Path("data/crops")
    crops_dir.mkdir(parents=True, exist_ok=True)

    all_crops = []  # list of dicts: {id, crop_size_px, lat, lon, path}

    crop_id = 0
    for crop_px in crop_sizes:
        stride = max(1, int(crop_px * (1.0 - args.overlap)))
        crop_m = crop_px * mosaic.gsd_m

        n_cols = (mosaic.width - crop_px) // stride + 1
        n_rows = (mosaic.height - crop_px) // stride + 1

        scale_dir = crops_dir / f"{crop_px}px"
        scale_dir.mkdir(exist_ok=True)

        count = 0
        for row in range(n_rows):
            for col in range(n_cols):
                px_x = col * stride
                px_y = row * stride

                # Check how much of the crop is inside mosaic
                x1 = min(px_x + crop_px, mosaic.width)
                y1 = min(px_y + crop_px, mosaic.height)
                actual_w = x1 - px_x
                actual_h = y1 - px_y
                coverage = (actual_w * actual_h) / (crop_px * crop_px)
                if coverage < args.min_coverage:
                    continue

                # Extract crop
                patch = mosaic.image[px_y:y1, px_x:x1]
                if patch.shape[0] != crop_px or patch.shape[1] != crop_px:
                    padded = np.zeros((crop_px, crop_px, 3), dtype=np.uint8)
                    padded[:patch.shape[0], :patch.shape[1]] = patch
                    patch = padded

                # Center lat/lon
                center_px_x = px_x + crop_px / 2
                center_px_y = px_y + crop_px / 2
                lat, lon = mosaic.pixel_to_latlon(center_px_x, center_px_y)

                # Save crop image
                img_path = str(scale_dir / f"{col}_{row}.png")
                Image.fromarray(patch).save(img_path)

                crop_id += 1
                all_crops.append({
                    "id": crop_id,
                    "crop_size_px": crop_px,
                    "crop_size_m": crop_m,
                    "lat_center": lat,
                    "lon_center": lon,
                    "image_path": img_path,
                    "px_x": px_x,
                    "px_y": px_y,
                })
                count += 1

        logger.info("  Scale %dpx (%.0fm): %d crops (stride=%d, grid=%dx%d)",
                    crop_px, crop_m, count, stride, n_cols, n_rows)

    logger.info("Total crops: %d", len(all_crops))

    # ── Extract DINOv2 features ───────────────────────────────────────
    logger.info("Extracting DINOv2 features for %d crops ...", len(all_crops))

    feat_cfg = cfg.get("features", {})
    model_name = feat_cfg.get("model", "dinov2_vitb14")

    from vns.features.extractor import DINOv2Extractor
    extractor = DINOv2Extractor(
        model_name=model_name,
        device=args.device,
        batch_size=args.batch_size,
    )

    image_paths = [c["image_path"] for c in all_crops]
    embeddings = extractor.extract_files(image_paths, progress=True)
    logger.info("Extracted %d embeddings (dim=%d)", len(embeddings), embeddings.shape[1])

    # ── Save features ─────────────────────────────────────────────────
    from vns.features.store import FeatureStore
    store_path = Path("data/crop_features.h5")
    store = FeatureStore(store_path)
    crop_ids = [c["id"] for c in all_crops]
    store.save(embeddings, crop_ids, overwrite=True)

    # ── Build FAISS index ─────────────────────────────────────────────
    logger.info("Building FAISS index ...")
    from vns.matching.faiss_index import FaissIndex

    lat_centers = np.array([c["lat_center"] for c in all_crops], dtype=np.float64)
    lon_centers = np.array([c["lon_center"] for c in all_crops], dtype=np.float64)
    crop_ids_arr = np.array(crop_ids, dtype=np.int64)

    index = FaissIndex(index_type="flat", use_gpu=True)
    index.build(embeddings, crop_ids_arr, lat_centers, lon_centers)

    index_path = Path("data/crop_faiss.index")
    meta_path = Path("data/crop_faiss_metadata.npy")
    index.save(index_path, meta_path)

    # ── Save crop metadata for viz lookups ────────────────────────────
    crop_meta_path = Path("data/crop_metadata.npy")
    np.save(str(crop_meta_path), {c["id"]: c for c in all_crops}, allow_pickle=True)
    logger.info("Saved crop metadata → %s", crop_meta_path)

    # ── Summary ───────────────────────────────────────────────────────
    logger.info("\n── Crop Index Summary ──────────────────────────")
    logger.info("  Scales         : %s px", crop_sizes)
    logger.info("  Overlap        : %.0f%%", args.overlap * 100)
    logger.info("  Total crops    : %d", len(all_crops))
    logger.info("  Embedding dim  : %d", embeddings.shape[1])
    logger.info("  Index          : %s", index_path)
    logger.info("  Metadata       : %s", meta_path)
    logger.info("  Crop images    : %s", crops_dir)
    logger.info("")
    logger.info("To use in simulation:")
    logger.info("  python scripts/run_jsbsim_loop.py --viz --no-attitude-warp --use-crops")


if __name__ == "__main__":
    main()
