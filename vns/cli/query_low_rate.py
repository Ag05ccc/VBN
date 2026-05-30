"""CLI for querying a prepared low-rate descriptor/FAISS dataset."""

from __future__ import annotations

import argparse
import copy
import logging
from pathlib import Path
from typing import Any

from PIL import Image

from vns.core.config import load_config, resolve_config_path
from vns.core.geo import haversine_m
from vns.features.descriptor_factory import build_descriptor_extractor
from vns.matching.faiss_index import FaissIndex
from vns.tiles.database import TileDatabase

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Query a prepared low-rate descriptor/FAISS index with one image."
    )
    parser.add_argument("--config", default="atlas_local", help="Config path or profile name.")
    parser.add_argument("--image", required=True, type=Path, help="Tile/camera image to query.")
    parser.add_argument("--top-k", type=int, help="Override top-K retrieval count.")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], help="Override descriptor device.")
    parser.add_argument("--no-gpu", action="store_true", help="Load/query FAISS on CPU.")
    return parser.parse_args()


def query_image(
    *,
    config: str | Path,
    image_path: str | Path,
    top_k: int | None = None,
    device: str | None = None,
    use_gpu: bool = True,
) -> dict[str, Any]:
    """Run descriptor extraction and FAISS retrieval for one query image."""
    config_path = resolve_config_path(config)
    cfg = copy.deepcopy(load_config(config_path))
    if device is not None:
        cfg.setdefault("features", {})["device"] = device

    image_path = Path(image_path)
    if not image_path.exists():
        raise FileNotFoundError(f"Query image not found: {image_path}")

    match_cfg = cfg.get("matching", {})
    top_k = int(top_k or match_cfg.get("top_k", 5))
    index_path = Path(match_cfg.get("index_path", "data/faiss.index"))
    metadata_path = Path(match_cfg.get("metadata_path", "data/faiss_metadata.npy"))

    faiss_index = FaissIndex(use_gpu=use_gpu)
    faiss_index.load(index_path, metadata_path)
    logger.info("Index loaded: %d vectors", faiss_index.ntotal)

    extractor = build_descriptor_extractor(cfg)
    query_img = Image.open(image_path).convert("RGB")
    query_descriptor = extractor.extract_one(query_img)
    matches = faiss_index.query(query_descriptor, top_k=top_k)

    true_location = _true_location_for_image(cfg, image_path)
    if true_location is not None:
        true_lat, true_lon = true_location
        for match in matches:
            match["error_m"] = haversine_m(
                true_lat,
                true_lon,
                match["lat_center"],
                match["lon_center"],
            )

    return {
        "config_path": str(config_path),
        "image_path": str(image_path),
        "top_k": top_k,
        "descriptor_dim": int(query_descriptor.shape[0]),
        "true_location": true_location,
        "matches": matches,
    }


def format_result(result: dict[str, Any]) -> str:
    """Return a compact human-readable retrieval report."""
    lines = [
        f"Config : {result['config_path']}",
        f"Query  : {result['image_path']}",
        f"Dim    : {result['descriptor_dim']}",
    ]
    true_location = result.get("true_location")
    if true_location is not None:
        lines.append(f"Truth  : lat={true_location[0]:.6f} lon={true_location[1]:.6f}")

    lines += [
        "",
        f"Top-{result['top_k']} candidates:",
    ]

    has_error = true_location is not None
    header = f"{'Rank':<5} {'Tile':<8} {'Lat':<12} {'Lon':<12} {'Distance':<10}"
    if has_error:
        header += f" {'Err(m)':<10}"
    lines.append(header)
    lines.append("-" * len(header))

    for match in result["matches"]:
        line = (
            f"{match['rank']:<5} {match['tile_id']:<8} "
            f"{match['lat_center']:<12.6f} {match['lon_center']:<12.6f} "
            f"{match['distance']:<10.4f}"
        )
        if has_error:
            line += f" {match['error_m']:<10.2f}"
        lines.append(line)

    if result["matches"]:
        best = result["matches"][0]
        lines += [
            "",
            f"Best estimate: lat={best['lat_center']:.6f} lon={best['lon_center']:.6f}",
        ]
        if has_error:
            lines.append(f"Error vs truth: {best['error_m']:.2f} m")
    return "\n".join(lines)


def _true_location_for_image(
    cfg: dict[str, Any],
    image_path: Path,
) -> tuple[float, float] | None:
    db_path = Path(cfg.get("database", {}).get("path", "data/tile_db.sqlite"))
    if not db_path.exists():
        return None
    db = TileDatabase(db_path)

    try:
        ty = int(image_path.stem)
        tx = int(image_path.parent.name)
        tz = int(image_path.parent.parent.name)
    except ValueError:
        return _true_location_by_db_path(db, image_path)

    tile = db.get_tile(tz, tx, ty)
    if tile is None:
        return _true_location_by_db_path(db, image_path)
    return float(tile["lat_center"]), float(tile["lon_center"])


def _true_location_by_db_path(
    db: TileDatabase,
    image_path: Path,
) -> tuple[float, float] | None:
    image_str = str(image_path)
    for tile in db.get_all_tiles():
        if str(tile.get("image_path")) == image_str:
            return float(tile["lat_center"]), float(tile["lon_center"])
    return None


def main() -> None:
    args = parse_args()
    result = query_image(
        config=args.config,
        image_path=args.image,
        top_k=args.top_k,
        device=args.device,
        use_gpu=not args.no_gpu,
    )
    print(format_result(result))


if __name__ == "__main__":
    main()
