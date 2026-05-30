"""Deterministic tiny datasets for controlled benchmark runs."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from vns.tiles.database import TileDatabase
from vns.tiles.utils import lat_lon_to_tile, tile_center_lat_lon

TILE_PX = 256


@dataclass(frozen=True)
class GoldenBenchmarkFixture:
    """Paths and metadata for the generated golden tile dataset."""

    root: Path
    db_path: Path
    tiles_dir: Path
    zoom: int
    grid_size: int
    origin_tx: int
    origin_ty: int

    def center_tile_xy(self) -> tuple[int, int]:
        offset = self.grid_size // 2
        return self.origin_tx + offset, self.origin_ty + offset


def build_golden_tile_dataset(
    root: Path | str,
    *,
    zoom: int = 15,
    grid_size: int = 3,
    center_lat: float = 37.7749,
    center_lon: float = -122.4194,
    overwrite: bool = True,
) -> GoldenBenchmarkFixture:
    """
    Build a tiny deterministic tile DB for fast local benchmarks.

    Images are synthetic satellite-like textures. They are not realistic; they
    are intentionally unique and stable so pipeline wiring can be tested before
    camera realism is introduced.
    """
    if grid_size < 2:
        raise ValueError("grid_size must be at least 2")

    root = Path(root)
    tiles_dir = root / "tiles"
    db_path = root / "tile_db.sqlite"
    root.mkdir(parents=True, exist_ok=True)
    tiles_dir.mkdir(parents=True, exist_ok=True)

    if overwrite and db_path.exists():
        db_path.unlink()

    center_tx, center_ty = lat_lon_to_tile(center_lat, center_lon, zoom)
    half = grid_size // 2
    origin_tx = center_tx - half
    origin_ty = center_ty - half

    db = TileDatabase(db_path)
    for ty in range(origin_ty, origin_ty + grid_size):
        for tx in range(origin_tx, origin_tx + grid_size):
            tile_path = tiles_dir / str(zoom) / str(tx) / f"{ty}.png"
            if overwrite or not tile_path.exists():
                tile_path.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(_tile_texture(tx, ty)).save(tile_path)
            lat_c, lon_c = tile_center_lat_lon(tx, ty, zoom)
            db.insert_tile(
                zoom=zoom,
                tx=tx,
                ty=ty,
                lat_center=lat_c,
                lon_center=lon_c,
                image_path=str(tile_path),
            )

    return GoldenBenchmarkFixture(
        root=root,
        db_path=db_path,
        tiles_dir=tiles_dir,
        zoom=zoom,
        grid_size=grid_size,
        origin_tx=origin_tx,
        origin_ty=origin_ty,
    )


def _tile_texture(tx: int, ty: int) -> np.ndarray:
    seed = ((tx * 73_856_093) ^ (ty * 19_349_663)) & 0xFFFF_FFFF
    rng = np.random.default_rng(seed)
    noise = rng.integers(0, 120, size=(TILE_PX, TILE_PX, 3), dtype=np.uint8)

    yy, xx = np.indices((TILE_PX, TILE_PX), dtype=np.int32)
    base = np.empty((TILE_PX, TILE_PX, 3), dtype=np.uint8)
    base[..., 0] = ((xx * 3 + tx * 17) % 256).astype(np.uint8)
    base[..., 1] = ((yy * 5 + ty * 29) % 256).astype(np.uint8)
    base[..., 2] = (((xx + yy) * 2 + tx * 11 + ty * 7) % 256).astype(np.uint8)

    texture = ((base.astype(np.uint16) + noise.astype(np.uint16)) // 2).astype(np.uint8)

    # Add a few deterministic high-contrast landmarks so small crops remain unique.
    for _ in range(8):
        cx = int(rng.integers(12, TILE_PX - 12))
        cy = int(rng.integers(12, TILE_PX - 12))
        radius = int(rng.integers(4, 14))
        color = rng.integers(40, 255, size=3, dtype=np.uint8)
        mask = (xx - cx) ** 2 + (yy - cy) ** 2 <= radius ** 2
        texture[mask] = color

    return texture
