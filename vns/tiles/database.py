"""SQLite tile database — stores tile metadata indexed by GPS coordinates."""

from __future__ import annotations

import sqlite3
import logging
from pathlib import Path
from contextlib import contextmanager

logger = logging.getLogger(__name__)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS tiles (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    zoom        INTEGER NOT NULL,
    tx          INTEGER NOT NULL,
    ty          INTEGER NOT NULL,
    lat_center  REAL NOT NULL,
    lon_center  REAL NOT NULL,
    image_path  TEXT NOT NULL,
    has_features INTEGER NOT NULL DEFAULT 0,
    UNIQUE(zoom, tx, ty)
);
CREATE INDEX IF NOT EXISTS idx_lat_lon ON tiles (lat_center, lon_center);
CREATE INDEX IF NOT EXISTS idx_zoom    ON tiles (zoom);
"""


class TileDatabase:
    """Lightweight SQLite store for tile metadata."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _conn(self):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._conn() as conn:
            conn.executescript(_SCHEMA)

    # ------------------------------------------------------------------
    # Write

    def insert_tile(
        self,
        zoom: int,
        tx: int,
        ty: int,
        lat_center: float,
        lon_center: float,
        image_path: str,
    ) -> int:
        """Insert or replace a tile record. Returns its row id."""
        with self._conn() as conn:
            cur = conn.execute(
                """
                INSERT INTO tiles (zoom, tx, ty, lat_center, lon_center, image_path)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(zoom, tx, ty) DO UPDATE SET
                    lat_center = excluded.lat_center,
                    lon_center = excluded.lon_center,
                    image_path = excluded.image_path
                """,
                (zoom, tx, ty, lat_center, lon_center, image_path),
            )
            return cur.lastrowid

    def insert_tiles(self, tiles: list[dict]) -> int:
        """Bulk insert from download_tiles() output. Returns count inserted."""
        with self._conn() as conn:
            conn.executemany(
                """
                INSERT INTO tiles (zoom, tx, ty, lat_center, lon_center, image_path)
                VALUES (:zoom, :tx, :ty, :lat_center, :lon_center, :image_path)
                ON CONFLICT(zoom, tx, ty) DO UPDATE SET
                    lat_center = excluded.lat_center,
                    lon_center = excluded.lon_center,
                    image_path = excluded.image_path
                """,
                tiles,
            )
            return len(tiles)

    def mark_features_extracted(self, tile_id: int) -> None:
        with self._conn() as conn:
            conn.execute(
                "UPDATE tiles SET has_features = 1 WHERE id = ?", (tile_id,)
            )

    def mark_features_extracted_bulk(self, tile_ids: list[int]) -> None:
        with self._conn() as conn:
            conn.executemany(
                "UPDATE tiles SET has_features = 1 WHERE id = ?",
                [(tid,) for tid in tile_ids],
            )

    # ------------------------------------------------------------------
    # Read

    def get_tile(self, zoom: int, tx: int, ty: int) -> dict | None:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM tiles WHERE zoom=? AND tx=? AND ty=?",
                (zoom, tx, ty),
            ).fetchone()
            return dict(row) if row else None

    def get_tile_by_id(self, tile_id: int) -> dict | None:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM tiles WHERE id=?", (tile_id,)
            ).fetchone()
            return dict(row) if row else None

    def get_all_tiles(self, zoom: int | None = None) -> list[dict]:
        with self._conn() as conn:
            if zoom is not None:
                rows = conn.execute(
                    "SELECT * FROM tiles WHERE zoom=? ORDER BY id", (zoom,)
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM tiles ORDER BY id").fetchall()
            return [dict(r) for r in rows]

    def get_tiles_without_features(self, zoom: int | None = None) -> list[dict]:
        with self._conn() as conn:
            if zoom is not None:
                rows = conn.execute(
                    "SELECT * FROM tiles WHERE has_features=0 AND zoom=? ORDER BY id",
                    (zoom,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM tiles WHERE has_features=0 ORDER BY id"
                ).fetchall()
            return [dict(r) for r in rows]

    def nearest_tiles(
        self,
        lat: float,
        lon: float,
        zoom: int,
        k: int = 10,
    ) -> list[dict]:
        """Return k tiles closest to (lat, lon) by Euclidean distance in degrees."""
        with self._conn() as conn:
            rows = conn.execute(
                """
                SELECT *, ((lat_center - ?) * (lat_center - ?) +
                           (lon_center - ?) * (lon_center - ?)) AS dist2
                FROM tiles
                WHERE zoom = ?
                ORDER BY dist2
                LIMIT ?
                """,
                (lat, lat, lon, lon, zoom, k),
            ).fetchall()
            return [dict(r) for r in rows]

    def count(self, zoom: int | None = None) -> int:
        with self._conn() as conn:
            if zoom is not None:
                return conn.execute(
                    "SELECT COUNT(*) FROM tiles WHERE zoom=?", (zoom,)
                ).fetchone()[0]
            return conn.execute("SELECT COUNT(*) FROM tiles").fetchone()[0]
