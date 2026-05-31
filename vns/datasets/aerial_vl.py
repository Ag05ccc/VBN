"""AerialVL dataset adapter (layout to CONFIRM on unzip).

Documented convention (to be re-checked once the real archive lands -- it is
still downloading as split zips ``VAL.zip.001 ...``):

* VAL sequences live under a root; each sequence is a directory of frames.
* Frame filenames are ``@``-delimited and embed GT pose, e.g.::

      @1622547890.5@116.3974@39.9087@.png
       |-- UTC ts --| |-- lon --| |-- lat --|

  i.e. ``@<UTCTimeStamp>@<Longitude>@<Latitude>@.png``.
* Each sequence ships a reference map: a ``@small_map@`` and/or ``@large_map@``
  GeoTIFF. The small map is the tighter, query-local reference and is preferred.

Because the exact on-disk nesting is unconfirmed, this adapter is intentionally
tolerant:

* it treats any directory containing ``@``-delimited frame files as a sequence;
* it parses the timestamp/lon/lat positionally but also accepts a lon/lat order
  swap detection heuristic (lat in [-90,90], lon in [-180,180]);
* it locates ``small_map`` / ``large_map`` GeoTIFFs by name substring anywhere
  in (or next to) the sequence directory.

NOTE: confirm the field ORDER (lon-then-lat vs lat-then-lon) and the map naming
against the real VAL data before trusting the first real-run CEP.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from vns.datasets.base import DatasetSequence, RealDataFrame

logger = logging.getLogger(__name__)

_FRAME_EXTS = (".png", ".jpg", ".jpeg", ".tif", ".tiff")
_MAP_EXTS = (".tif", ".tiff", ".png", ".jpg", ".jpeg")
_SMALL_MAP_HINT = "small_map"
_LARGE_MAP_HINT = "large_map"


def _is_frame_file(path: Path) -> bool:
    return (
        path.is_file()
        and path.suffix.lower() in _FRAME_EXTS
        and "@" in path.stem
        and _SMALL_MAP_HINT not in path.stem
        and _LARGE_MAP_HINT not in path.stem
    )


def parse_frame_filename(stem: str) -> tuple[float, float, float] | None:
    """Parse ``@ts@lon@lat@`` -> (timestamp_s, lat, lon), or ``None``.

    Returns lat/lon (not lon/lat) to match :class:`RealDataFrame`. Applies a
    swap heuristic: if the documented "lon" value is a valid latitude and the
    documented "lat" is not, the two are swapped (guards an order mismatch in
    the real data until the layout is confirmed).
    """
    parts = [p for p in stem.split("@") if p != ""]
    if len(parts) < 3:
        return None
    try:
        ts = float(parts[0])
        a = float(parts[1])  # documented: longitude
        b = float(parts[2])  # documented: latitude
    except ValueError:
        return None

    lon, lat = a, b
    # Heuristic: a valid latitude is |.| <= 90; longitude can exceed that.
    if abs(lat) > 90.0 and abs(lon) <= 90.0:
        lat, lon = lon, lat
    return ts, lat, lon


class AerialVLAdapter:
    """Parse an AerialVL VAL root into per-sequence frame runs + small_map ref."""

    name = "aerial_vl"

    def __init__(self, root: str | Path, prefer_large_map: bool = False) -> None:
        self.root = Path(root)
        if not self.root.exists():
            raise FileNotFoundError(f"AerialVL root not found: {self.root}")
        self.prefer_large_map = prefer_large_map
        # AerialVL ships ONE shared reference map for the whole VAL set in a
        # sibling 'geo_referenced_map/' dir (not inside each sequence). Resolve
        # it once so every sequence can fall back to it.
        self._shared_map = self._find_shared_map()

    # -- public API ------------------------------------------------------

    def load_sequences(self) -> list[DatasetSequence]:
        sequences: list[DatasetSequence] = []
        for seq_dir in self._discover_sequence_dirs():
            seq = self._load_sequence(seq_dir)
            if seq is not None and seq.frames:
                sequences.append(seq)
        if not sequences:
            logger.warning(
                "AerialVL: no parseable sequences under %s (layout unconfirmed / "
                "still extracting?)",
                self.root,
            )
        return sequences

    def satellite_map_path(self, sequence: DatasetSequence | None = None) -> Path | None:
        if sequence is not None:
            return sequence.satellite_map_path
        return self._find_map(self.root) or self._shared_map

    def _find_shared_map(self) -> Path | None:
        """Locate AerialVL's shared reference map (sibling ``geo_referenced_map/``).

        The VAL set ships one ``@small_map@``/``@large_map@`` GeoTIFF for the whole
        region under a top-level ``geo_referenced_map/`` dir, not per sequence. We
        find it once (preferring the small/large map per ``prefer_large_map``).
        """
        map_dir = next((d for d in self.root.rglob("geo_referenced_map") if d.is_dir()), None)
        if map_dir is not None:
            hit = self._find_map(map_dir)
            if hit is not None:
                return hit
        hints = (
            (_LARGE_MAP_HINT, _SMALL_MAP_HINT)
            if self.prefer_large_map
            else (_SMALL_MAP_HINT, _LARGE_MAP_HINT)
        )
        for hint in hints:
            hit = next(
                (p for p in self.root.rglob("*")
                 if p.is_file() and p.suffix.lower() in _MAP_EXTS and hint in p.stem.lower()),
                None,
            )
            if hit is not None:
                return hit
        return None

    # -- discovery -------------------------------------------------------

    def _discover_sequence_dirs(self) -> list[Path]:
        """A sequence directory is any directory that directly contains
        ``@``-delimited frame files. Walks the tree so nesting depth is tolerated."""
        seq_dirs: list[Path] = []
        roots = [self.root, *(p for p in self.root.rglob("*") if p.is_dir())]
        for d in roots:
            if any(_is_frame_file(p) for p in d.iterdir()) if d.is_dir() else False:
                seq_dirs.append(d)
        # De-dup + natural sort by name.
        seen: set[Path] = set()
        unique = [d for d in seq_dirs if not (d in seen or seen.add(d))]
        return sorted(unique, key=lambda p: p.as_posix())

    def _load_sequence(self, seq_dir: Path) -> DatasetSequence | None:
        frame_files = sorted(
            (p for p in seq_dir.iterdir() if _is_frame_file(p)),
            key=lambda p: p.name,
        )
        if not frame_files:
            return None
        seq_id = self._sequence_id(seq_dir)

        frames: list[RealDataFrame] = []
        for path in frame_files:
            parsed = parse_frame_filename(path.stem)
            if parsed is None:
                continue
            ts, lat, lon = parsed
            frames.append(
                RealDataFrame(
                    image_path=path,
                    lat=lat,
                    lon=lon,
                    alt_m=None,
                    heading_deg=None,
                    timestamp_s=ts,
                    sequence_id=seq_id,
                    frame_id=path.stem,
                )
            )
        # Order by timestamp when available.
        frames.sort(key=lambda f: (f.timestamp_s if f.timestamp_s is not None else 0.0))

        sat = self._find_map(seq_dir) or self._find_map(seq_dir.parent) or self._shared_map
        return DatasetSequence(
            sequence_id=seq_id,
            dataset_name=self.name,
            frames=tuple(frames),
            satellite_map_path=sat,
            metadata={"source_dir": str(seq_dir)},
        )

    def _sequence_id(self, seq_dir: Path) -> str:
        try:
            rel = seq_dir.relative_to(self.root)
            return rel.as_posix() if rel.as_posix() != "." else seq_dir.name
        except ValueError:
            return seq_dir.name

    def _find_map(self, directory: Path) -> Path | None:
        if not directory.is_dir():
            return None
        hints = (
            (_LARGE_MAP_HINT, _SMALL_MAP_HINT)
            if self.prefer_large_map
            else (_SMALL_MAP_HINT, _LARGE_MAP_HINT)
        )
        for hint in hints:
            hits = sorted(
                p
                for p in directory.iterdir()
                if p.is_file()
                and p.suffix.lower() in _MAP_EXTS
                and hint in p.stem.lower()
            )
            if hits:
                return hits[0]
        return None
