"""UAV-VisLoc dataset adapter (format CONFIRMED).

On-disk layout (per the download report)::

    <root>/
        satellite_coordinates_range.csv        # bbox of each AOI's map
        01/ 02/ ... 11/                         # one folder per AOI
            drone/
                01_0001.JPG  01_0002.JPG ...    # captured frames
            satellite01.tif                     # Google-Maps ortho (~0.3 m/px)
            01.csv                              # per-frame ground truth

The per-AOI ``NN.csv`` columns vary slightly by release; both are parsed
case-insensitively and tolerant of minor renames:

    * sample/full release: ``num, filename, date, lat, lon, height, Omega, Kappa, Phi1, Phi2``
    * documented short form: ``filename, latitude, longitude, height, Phi, date``

``height`` is the capture altitude in metres. Heading: the short form ships a
bare ``Phi`` (compass heading); the sample/full release ships the photogrammetric
``Omega/Kappa/Phi1/Phi2`` triplet, which is NOT a simple compass yaw, so
``heading_deg`` resolves to ``None`` (then defaults to 0.0 downstream). Heading is
not load-bearing for FAISS retrieval; only the render-based LightGlue-verify path
is heading-sensitive.

The dataset-level range file may be named ``satellite_coordinates_range.csv`` OR
``satellite_ coordinates_range.csv`` (note the SPACE in the real release) and its
corner columns may be ``lat_min/lat_max/lon_min/lon_max`` OR the photogrammetric
``LT_lat_map/LT_lon_map/RB_lat_map/RB_lon_map`` (LT = NW corner, RB = SE corner).
Both spellings are handled.

This adapter is deliberately tolerant: it locates ``drone/`` frames, the
``satelliteNN.tif`` ortho, and the ``NN.csv`` GT robustly, so a partially
extracted archive still parses whatever AOIs are present.
"""

from __future__ import annotations

import csv
import logging
from pathlib import Path
from typing import Any

from vns.datasets.base import DatasetSequence, RealDataFrame

logger = logging.getLogger(__name__)

# Column aliases (lower-cased) -> canonical field. UAV-VisLoc ships the first
# alias in each group; the rest guard against minor dataset/version renames.
_FILENAME_KEYS = ("filename", "file", "image", "name")
_LAT_KEYS = ("latitude", "lat")
_LON_KEYS = ("longitude", "lon", "lng", "long")
_ALT_KEYS = ("height", "altitude", "alt", "alt_m", "relativealtitude")
_HEADING_KEYS = ("phi", "heading", "yaw", "heading_deg")

_RANGE_FILENAME = "satellite_coordinates_range.csv"
# The real release names it "satellite_ coordinates_range.csv" (note the SPACE);
# match tolerantly while preferring the documented exact name.
_RANGE_GLOB = "satellite*coordinates*range*.csv"


def _is_range_csv(name: str) -> bool:
    """True for any spelling of the dataset-level range file."""
    return "coordinates_range" in name.lower().replace(" ", "")


def _pick(row: dict[str, str], keys: tuple[str, ...]) -> str | None:
    """Case-insensitive lookup of the first present column among ``keys``."""
    lowered = {k.strip().lower(): v for k, v in row.items() if k is not None}
    for key in keys:
        if key in lowered and lowered[key] not in (None, ""):
            return lowered[key]
    return None


def _to_float(value: str | None) -> float | None:
    if value is None:
        return None
    try:
        return float(str(value).strip())
    except (TypeError, ValueError):
        return None


class UAVVisLocAdapter:
    """Parse a UAV-VisLoc dataset root into per-AOI sequences."""

    name = "uav_visloc"

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        if not self.root.exists():
            raise FileNotFoundError(f"UAV-VisLoc root not found: {self.root}")
        self._range = self._load_range_csv()

    # -- public API ------------------------------------------------------

    def load_sequences(self) -> list[DatasetSequence]:
        sequences: list[DatasetSequence] = []
        for aoi_dir in self._discover_aoi_dirs():
            seq = self._load_aoi(aoi_dir)
            if seq is not None and seq.frames:
                sequences.append(seq)
        if not sequences:
            logger.warning("UAV-VisLoc: no parseable AOI sequences under %s", self.root)
        return sequences

    def satellite_map_path(self, sequence: DatasetSequence | None = None) -> Path | None:
        if sequence is not None:
            return sequence.satellite_map_path
        # No single dataset-level map: UAV-VisLoc ships one ortho per AOI.
        return None

    # -- discovery -------------------------------------------------------

    def _discover_aoi_dirs(self) -> list[Path]:
        """AOI folders are the immediate child dirs that contain an NN.csv and a
        drone/ subfolder. Sorted naturally (01, 02, ... 11)."""
        candidates = []
        for child in sorted(self.root.iterdir(), key=lambda p: p.name):
            if not child.is_dir():
                continue
            if self._find_gt_csv(child) is not None and (child / "drone").is_dir():
                candidates.append(child)
        return candidates

    @staticmethod
    def _find_gt_csv(aoi_dir: Path) -> Path | None:
        """The per-AOI GT csv is named after the AOI (e.g. 03.csv). Fall back to
        the single non-range CSV in the folder if the name differs."""
        named = aoi_dir / f"{aoi_dir.name}.csv"
        if named.exists():
            return named
        csvs = [
            p
            for p in aoi_dir.glob("*.csv")
            if not _is_range_csv(p.name)
        ]
        return csvs[0] if len(csvs) == 1 else (csvs[0] if csvs else None)

    @staticmethod
    def _find_satellite(aoi_dir: Path) -> Path | None:
        """Locate satelliteNN.tif (tolerant of extension/casing).

        Regression guard (P09 lesson): some AOIs ship the ortho as MULTIPLE
        partial files (e.g. ``satellite09_01-01.tif`` ... a 2x2 mosaic) while
        the range CSV georeferences the FULL area. Silently picking the first
        hit stretched one quadrant over the whole bbox and broke every P09
        benchmark. An exact-named single file (``satellite{NN}.*``) is always
        trusted; an ambiguous multi-file fallback now refuses loudly (the AOI
        is listed map-less) instead of returning a wrong map.
        """
        exts = (".tif", ".tiff", ".png", ".jpg", ".jpeg")
        for pattern in (f"satellite{aoi_dir.name}.*", "satellite*.*", "*.tif", "*.tiff"):
            hits = sorted(
                p
                for p in aoi_dir.glob(pattern)
                if p.is_file() and p.suffix.lower() in exts
            )
            if not hits:
                continue
            if len(hits) > 1:
                logger.error(
                    "UAV-VisLoc AOI %s: %d satellite map candidates match %r (%s) -- "
                    "this looks like a multipart mosaic; refusing to guess. Stitch them "
                    "into a single satellite%s.tif spanning the range-CSV bbox "
                    "(see tests/_artifacts/clx_p09_stitch.py) and re-run.",
                    aoi_dir.name, len(hits), pattern,
                    ", ".join(p.name for p in hits),
                    aoi_dir.name,
                )
                return None
            UAVVisLocAdapter._warn_if_degenerate(hits[0])
            return hits[0]
        return None

    @staticmethod
    def _warn_if_degenerate(map_path: Path) -> None:
        """Flag suspiciously small map files (P07 ships a 2 MB stub whose tiling
        yields 0 tiles). Header-only check; never blocks."""
        try:
            from PIL import Image

            Image.MAX_IMAGE_PIXELS = None  # orthos are ~1e9 px; same setting as the tiler
            with Image.open(map_path) as im:
                w, h = im.size
            size_mb = map_path.stat().st_size / 1e6
            if min(w, h) < 512:
                logger.warning(
                    "UAV-VisLoc map %s looks degenerate (%dx%d px, %.1f MB) -- "
                    "likely a broken/incomplete release file; tiling will under-produce.",
                    map_path, w, h, size_mb,
                )
        except Exception as exc:  # pragma: no cover - unreadable header
            logger.warning("UAV-VisLoc map %s could not be probed: %s", map_path, exc)

    # -- parsing ---------------------------------------------------------

    def _load_aoi(self, aoi_dir: Path) -> DatasetSequence | None:
        gt_csv = self._find_gt_csv(aoi_dir)
        if gt_csv is None:
            return None
        sat = self._find_satellite(aoi_dir)
        drone_dir = aoi_dir / "drone"
        seq_id = aoi_dir.name

        frames: list[RealDataFrame] = []
        with gt_csv.open("r", encoding="utf-8-sig", newline="") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                fname = _pick(row, _FILENAME_KEYS)
                lat = _to_float(_pick(row, _LAT_KEYS))
                lon = _to_float(_pick(row, _LON_KEYS))
                if fname is None or lat is None or lon is None:
                    continue
                image_path = self._resolve_image(drone_dir, aoi_dir, fname)
                frames.append(
                    RealDataFrame(
                        image_path=image_path,
                        lat=lat,
                        lon=lon,
                        alt_m=_to_float(_pick(row, _ALT_KEYS)),
                        heading_deg=_to_float(_pick(row, _HEADING_KEYS)),
                        timestamp_s=None,
                        sequence_id=seq_id,
                        frame_id=Path(fname).stem,
                    )
                )

        metadata: dict[str, Any] = {"gt_csv": str(gt_csv), "aoi": seq_id}
        if seq_id in self._range:
            metadata["bbox"] = self._range[seq_id]
        return DatasetSequence(
            sequence_id=seq_id,
            dataset_name=self.name,
            frames=tuple(frames),
            satellite_map_path=sat,
            metadata=metadata,
        )

    @staticmethod
    def _resolve_image(drone_dir: Path, aoi_dir: Path, fname: str) -> Path:
        """Resolve a CSV filename to a real path. Frames live under drone/; the
        CSV may store a bare name or a relative path."""
        name = Path(fname).name
        for base in (drone_dir, aoi_dir):
            cand = base / name
            if cand.exists():
                return cand
        # Tolerant fallback: glob by stem (extension/casing may differ).
        stem = Path(fname).stem
        for base in (drone_dir, aoi_dir):
            hits = sorted(base.glob(f"{stem}.*")) if base.is_dir() else []
            if hits:
                return hits[0]
        # Best-effort default (under drone/); the runner skips unreadable frames.
        return drone_dir / name

    def _load_range_csv(self) -> dict[str, dict[str, float]]:
        """Parse satellite_coordinates_range.csv -> {aoi_id: bbox dict}.

        Tolerant of the exact column names; recognises lat/lon min/max in any of
        the common spellings. Returns ``{}`` when the file is absent (still
        downloading) so the adapter degrades gracefully.
        """
        path = self.root / _RANGE_FILENAME
        if not path.exists():
            # Real release uses a space ("satellite_ coordinates_range.csv");
            # fall back to a tolerant glob.
            path = next(iter(sorted(self.root.glob(_RANGE_GLOB))), None)
        if path is None or not path.exists():
            return {}
        out: dict[str, dict[str, float]] = {}
        with path.open("r", encoding="utf-8-sig", newline="") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                aoi = _pick(row, ("mapname", "map", "name", "id", "aoi", "satellite"))
                if aoi is None:
                    continue
                aoi_id = Path(str(aoi)).stem.replace("satellite", "").strip() or str(aoi).strip()
                # LT = left-top (NW corner: lat_max, lon_min);
                # RB = right-bottom (SE corner: lat_min, lon_max).
                bbox = {
                    "lat_min": _to_float(_pick(row, ("lat_min", "latmin", "min_lat", "south", "rb_lat_map"))),
                    "lat_max": _to_float(_pick(row, ("lat_max", "latmax", "max_lat", "north", "lt_lat_map"))),
                    "lon_min": _to_float(_pick(row, ("lon_min", "lonmin", "min_lon", "west", "lt_lon_map"))),
                    "lon_max": _to_float(_pick(row, ("lon_max", "lonmax", "max_lon", "east", "rb_lon_map"))),
                }
                if all(v is not None for v in bbox.values()):
                    out[aoi_id] = bbox  # type: ignore[assignment]
        return out
