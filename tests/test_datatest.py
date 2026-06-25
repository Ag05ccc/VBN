"""Unit tests for the self-contained DataTest harness (no GPU, no real data).

Covers the only genuinely new logic + the glue contracts:

* ``ortho_tiler.ingest_ortho`` -- geometry, DB insert, idempotency, subwindow.
* ``DataTestConfig.build_cfg`` -- the nested pipeline-config dict it emits.
* ``reference_db.bbox_from_sequence`` -- metadata bbox + AerialVL filename bbox.
* ``runner._subset_frames`` -- smoke subset knobs.

The heavy end-to-end (DINOv3 + FAISS over a real ortho) is exercised by the
manual smoke run, not here.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from vns.datasets.base import DatasetSequence, RealDataFrame
from vns.datatest.config import DataTestConfig
from vns.datatest.ortho_tiler import ingest_ortho
from vns.datatest.reference_db import bbox_from_sequence
from vns.datatest.runner import _subset_frames
from vns.tiles.database import TileDatabase
from vns.tiles.utils import tile_count_for_bbox

# A small AOI + zoom that yields a handful of tiles.
_BBOX = (39.30, 39.33, 30.90, 30.93)  # (lat_min, lat_max, lon_min, lon_max)
_ZOOM = 15


def _make_ortho(path: Path, w: int = 800, h: int = 600) -> Path:
    rng = np.random.default_rng(7)
    arr = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
    Image.fromarray(arr).save(path)
    return path


# ---------------------------------------------------------------------------
# ortho_tiler
# ---------------------------------------------------------------------------


def test_ingest_ortho_inserts_geo_referenced_tiles(tmp_path: Path) -> None:
    ortho = _make_ortho(tmp_path / "satellite.tif")
    db = TileDatabase(tmp_path / "db.sqlite")
    out = tmp_path / "tiles"

    n = ingest_ortho(ortho, _BBOX, _ZOOM, db, out)

    expected_max = tile_count_for_bbox(*_BBOX, _ZOOM)
    assert 1 <= n <= expected_max
    assert db.count(zoom=_ZOOM) == n

    lat_min, lat_max, lon_min, lon_max = _BBOX
    margin = 0.02
    for t in db.get_all_tiles(zoom=_ZOOM):
        # tile center inside the AOI (within a tile-sized margin)
        assert lat_min - margin <= t["lat_center"] <= lat_max + margin
        assert lon_min - margin <= t["lon_center"] <= lon_max + margin
        # tile PNG exists and is 256x256
        p = Path(t["image_path"])
        assert p.exists()
        with Image.open(p) as im:
            assert im.size == (256, 256)


def test_ingest_ortho_is_idempotent(tmp_path: Path) -> None:
    ortho = _make_ortho(tmp_path / "satellite.tif")
    db = TileDatabase(tmp_path / "db.sqlite")
    out = tmp_path / "tiles"

    n1 = ingest_ortho(ortho, _BBOX, _ZOOM, db, out)
    count_after_first = db.count(zoom=_ZOOM)
    n2 = ingest_ortho(ortho, _BBOX, _ZOOM, db, out)  # re-run -> UPSERT, no dupes

    assert n1 == n2
    assert db.count(zoom=_ZOOM) == count_after_first


def test_ingest_ortho_subwindow_is_subset(tmp_path: Path) -> None:
    ortho = _make_ortho(tmp_path / "satellite.tif")
    out = tmp_path / "tiles"

    db_full = TileDatabase(tmp_path / "full.sqlite")
    n_full = ingest_ortho(ortho, _BBOX, _ZOOM, db_full, out)

    db_sub = TileDatabase(tmp_path / "sub.sqlite")
    sub = (39.305, 39.315, 30.905, 30.915)
    n_sub = ingest_ortho(ortho, _BBOX, _ZOOM, db_sub, out, subwindow=sub)

    assert 0 < n_sub <= n_full


def test_ingest_ortho_rejects_bad_bbox(tmp_path: Path) -> None:
    ortho = _make_ortho(tmp_path / "satellite.tif")
    db = TileDatabase(tmp_path / "db.sqlite")
    with pytest.raises(ValueError):
        ingest_ortho(ortho, (39.33, 39.30, 30.90, 30.93), _ZOOM, db, tmp_path / "t")  # lat_max<lat_min


# ---------------------------------------------------------------------------
# DataTestConfig.build_cfg
# ---------------------------------------------------------------------------


def test_build_cfg_shape_and_paths(tmp_path: Path) -> None:
    cfg = DataTestConfig(
        dataset="uav_visloc", sequence_id="03", zoom=15, work_dir=tmp_path / "wd"
    )
    d = cfg.build_cfg(_BBOX)

    assert d["area_of_interest"]["lat_min"] == pytest.approx(39.30)
    assert d["area_of_interest"]["lon_max"] == pytest.approx(30.93)
    assert d["tiles"]["zoom"] == 15
    assert d["features"]["backbone"] == "game4loc"
    assert d["features"]["descriptor"] == "global"
    # all artifact paths live under the work dir
    wd = str((tmp_path / "wd").resolve())
    for key in (d["database"]["path"], d["features"]["store_path"],
                d["matching"]["index_path"], d["matching"]["metadata_path"]):
        assert str(Path(key).resolve()).startswith(wd)


def test_default_work_dir_encodes_dataset_seq_zoom() -> None:
    # dinov3 (no checkpoint) gives the bare work_dir; constructed explicitly
    # because the default descriptor is now game4loc B3-FT.
    cfg = DataTestConfig(
        dataset="uav_visloc", sequence_id="03", zoom=15,
        backbone="dinov3", model="dinov3_vitl16_sat493m",
        descriptor="vlad", checkpoint=None,
    )
    assert cfg.work_dir == Path("data/datatest/uav_visloc_03_z15")


# ---------------------------------------------------------------------------
# bbox_from_sequence
# ---------------------------------------------------------------------------


def _seq(metadata=None, sat=None) -> DatasetSequence:
    return DatasetSequence(
        sequence_id="03",
        dataset_name="uav_visloc",
        frames=(),
        satellite_map_path=sat,
        metadata=metadata or {},
    )


def test_bbox_from_sequence_metadata() -> None:
    seq = _seq(metadata={"bbox": {"lat_min": 1.0, "lat_max": 2.0, "lon_min": 3.0, "lon_max": 4.0}})
    assert bbox_from_sequence(seq) == (1.0, 2.0, 3.0, 4.0)


def test_bbox_from_aerialvl_map_filename(tmp_path: Path) -> None:
    # @small_map@<lon_lt>@<lat_lt>@<lon_rb>@<lat_rb>@.tif  (NW then SE)
    name = "@small_map@120.42114@36.60450@120.45684@36.58686@.tif"
    sat = tmp_path / name
    sat.write_bytes(b"x")
    seq = _seq(sat=sat)
    lat_min, lat_max, lon_min, lon_max = bbox_from_sequence(seq)
    assert (lat_min, lat_max) == pytest.approx((36.58686, 36.60450))
    assert (lon_min, lon_max) == pytest.approx((120.42114, 120.45684))


def test_bbox_from_sequence_raises_without_geo() -> None:
    with pytest.raises(ValueError):
        bbox_from_sequence(_seq())


# ---------------------------------------------------------------------------
# runner._subset_frames
# ---------------------------------------------------------------------------


def _frames(n: int) -> tuple[RealDataFrame, ...]:
    return tuple(
        RealDataFrame(
            image_path=Path(f"{i}.png"),
            lat=39.30 + i * 0.001,
            lon=30.90 + i * 0.001,
            sequence_id="03",
            frame_id=str(i),
        )
        for i in range(n)
    )


def test_subset_frames_stride_and_max() -> None:
    seq = _seq()
    seq = DatasetSequence(sequence_id="03", dataset_name="uav_visloc", frames=_frames(50))
    cfg = DataTestConfig(max_frames=5, frame_stride=3)
    out = _subset_frames(seq, cfg)
    assert len(out.frames) == 5
    # strided then capped: indices 0,3,6,9,12
    assert [f.frame_id for f in out.frames] == ["0", "3", "6", "9", "12"]


def test_subset_frames_bbox_subwindow() -> None:
    seq = DatasetSequence(sequence_id="03", dataset_name="uav_visloc", frames=_frames(50))
    # window keeps only the first few frames (lat/lon increase with index)
    cfg = DataTestConfig(bbox_subwindow=(39.30, 39.305, 30.90, 30.905))
    out = _subset_frames(seq, cfg)
    assert 0 < len(out.frames) < 50
    for f in out.frames:
        assert 39.30 <= f.lat <= 39.305


def test_subset_frames_empty_raises() -> None:
    seq = DatasetSequence(sequence_id="03", dataset_name="uav_visloc", frames=_frames(10))
    cfg = DataTestConfig(bbox_subwindow=(0.0, 0.001, 0.0, 0.001))  # excludes all
    with pytest.raises(ValueError):
        _subset_frames(seq, cfg)
