"""Regression guard tests for UAVVisLocAdapter._find_satellite (P09 lesson):
a multipart mosaic must never be silently reduced to its first quadrant, and
degenerate stub maps (P07) must be flagged."""

import logging

import pytest
from PIL import Image

from vns.datasets.uav_visloc import UAVVisLocAdapter


def _img(path, size=(600, 600)):
    Image.new("RGB", size, (90, 120, 90)).save(path)


def _aoi(tmp_path, name="09"):
    d = tmp_path / name
    d.mkdir()
    return d


def test_exact_named_single_map_is_used(tmp_path):
    aoi = _aoi(tmp_path)
    _img(aoi / "satellite09.tif")
    assert UAVVisLocAdapter._find_satellite(aoi) == aoi / "satellite09.tif"


def test_multipart_mosaic_refused_loudly(tmp_path, caplog):
    aoi = _aoi(tmp_path)
    for q in ("01-01", "01-02", "02-01", "02-02"):
        _img(aoi / f"satellite09_{q}.tif")
    with caplog.at_level(logging.ERROR):
        assert UAVVisLocAdapter._find_satellite(aoi) is None
    assert any("multipart mosaic" in r.message for r in caplog.records)


def test_stitched_mosaic_wins_over_quadrants(tmp_path):
    aoi = _aoi(tmp_path)
    for q in ("01-01", "01-02", "02-01", "02-02"):
        _img(aoi / f"satellite09_{q}.tif")
    _img(aoi / "satellite09.tif")
    assert UAVVisLocAdapter._find_satellite(aoi) == aoi / "satellite09.tif"


def test_degenerate_stub_warns(tmp_path, caplog):
    aoi = _aoi(tmp_path, "07")
    _img(aoi / "satellite07.tif", size=(170, 300))  # P07-style stub
    with caplog.at_level(logging.WARNING):
        found = UAVVisLocAdapter._find_satellite(aoi)
    assert found == aoi / "satellite07.tif"  # still returned -- visible, not blocking
    assert any("degenerate" in r.message for r in caplog.records)


def test_healthy_map_no_warning(tmp_path, caplog):
    aoi = _aoi(tmp_path, "03")
    _img(aoi / "satellite03.tif", size=(600, 600))
    with caplog.at_level(logging.WARNING):
        UAVVisLocAdapter._find_satellite(aoi)
    assert not any("degenerate" in r.message for r in caplog.records)


def test_no_map_returns_none(tmp_path):
    aoi = _aoi(tmp_path, "05")
    assert UAVVisLocAdapter._find_satellite(aoi) is None
