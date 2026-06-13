"""Tests for vns.datatest.reality_audit (the standing map<->reality check)."""

import csv

from PIL import Image

from vns.datasets.uav_visloc import UAVVisLocAdapter
from vns.datatest.reality_audit import audit_sequence


def _make_root(tmp_path, frame_lats):
    root = tmp_path / "ds"
    aoi = root / "03"
    drone = aoi / "drone"
    drone.mkdir(parents=True)
    Image.new("RGB", (800, 800), (80, 110, 80)).save(aoi / "satellite03.tif")
    with open(root / "satellite_coordinates_range.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["mapname", "LT_lat_map", "LT_lon_map", "RB_lat_map", "RB_lon_map"])
        w.writerow(["satellite03.tif", 32.36, 119.80, 32.29, 119.90])
    with open(aoi / "03.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["num", "filename", "date", "lat", "lon", "height", "Omega", "Kappa", "Phi1", "Phi2"])
        for i, lat in enumerate(frame_lats, 1):
            name = f"03_{i:04d}.JPG"
            Image.new("RGB", (320, 240), (90, 90, 60)).save(drone / name)
            w.writerow([i, name, "2018-10-23T08:00:00", lat, 119.85, 450.0, 0, 0, 0, 0])
    return root


def test_audit_clean_sequence(tmp_path):
    root = _make_root(tmp_path, [32.30, 32.32, 32.34])
    seq = UAVVisLocAdapter(root).load_sequences()[0]
    out = audit_sequence(seq, n_samples=2, out_dir=tmp_path / "audit")
    assert out["gt_containment"] == 1.0
    assert out["problems"] == []
    assert (tmp_path / "audit" / "reality_audit_uav_visloc_03.png").exists()


def test_audit_flags_gt_outside_bbox(tmp_path):
    # two frames far north of the map bbox -> containment must drop and be flagged
    root = _make_root(tmp_path, [32.30, 33.50, 33.60])
    seq = UAVVisLocAdapter(root).load_sequences()[0]
    out = audit_sequence(seq, n_samples=2, out_dir=tmp_path / "audit")
    assert out["gt_containment"] < 0.99
    assert any("bbox" in p for p in out["problems"])


def test_audit_reports_missing_map(tmp_path):
    root = _make_root(tmp_path, [32.30])
    (root / "03" / "satellite03.tif").unlink()
    seq = UAVVisLocAdapter(root).load_sequences()[0]
    out = audit_sequence(seq, n_samples=1, out_dir=tmp_path / "audit")
    assert any("map missing" in p for p in out["problems"])
