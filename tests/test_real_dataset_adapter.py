"""Unit tests for the Track-B real-data dataset adapters + RealImageFrameSource.

These tests build a TINY SYNTHETIC fixture on disk (a fake UAV-VisLoc AOI: a
couple of generated drone images + an NN.csv in the documented column format +
a satellite reference image + satellite_coordinates_range.csv) and an AerialVL
fixture (a couple of @ts@lon@lat@ frames + a small_map). They prove the adapters
parse (image, lat, lon, heading) correctly and that RealImageFrameSource serves
the right image per pose -- all WITHOUT the real datasets (still downloading).
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from vns.communication.messages import NavigationState
from vns.datasets.aerial_vl import AerialVLAdapter, parse_frame_filename
from vns.datasets.base import (
    DatasetSequence,
    RealDataFrame,
    frame_to_nav_state,
    frames_to_nav_states,
)
from vns.datasets.uav_visloc import UAVVisLocAdapter
from vns.simulation.frame_source import FrameSource, RealImageFrameSource


# ---------------------------------------------------------------------------
# Fixture builders
# ---------------------------------------------------------------------------

# Three GT poses for the fake AOI "03".
_UAV_GT = [
    ("03_0001.JPG", 39.3100, 30.9100, 220.0, 12.5),
    ("03_0002.JPG", 39.3110, 30.9120, 221.0, 95.0),
    ("03_0003.JPG", 39.3120, 30.9140, 219.5, 270.0),
]


def _gen_image(path: Path, seed: int, size: int = 64) -> None:
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 256, size=(size, size, 3), dtype=np.uint8)
    Image.fromarray(arr).save(path)


def _make_uav_visloc_fixture(root: Path) -> Path:
    """Build a fake UAV-VisLoc root with one AOI (03) in the documented layout."""
    aoi = root / "03"
    drone = aoi / "drone"
    drone.mkdir(parents=True)

    for i, (fname, *_rest) in enumerate(_UAV_GT):
        _gen_image(drone / fname, seed=i)

    # satellite03.tif reference (a real image; .tif via PIL).
    _gen_image(aoi / "satellite03.tif", seed=100, size=256)

    # Per-AOI GT csv: filename, latitude, longitude, height, Phi, date.
    with (aoi / "03.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["filename", "latitude", "longitude", "height", "Phi", "date"])
        for fname, lat, lon, h, phi in _UAV_GT:
            w.writerow([fname, lat, lon, h, phi, "2023-01-01"])

    # Dataset-root satellite_coordinates_range.csv.
    with (root / "satellite_coordinates_range.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["mapname", "lat_min", "lat_max", "lon_min", "lon_max"])
        w.writerow(["satellite03", 39.30, 39.33, 30.90, 30.92])
    return root


def _make_aerial_vl_fixture(root: Path) -> Path:
    """Build a fake AerialVL VAL sequence: @ts@lon@lat@ frames + a small_map."""
    seq = root / "VAL" / "seq01"
    seq.mkdir(parents=True)
    # @ts@lon@lat@.png  (documented order: lon then lat)
    frames = [
        ("@1000.0@30.9100@39.3100@.png", 39.3100, 30.9100),
        ("@1001.0@30.9120@39.3110@.png", 39.3110, 30.9120),
    ]
    for i, (fname, *_r) in enumerate(frames):
        _gen_image(seq / fname, seed=200 + i)
    _gen_image(seq / "@small_map@.tif", seed=300, size=256)
    return root


# ---------------------------------------------------------------------------
# UAV-VisLoc adapter
# ---------------------------------------------------------------------------


def test_uav_visloc_parses_pose_fields(tmp_path: Path) -> None:
    root = _make_uav_visloc_fixture(tmp_path / "uav")
    adapter = UAVVisLocAdapter(root)
    sequences = adapter.load_sequences()

    assert len(sequences) == 1
    seq = sequences[0]
    assert seq.dataset_name == "uav_visloc"
    assert seq.sequence_id == "03"
    assert len(seq.frames) == 3

    f0 = seq.frames[0]
    assert f0.frame_id == "03_0001"
    assert f0.lat == pytest.approx(39.3100)
    assert f0.lon == pytest.approx(30.9100)
    assert f0.alt_m == pytest.approx(220.0)
    assert f0.heading_deg == pytest.approx(12.5)  # Phi -> heading
    assert f0.image_path.exists()

    # Reference satellite + bbox metadata resolved.
    assert seq.satellite_map_path is not None and seq.satellite_map_path.name == "satellite03.tif"
    assert adapter.satellite_map_path(seq) == seq.satellite_map_path
    assert seq.metadata["bbox"]["lat_min"] == pytest.approx(39.30)


def test_uav_visloc_missing_range_csv_degrades(tmp_path: Path) -> None:
    root = _make_uav_visloc_fixture(tmp_path / "uav")
    (root / "satellite_coordinates_range.csv").unlink()
    adapter = UAVVisLocAdapter(root)
    seq = adapter.load_sequences()[0]
    # Still parses frames; just no bbox metadata.
    assert len(seq.frames) == 3
    assert "bbox" not in seq.metadata


# ---------------------------------------------------------------------------
# AerialVL adapter
# ---------------------------------------------------------------------------


def test_parse_frame_filename_order_and_swap() -> None:
    # documented order: @ts@lon@lat@
    assert parse_frame_filename("@1000.0@30.91@39.31@") == pytest.approx((1000.0, 39.31, 30.91))
    # swap heuristic: if "lon" slot holds a valid lat and "lat" slot doesn't.
    ts, lat, lon = parse_frame_filename("@5.0@39.31@130.5@")
    assert (lat, lon) == pytest.approx((39.31, 130.5))
    assert parse_frame_filename("@nope@") is None


def test_aerial_vl_parses_sequences(tmp_path: Path) -> None:
    root = _make_aerial_vl_fixture(tmp_path / "avl")
    adapter = AerialVLAdapter(root)
    sequences = adapter.load_sequences()

    assert len(sequences) == 1
    seq = sequences[0]
    assert seq.dataset_name == "aerial_vl"
    assert len(seq.frames) == 2
    f0 = seq.frames[0]
    assert f0.timestamp_s == pytest.approx(1000.0)
    assert f0.lat == pytest.approx(39.3100)
    assert f0.lon == pytest.approx(30.9100)
    assert seq.satellite_map_path is not None
    assert "small_map" in seq.satellite_map_path.stem


# ---------------------------------------------------------------------------
# NavigationState helper (built DIRECTLY from GT)
# ---------------------------------------------------------------------------


def test_frame_to_nav_state_direct_from_gt() -> None:
    frame = RealDataFrame(
        image_path=Path("x.png"), lat=39.31, lon=30.91, alt_m=220.0,
        heading_deg=42.0, timestamp_s=7.5, sequence_id="03", frame_id="03_0001",
    )
    ns = frame_to_nav_state(frame)
    assert isinstance(ns, NavigationState)
    assert (ns.lat, ns.lon, ns.alt_m, ns.heading_deg, ns.t_sec) == pytest.approx(
        (39.31, 30.91, 220.0, 42.0, 7.5)
    )


def test_frame_to_nav_state_fallbacks() -> None:
    frame = RealDataFrame(image_path=Path("x.png"), lat=1.0, lon=2.0, sequence_id="s")
    ns = frame_to_nav_state(frame, index=4, default_alt_m=333.0)
    assert ns.t_sec == 4.0          # index fallback for timestamp
    assert ns.alt_m == 333.0        # default altitude fallback
    assert ns.heading_deg == 0.0    # heading fallback


def test_frames_to_nav_states_order_preserved(tmp_path: Path) -> None:
    root = _make_uav_visloc_fixture(tmp_path / "uav")
    seq = UAVVisLocAdapter(root).load_sequences()[0]
    states = frames_to_nav_states(seq.frames)
    assert [s.lat for s in states] == pytest.approx([f.lat for f in seq.frames])


# ---------------------------------------------------------------------------
# RealImageFrameSource
# ---------------------------------------------------------------------------


def test_real_image_frame_source_serves_in_order(tmp_path: Path) -> None:
    root = _make_uav_visloc_fixture(tmp_path / "uav")
    seq = UAVVisLocAdapter(root).load_sequences()[0]
    src = RealImageFrameSource([f.image_path for f in seq.frames])

    assert isinstance(src, FrameSource)  # satisfies the Protocol
    assert len(src) == 3

    states = frames_to_nav_states(seq.frames)
    for frame, gt in zip(seq.frames, states):
        img = src.get_frame(gt)
        assert isinstance(img, Image.Image)
        # The served image is the captured frame for that pose.
        expected = np.asarray(Image.open(frame.image_path).convert("RGB"))
        assert np.array_equal(np.asarray(img), expected)

    # Exhausted -> None, reset rewinds.
    assert src.get_frame(states[0]) is None
    src.reset()
    assert src.get_frame(states[0]) is not None


def test_real_image_frame_source_missing_file_yields_none(tmp_path: Path) -> None:
    src = RealImageFrameSource([tmp_path / "does_not_exist.png"])
    ns = NavigationState(t_sec=0.0, lat=0.0, lon=0.0, alt_m=1.0, heading_deg=0.0)
    assert src.get_frame(ns) is None


# Export the fixture builders for the runner test to reuse.
make_uav_visloc_fixture = _make_uav_visloc_fixture
