"""Tests for the M6 pose-driven, source-agnostic frame harness.

Covers:
* RecordedPoseSource yields NavigationState in order (from NavigationState
  objects and from sim-state objects via from_sim_state);
* PoseSource / FrameSource protocol conformance;
* MapSynthFrameSource returns a PIL Image for a pose (tiny synthetic mosaic +
  real lightweight CameraModel), with optional per-pose realism;
* ExternalFrameSource loads pre-rendered frames from a temp dir by index and
  by timestamp, returns the right frame, and honours a tolerance window;
* LiveTelemetryPoseSource is a not-yet-implemented future seam.
"""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from vns.communication.messages import NavigationState
from vns.simulation.frame_source import (
    ExternalFrameSource,
    FrameSource,
    LiveTelemetryPoseSource,
    MapSynthFrameSource,
    PoseSource,
    RecordedPoseSource,
)
from vns.simulation.camera_model import CameraModel
from vns.simulation.camera_synthesis import CameraSynthesis, make_synthesis_for_state
from vns.simulation.sensor_models import GaussianNoiseModel
from vns.simulation.mosaic import TileMosaic

pytestmark = pytest.mark.integration


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------


def _synthetic_mosaic(side_px: int = 1024) -> TileMosaic:
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, size=(side_px, side_px, 3), dtype=np.uint8)
    img[:, ::64, :] = 255
    img[::64, :, :] = 255
    return TileMosaic(image=img, zoom=15, tx_min=0, ty_min=0, gsd_m=4.0)


def _center_latlon(mosaic: TileMosaic) -> tuple[float, float]:
    return mosaic.pixel_to_latlon(mosaic.width / 2.0, mosaic.height / 2.0)


def _nav(t: float, lat: float, lon: float, **kw) -> NavigationState:
    return NavigationState(
        t_sec=t, lat=lat, lon=lon, alt_m=kw.get("alt_m", 500.0),
        heading_deg=kw.get("heading_deg", 0.0),
        pitch_deg=kw.get("pitch_deg", 0.0),
        roll_deg=kw.get("roll_deg", 0.0),
        vel_north_ms=kw.get("vel_north_ms", 0.0),
        vel_east_ms=kw.get("vel_east_ms", 0.0),
        source=kw.get("source", "test"),
    )


class _SimState:
    """Minimal UAVState-like object for from_sim_state coercion tests."""

    def __init__(self, t_sec, lat, lon, alt_m=500.0, heading_deg=0.0):
        self.t_sec = t_sec
        self.lat = lat
        self.lon = lon
        self.alt_m = alt_m
        self.heading_deg = heading_deg


def _write_frames(directory, names, color_seq=None):
    """Write small RGB PNGs; returns list of (name, fill_value) written."""
    written = []
    for i, name in enumerate(names):
        val = (color_seq[i] if color_seq is not None else (i + 1) * 10) % 256
        arr = np.full((8, 8, 3), val, dtype=np.uint8)
        Image.fromarray(arr, mode="RGB").save(directory / name)
        written.append((name, val))
    return written


# ---------------------------------------------------------------------------
# Protocol conformance
# ---------------------------------------------------------------------------


def test_recorded_pose_source_is_posesource() -> None:
    src = RecordedPoseSource([_nav(0.0, 39.0, 30.0)])
    assert isinstance(src, PoseSource)


def test_map_synth_is_framesource(tmp_path) -> None:
    src = MapSynthFrameSource(_synthetic_mosaic(), CameraModel())
    assert isinstance(src, FrameSource)


def test_external_is_framesource(tmp_path) -> None:
    _write_frames(tmp_path, ["frame_0.png"])
    src = ExternalFrameSource(tmp_path)
    assert isinstance(src, FrameSource)


# ---------------------------------------------------------------------------
# RecordedPoseSource
# ---------------------------------------------------------------------------


def test_recorded_yields_navstate_in_order() -> None:
    poses = [_nav(0.0, 39.0, 30.0), _nav(0.1, 39.1, 30.1), _nav(0.2, 39.2, 30.2)]
    src = RecordedPoseSource(poses)
    out = list(src)
    assert len(out) == 3
    assert all(isinstance(p, NavigationState) for p in out)
    assert [p.t_sec for p in out] == [0.0, 0.1, 0.2]
    assert [p.lat for p in out] == [39.0, 39.1, 39.2]


def test_recorded_coerces_sim_states() -> None:
    sims = [_SimState(0.0, 39.0, 30.0, heading_deg=90.0),
            _SimState(0.5, 39.5, 30.5, heading_deg=45.0)]
    src = RecordedPoseSource.from_sim_states(sims, source="jsbsim")
    out = list(src)
    assert len(out) == 2
    assert all(isinstance(p, NavigationState) for p in out)
    assert out[0].source == "jsbsim"
    assert out[0].heading_deg == 90.0
    assert out[1].lat == 39.5


def test_recorded_mixed_inputs() -> None:
    items = [_nav(0.0, 1.0, 2.0), _SimState(1.0, 3.0, 4.0)]
    src = RecordedPoseSource(items)
    out = list(src)
    assert out[0].lat == 1.0
    assert out[1].lat == 3.0
    assert len(src) == 2


def test_recorded_reiterable() -> None:
    src = RecordedPoseSource([_nav(0.0, 1.0, 2.0), _nav(1.0, 3.0, 4.0)])
    first = [p.t_sec for p in src]
    second = [p.t_sec for p in src]
    assert first == second == [0.0, 1.0]


# ---------------------------------------------------------------------------
# MapSynthFrameSource
# ---------------------------------------------------------------------------


def test_map_synth_returns_pil_for_pose() -> None:
    mosaic = _synthetic_mosaic()
    lat, lon = _center_latlon(mosaic)
    cam = CameraModel(fov_deg=60.0, output_size=96, apply_attitude_warp=False)
    src = MapSynthFrameSource(mosaic, cam)
    frame = src.get_frame(_nav(0.0, lat, lon, alt_m=500.0, heading_deg=0.0))
    assert isinstance(frame, Image.Image)
    assert frame.size == (96, 96)
    assert frame.mode == "RGB"


def test_map_synth_geometry_only_matches_camera_render() -> None:
    mosaic = _synthetic_mosaic()
    lat, lon = _center_latlon(mosaic)
    cam = CameraModel(fov_deg=60.0, output_size=96, apply_attitude_warp=False)
    ref = cam.render(mosaic, lat, lon, 500.0, 0.0)
    src = MapSynthFrameSource(mosaic, cam, synthesis=None)
    frame = src.get_frame(_nav(0.0, lat, lon, alt_m=500.0, heading_deg=0.0))
    assert np.array_equal(np.asarray(frame), np.asarray(ref))


def test_map_synth_applies_fixed_synthesis() -> None:
    mosaic = _synthetic_mosaic()
    lat, lon = _center_latlon(mosaic)
    cam = CameraModel(fov_deg=60.0, output_size=96, apply_attitude_warp=False)
    ref = cam.render(mosaic, lat, lon, 500.0, 0.0)
    synth = CameraSynthesis(noise_models=[GaussianNoiseModel(sigma=10.0)], seed=3)
    src = MapSynthFrameSource(mosaic, cam, synthesis=synth)
    frame = src.get_frame(_nav(0.0, lat, lon, alt_m=500.0, heading_deg=0.0))
    assert frame.size == ref.size
    # Realism applied -> differs from the clean render.
    assert not np.array_equal(np.asarray(frame), np.asarray(ref))


def test_map_synth_per_pose_factory_uses_velocity() -> None:
    mosaic = _synthetic_mosaic()
    lat, lon = _center_latlon(mosaic)
    cam = CameraModel(fov_deg=60.0, output_size=96, apply_attitude_warp=False)

    def factory(pose):
        return make_synthesis_for_state(
            pose, gsd_m=mosaic.gsd_m, dt=0.4, gaussian_sigma=4.0, seed=7
        )

    src = MapSynthFrameSource(mosaic, cam, synthesis=factory)
    pose = _nav(0.0, lat, lon, alt_m=500.0, heading_deg=0.0,
                vel_east_ms=30.0, vel_north_ms=0.0)
    frame = src.get_frame(pose)
    assert isinstance(frame, Image.Image)
    assert frame.size == (96, 96)


def test_map_synth_returns_none_outside_mosaic() -> None:
    mosaic = _synthetic_mosaic()
    cam = CameraModel(fov_deg=60.0, output_size=64)
    src = MapSynthFrameSource(mosaic, cam)
    # NaN lat -> CameraModel.render returns None -> frame source returns None.
    frame = src.get_frame(_nav(0.0, float("nan"), 0.0))
    assert frame is None


def test_map_synth_drives_recorded_pose_source() -> None:
    mosaic = _synthetic_mosaic()
    lat, lon = _center_latlon(mosaic)
    cam = CameraModel(fov_deg=60.0, output_size=64, apply_attitude_warp=False)
    poses = RecordedPoseSource([
        _nav(0.0, lat, lon, heading_deg=0.0),
        _nav(0.1, lat, lon, heading_deg=30.0),
    ])
    src = MapSynthFrameSource(mosaic, cam)
    frames = [src.get_frame(p) for p in poses]
    assert all(isinstance(f, Image.Image) for f in frames)
    assert len(frames) == 2


# ---------------------------------------------------------------------------
# ExternalFrameSource — index keying
# ---------------------------------------------------------------------------


def test_external_index_serves_in_sorted_order(tmp_path) -> None:
    # Out-of-order filenames sorted by trailing integer: 1, 2, 10.
    _write_frames(tmp_path, ["frame_10.png", "frame_1.png", "frame_2.png"],
                  color_seq=[100, 10, 20])
    src = ExternalFrameSource(tmp_path, key="index")
    assert len(src) == 3
    f1 = src.get_frame(_nav(0.0, 0.0, 0.0))
    f2 = src.get_frame(_nav(0.0, 0.0, 0.0))
    f3 = src.get_frame(_nav(0.0, 0.0, 0.0))
    assert int(np.asarray(f1)[0, 0, 0]) == 10   # frame_1
    assert int(np.asarray(f2)[0, 0, 0]) == 20   # frame_2
    assert int(np.asarray(f3)[0, 0, 0]) == 100  # frame_10


def test_external_index_exhausts_to_none(tmp_path) -> None:
    _write_frames(tmp_path, ["a_0.png"])
    src = ExternalFrameSource(tmp_path, key="index")
    assert src.get_frame(_nav(0.0, 0.0, 0.0)) is not None
    assert src.get_frame(_nav(0.0, 0.0, 0.0)) is None


def test_external_index_reset(tmp_path) -> None:
    _write_frames(tmp_path, ["a_0.png", "a_1.png"], color_seq=[5, 6])
    src = ExternalFrameSource(tmp_path, key="index")
    src.get_frame(_nav(0.0, 0.0, 0.0))
    src.reset()
    f = src.get_frame(_nav(0.0, 0.0, 0.0))
    assert int(np.asarray(f)[0, 0, 0]) == 5


def test_external_returns_rgb_pil(tmp_path) -> None:
    _write_frames(tmp_path, ["f_0.png"])
    src = ExternalFrameSource(tmp_path, key="index")
    f = src.get_frame(_nav(0.0, 0.0, 0.0))
    assert isinstance(f, Image.Image)
    assert f.mode == "RGB"
    assert f.size == (8, 8)


# ---------------------------------------------------------------------------
# ExternalFrameSource — timestamp keying
# ---------------------------------------------------------------------------


def test_external_timestamp_nearest(tmp_path) -> None:
    # Files named by seconds: 0.0, 1.0, 2.0.
    _write_frames(tmp_path, ["0.0.png", "1.0.png", "2.0.png"],
                  color_seq=[0, 50, 100])
    src = ExternalFrameSource(tmp_path, key="timestamp")
    # t=1.4 -> nearest is 1.0.
    f = src.get_frame(_nav(1.4, 0.0, 0.0))
    assert int(np.asarray(f)[0, 0, 0]) == 50
    # t=1.6 -> nearest is 2.0.
    f2 = src.get_frame(_nav(1.6, 0.0, 0.0))
    assert int(np.asarray(f2)[0, 0, 0]) == 100


def test_external_timestamp_tolerance_miss_returns_none(tmp_path) -> None:
    _write_frames(tmp_path, ["0.0.png", "10.0.png"], color_seq=[0, 200])
    src = ExternalFrameSource(tmp_path, key="timestamp", tolerance_s=0.5)
    # t=5.0 is >0.5 s from both 0.0 and 10.0 -> no match.
    assert src.get_frame(_nav(5.0, 0.0, 0.0)) is None
    # t=0.2 is within tolerance of 0.0.
    f = src.get_frame(_nav(0.2, 0.0, 0.0))
    assert int(np.asarray(f)[0, 0, 0]) == 0


def test_external_timestamp_repeatable(tmp_path) -> None:
    # Timestamp keying does not consume frames (unlike index keying).
    _write_frames(tmp_path, ["0.0.png", "1.0.png"], color_seq=[0, 99])
    src = ExternalFrameSource(tmp_path, key="timestamp")
    a = src.get_frame(_nav(0.9, 0.0, 0.0))
    b = src.get_frame(_nav(0.9, 0.0, 0.0))
    assert int(np.asarray(a)[0, 0, 0]) == int(np.asarray(b)[0, 0, 0]) == 99


def test_external_timestamp_bad_filename_raises(tmp_path) -> None:
    _write_frames(tmp_path, ["not_a_number.png"])
    with pytest.raises(ValueError):
        ExternalFrameSource(tmp_path, key="timestamp")


# ---------------------------------------------------------------------------
# ExternalFrameSource — construction + realism
# ---------------------------------------------------------------------------


def test_external_optional_synthesis_applied(tmp_path) -> None:
    _write_frames(tmp_path, ["f_0.png"], color_seq=[120])
    synth = CameraSynthesis(noise_models=[GaussianNoiseModel(sigma=15.0)], seed=2)
    src = ExternalFrameSource(tmp_path, key="index", synthesis=synth)
    f = src.get_frame(_nav(0.0, 0.0, 0.0))
    arr = np.asarray(f)
    # With noise applied, not every pixel is exactly the original 120.
    assert not np.all(arr == 120)


def test_external_invalid_key_rejected(tmp_path) -> None:
    _write_frames(tmp_path, ["f_0.png"])
    with pytest.raises(ValueError):
        ExternalFrameSource(tmp_path, key="bogus")


def test_external_missing_dir_raises(tmp_path) -> None:
    with pytest.raises(FileNotFoundError):
        ExternalFrameSource(tmp_path / "does_not_exist")


def test_external_empty_dir_raises(tmp_path) -> None:
    (tmp_path / "readme.txt").write_text("no images here")
    with pytest.raises(FileNotFoundError):
        ExternalFrameSource(tmp_path)


def test_external_pattern_filters(tmp_path) -> None:
    _write_frames(tmp_path, ["keep_0.png", "keep_1.png"], color_seq=[1, 2])
    # A non-image file plus an image that the pattern excludes.
    _write_frames(tmp_path, ["other_0.png"], color_seq=[3])
    src = ExternalFrameSource(tmp_path, key="index", pattern="keep_*.png")
    assert len(src) == 2


# ---------------------------------------------------------------------------
# LiveTelemetryPoseSource — future seam (stub only)
# ---------------------------------------------------------------------------


def test_live_telemetry_is_posesource_type() -> None:
    src = LiveTelemetryPoseSource(router=None)
    assert isinstance(src, PoseSource)


def test_live_telemetry_not_implemented() -> None:
    src = LiveTelemetryPoseSource(router=object())
    with pytest.raises(NotImplementedError):
        list(src)
