from types import SimpleNamespace

import numpy as np

from vns.pipeline.localization_loop import LocalizationLoopOptions, run_localization_loop
from vns.pipeline.matcher_factory import MatcherBundle


class FakeCamera:
    def __init__(self, frame="frame"):
        self.frame = frame

    def render(self, *args):
        return self.frame


class FakeExtractor:
    def extract_one(self, frame):
        return np.array([1.0], dtype=np.float32)


class FakeFaiss:
    def query(self, emb, top_k=5):
        return [{
            "rank": 0,
            "tile_id": 7,
            "lat_center": 10.001,
            "lon_center": 20.001,
            "distance": 0.1,
        }]


def _state(t_sec=1.0, lat=10.0, lon=20.0):
    return SimpleNamespace(
        t_sec=t_sec,
        lat=lat,
        lon=lon,
        alt_m=150.0,
        heading_deg=90.0,
        pitch_deg=0.0,
        roll_deg=0.0,
    )


def test_run_localization_loop_collects_valid_records():
    result = run_localization_loop(
        trajectory=[_state(t_sec=0.0), _state(t_sec=1.0, lat=10.0001)],
        camera=FakeCamera(),
        mosaic=object(),
        matchers=MatcherBundle(
            mode="faiss",
            extractor=FakeExtractor(),
            faiss_idx=FakeFaiss(),
        ),
        gate=None,
        waypoints=[(10.0, 20.0)],
        route_length_m=100.0,
        options=LocalizationLoopOptions(fov_deg=60.0, progress_interval=0),
    )

    assert result.skipped == 0
    assert len(result.results) == 2
    assert len(result.valid) == 2
    assert result.errors.shape == (2,)
    assert result.held_count == 0


def test_run_localization_loop_tracks_skipped_frames():
    result = run_localization_loop(
        trajectory=[_state()],
        camera=FakeCamera(frame=None),
        mosaic=object(),
        matchers=MatcherBundle(mode="faiss"),
        gate=None,
        waypoints=[(10.0, 20.0)],
        route_length_m=100.0,
        options=LocalizationLoopOptions(fov_deg=60.0, progress_interval=0),
    )

    assert result.skipped == 1
    assert result.results == [None]
    assert result.valid == []
    assert result.errors.size == 0
