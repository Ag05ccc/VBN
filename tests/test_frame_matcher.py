from types import SimpleNamespace

import numpy as np

from vns.pipeline.frame_matcher import FrameMatchOptions, FrameMatchState, match_frame
from vns.pipeline.matcher_factory import MatcherBundle


class FakeCamera:
    def __init__(self, frame="frame"):
        self.frame = frame
        self.tile_aligned_called = False
        self.raw_called = False

    def render(self, *args):
        return self.frame

    def render_tile_aligned(self, *args):
        self.tile_aligned_called = True
        return self.frame

    def render_raw(self, *args):
        self.raw_called = True
        return "raw-frame"


class FakeExtractor:
    def extract_one(self, frame):
        return np.array([1.0], dtype=np.float32)


class FakeFaiss:
    def query(self, emb, top_k=5):
        return [_candidate()]


class FakeTemplateMatcher:
    def match(self, raw_crop, **kwargs):
        self.raw_crop = raw_crop
        self.kwargs = kwargs
        return _candidate(tile_id=11, distance=0.2)


class FakePatchExtractor:
    def extract_patches(self, frame):
        self.frame = frame
        return np.ones((2, 2, 3), dtype=np.float32)


class FakePatchMatcher:
    def match(self, query_patches, **kwargs):
        self.query_patches = query_patches
        self.kwargs = kwargs
        return _candidate(tile_id=12, distance=0.3)


class FakeLightGlueMatcher:
    def __init__(self, result=None):
        self.result = result or _candidate(tile_id=13, distance=0.4)

    def match(self, frame_arr, **kwargs):
        self.frame_arr = frame_arr
        self.kwargs = kwargs
        return self.result


class FakeGate:
    position = (10.0, 20.0)

    def __init__(self, best=None, status="accepted"):
        self.best = best
        self.status = status

    def filter(self, matches, t_sec):
        return self.best, None, self.status

    def gate_radius_m(self, t_sec):
        return 123.0


def _candidate(tile_id=7, lat=10.001, lon=20.001, distance=0.1, rank=0):
    return {
        "rank": rank,
        "tile_id": tile_id,
        "lat_center": lat,
        "lon_center": lon,
        "distance": distance,
    }


def _state(t_sec=1.0):
    return SimpleNamespace(
        t_sec=t_sec,
        lat=10.0,
        lon=20.0,
        alt_m=150.0,
        heading_deg=90.0,
        pitch_deg=0.0,
        roll_deg=0.0,
    )


def test_match_frame_faiss_builds_record_without_gate():
    output = match_frame(
        state=_state(),
        frame_index=0,
        previous_state=None,
        camera=FakeCamera(),
        mosaic=object(),
        matchers=MatcherBundle(
            mode="faiss",
            extractor=FakeExtractor(),
            faiss_idx=FakeFaiss(),
        ),
        gate=None,
        options=FrameMatchOptions(fov_deg=60.0),
        match_state=FrameMatchState(last_good_lat=10.0, last_good_lon=20.0),
    )
    assert not output.skipped
    assert output.best["tile_id"] == 7
    assert output.error_m is not None
    assert output.record["rank1_id"] == 7
    assert output.record["status"] == "accepted"


def test_match_frame_uses_tile_aligned_camera_path():
    camera = FakeCamera()
    output = match_frame(
        state=_state(),
        frame_index=0,
        previous_state=None,
        camera=camera,
        mosaic=object(),
        matchers=MatcherBundle(
            mode="faiss",
            extractor=FakeExtractor(),
            faiss_idx=FakeFaiss(),
        ),
        gate=None,
        options=FrameMatchOptions(fov_deg=60.0, tile_aligned=True),
        match_state=FrameMatchState(last_good_lat=10.0, last_good_lon=20.0),
    )
    assert camera.tile_aligned_called
    assert not output.skipped


def test_match_frame_reports_skipped_when_camera_returns_none():
    output = match_frame(
        state=_state(),
        frame_index=0,
        previous_state=None,
        camera=FakeCamera(frame=None),
        mosaic=object(),
        matchers=MatcherBundle(mode="faiss"),
        gate=None,
        options=FrameMatchOptions(fov_deg=60.0),
        match_state=FrameMatchState(last_good_lat=10.0, last_good_lon=20.0),
    )
    assert output.skipped
    assert output.record is None


def test_match_frame_template_uses_raw_camera_crop():
    camera = FakeCamera()
    matcher = FakeTemplateMatcher()

    output = match_frame(
        state=_state(),
        frame_index=0,
        previous_state=None,
        camera=camera,
        mosaic=object(),
        matchers=MatcherBundle(mode="template", template_matcher=matcher),
        gate=None,
        options=FrameMatchOptions(fov_deg=60.0),
        match_state=FrameMatchState(last_good_lat=10.0, last_good_lon=20.0),
    )

    assert camera.raw_called
    assert matcher.raw_crop == "raw-frame"
    assert matcher.kwargs["raw"] is True
    assert output.best["tile_id"] == 11
    assert output.record["status"] == "accepted"


def test_match_frame_patch_uses_patch_extractor_and_matcher():
    extractor = FakePatchExtractor()
    matcher = FakePatchMatcher()

    output = match_frame(
        state=_state(),
        frame_index=0,
        previous_state=None,
        camera=FakeCamera(),
        mosaic=object(),
        matchers=MatcherBundle(
            mode="patch",
            patch_extractor=extractor,
            patch_matcher=matcher,
        ),
        gate=None,
        options=FrameMatchOptions(fov_deg=60.0),
        match_state=FrameMatchState(last_good_lat=10.0, last_good_lon=20.0),
    )

    assert extractor.frame == "frame"
    assert matcher.query_patches.shape == (2, 2, 3)
    assert output.best["tile_id"] == 12


def test_match_frame_lightglue_updates_last_good_position():
    match_state = FrameMatchState(last_good_lat=10.0, last_good_lon=20.0)
    output = match_frame(
        state=_state(),
        frame_index=0,
        previous_state=_state(),
        camera=FakeCamera(frame=np.zeros((2, 2, 3), dtype=np.uint8)),
        mosaic=object(),
        matchers=MatcherBundle(
            mode="lightglue",
            lightglue_matcher=FakeLightGlueMatcher(
                result=_candidate(tile_id=13, lat=10.002, lon=20.002, distance=0.4)
            ),
        ),
        gate=None,
        options=FrameMatchOptions(fov_deg=60.0),
        match_state=match_state,
    )

    assert output.best["tile_id"] == 13
    assert output.record["rank1_id"] == 13
    assert match_state.last_good_t_sec == 1.0


def test_match_frame_lightglue_jump_gate_uses_last_good_time():
    match_state = FrameMatchState(
        last_good_lat=10.0,
        last_good_lon=20.0,
        last_good_t_sec=0.0,
    )
    matcher = FakeLightGlueMatcher(
        result=_candidate(tile_id=13, lat=10.0, lon=20.013, distance=0.4)
    )

    output = match_frame(
        state=_state(t_sec=10.0),
        frame_index=10,
        previous_state=_state(t_sec=9.0),
        camera=FakeCamera(frame=np.zeros((2, 2, 3), dtype=np.uint8)),
        mosaic=object(),
        matchers=MatcherBundle(mode="lightglue", lightglue_matcher=matcher),
        gate=None,
        options=FrameMatchOptions(fov_deg=60.0),
        match_state=match_state,
    )

    assert output.best["tile_id"] == 13
    assert match_state.last_good_t_sec == 10.0


def test_match_frame_lightglue_expands_search_radius_after_loss():
    matcher = FakeLightGlueMatcher(
        result=_candidate(tile_id=13, lat=10.0, lon=20.001, distance=0.4)
    )

    output = match_frame(
        state=_state(t_sec=5.0),
        frame_index=5,
        previous_state=_state(t_sec=4.0),
        camera=FakeCamera(frame=np.zeros((2, 2, 3), dtype=np.uint8)),
        mosaic=object(),
        matchers=MatcherBundle(mode="lightglue", lightglue_matcher=matcher),
        gate=None,
        options=FrameMatchOptions(
            fov_deg=60.0,
            search_radius_m=800.0,
            max_search_radius_m=3000.0,
        ),
        match_state=FrameMatchState(
            last_good_lat=10.0,
            last_good_lon=20.0,
            last_good_t_sec=0.0,
        ),
    )

    assert output.best["tile_id"] == 13
    assert matcher.kwargs["search_radius_m"] == 1300.0
    assert output.gate_radius_m == 1300.0


def test_match_frame_lightglue_can_open_debug_window(monkeypatch):
    calls = {}

    def fake_show(frame_arr, mosaic, result, *, wait_ms=50):
        calls["frame_shape"] = frame_arr.shape
        calls["result"] = result
        calls["wait_ms"] = wait_ms

    monkeypatch.setattr("vns.pipeline.frame_matcher._show_lightglue_viz", fake_show)

    output = match_frame(
        state=_state(),
        frame_index=0,
        previous_state=_state(),
        camera=FakeCamera(frame=np.zeros((4, 4, 3), dtype=np.uint8)),
        mosaic=object(),
        matchers=MatcherBundle(
            mode="lightglue",
            lightglue_matcher=FakeLightGlueMatcher(
                result=_candidate(tile_id=13, lat=10.002, lon=20.002, distance=0.4)
            ),
        ),
        gate=None,
        options=FrameMatchOptions(fov_deg=60.0, show_lightglue_viz=True),
        match_state=FrameMatchState(last_good_lat=10.0, last_good_lon=20.0),
    )

    assert output.best["tile_id"] == 13
    assert calls["frame_shape"] == (4, 4, 3)
    assert calls["result"]["tile_id"] == 13
    assert calls["wait_ms"] == 50


def test_match_frame_lightglue_debug_window_can_be_throttled(monkeypatch):
    calls = []

    def fake_show(frame_arr, mosaic, result, *, wait_ms=50):
        calls.append(wait_ms)

    monkeypatch.setattr("vns.pipeline.frame_matcher._show_lightglue_viz", fake_show)

    output = match_frame(
        state=_state(),
        frame_index=3,
        previous_state=_state(),
        camera=FakeCamera(frame=np.zeros((4, 4, 3), dtype=np.uint8)),
        mosaic=object(),
        matchers=MatcherBundle(
            mode="lightglue",
            lightglue_matcher=FakeLightGlueMatcher(
                result=_candidate(tile_id=13, lat=10.002, lon=20.002, distance=0.4)
            ),
        ),
        gate=None,
        options=FrameMatchOptions(
            fov_deg=60.0,
            show_lightglue_viz=True,
            show_lightglue_viz_every_n=5,
            show_lightglue_viz_wait_ms=80,
        ),
        match_state=FrameMatchState(last_good_lat=10.0, last_good_lon=20.0),
    )

    assert output.best["tile_id"] == 13
    assert calls == []


def test_match_frame_faiss_gate_can_hold_match():
    output = match_frame(
        state=_state(),
        frame_index=0,
        previous_state=None,
        camera=FakeCamera(),
        mosaic=object(),
        matchers=MatcherBundle(
            mode="faiss",
            extractor=FakeExtractor(),
            faiss_idx=FakeFaiss(),
        ),
        gate=FakeGate(best=None, status="held_confidence"),
        options=FrameMatchOptions(fov_deg=60.0),
        match_state=FrameMatchState(last_good_lat=10.0, last_good_lon=20.0),
    )

    assert output.best is None
    assert output.status == "held_confidence"
    assert output.gate_radius_m == 123.0
    assert output.record is None
