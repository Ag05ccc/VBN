"""Regression tests for the F1 frame/pose sync bug: RealImageFrameSource must be
pose-keyed (idempotent) when timestamps are supplied, so varying pull counts per
step (matcher + coast tracker in fusion mode) can no longer desync the stream."""

import pytest
from PIL import Image

from vns.communication.messages import NavigationState
from vns.simulation.frame_source import RealImageFrameSource


def _mk_frames(tmp_path, n=5):
    paths = []
    for i in range(n):
        p = tmp_path / f"f{i}.png"
        Image.new("RGB", (4, 4), (i * 10, 0, 0)).save(p)  # red channel encodes index
        paths.append(p)
    return paths


def _pose(t):
    return NavigationState(t_sec=float(t), lat=0.0, lon=0.0, alt_m=100.0, heading_deg=0.0)


def _idx(img):
    return img.getpixel((0, 0))[0] // 10


def test_pose_keyed_repeated_pulls_same_pose(tmp_path):
    src = RealImageFrameSource(_mk_frames(tmp_path), timestamps=[0, 1, 2, 3, 4])
    # the fusion pattern: tracker + matcher both pull for the SAME pose
    assert _idx(src.get_frame(_pose(2))) == 2
    assert _idx(src.get_frame(_pose(2))) == 2  # idempotent, no cursor drift


def test_pose_keyed_skipping_and_out_of_order(tmp_path):
    src = RealImageFrameSource(_mk_frames(tmp_path), timestamps=[0, 1, 2, 3, 4])
    assert _idx(src.get_frame(_pose(4))) == 4
    assert _idx(src.get_frame(_pose(0))) == 0
    assert _idx(src.get_frame(_pose(3))) == 3


def test_pose_keyed_survives_fusion_pull_pattern(tmp_path):
    """Simulate the exact F1 failure: 1 extra pull on every 'fix' step. With the
    cursor this lags one frame per fix; pose-keyed it must stay aligned."""
    src = RealImageFrameSource(_mk_frames(tmp_path), timestamps=[0, 1, 2, 3, 4])
    for t in range(5):
        if t % 2 == 0:  # "fix" step: tracker pull + matcher pull
            src.get_frame(_pose(t))
        assert _idx(src.get_frame(_pose(t))) == t


def test_legacy_cursor_without_timestamps(tmp_path):
    src = RealImageFrameSource(_mk_frames(tmp_path, 3))
    assert [_idx(src.get_frame(_pose(99))) for _ in range(3)] == [0, 1, 2]
    assert src.get_frame(_pose(99)) is None  # exhausted
    src.reset()
    assert _idx(src.get_frame(_pose(99))) == 0


def test_timestamps_length_mismatch_raises(tmp_path):
    with pytest.raises(ValueError):
        RealImageFrameSource(_mk_frames(tmp_path, 3), timestamps=[0, 1])


def test_nearest_timestamp_match(tmp_path):
    src = RealImageFrameSource(_mk_frames(tmp_path, 3), timestamps=[0.0, 10.0, 20.0])
    assert _idx(src.get_frame(_pose(9.4))) == 1
    assert _idx(src.get_frame(_pose(4.9))) == 0
