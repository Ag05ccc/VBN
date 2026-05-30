from dataclasses import dataclass

import numpy as np

from vns.pipeline.recorder import save_run_outputs, serialize_uav_state


@dataclass
class DummyState:
    t_sec: float = 1.0
    lat: float = 41.0
    lon: float = 29.0
    alt_m: float = 150.0
    heading_deg: float = 90.0
    pitch_deg: float = 2.0
    roll_deg: float = -1.0
    vel_north_ms: float = 10.0
    vel_east_ms: float = 3.0


def test_serialize_uav_state_uses_stable_output_keys():
    record = serialize_uav_state(DummyState())

    assert record == {
        "t_sec": 1.0,
        "lat": 41.0,
        "lon": 29.0,
        "alt_m": 150.0,
        "heading": 90.0,
        "pitch": 2.0,
        "roll": -1.0,
        "vel_n": 10.0,
        "vel_e": 3.0,
    }


def test_save_run_outputs_writes_trajectory_and_valid_estimates(tmp_path):
    trajectory_path, estimates_path = save_run_outputs(
        [DummyState()],
        [{"error_m": 12.0}, None],
        output_dir=tmp_path,
    )

    trajectory = np.load(trajectory_path, allow_pickle=True).tolist()
    estimates = np.load(estimates_path, allow_pickle=True).tolist()

    assert trajectory == [serialize_uav_state(DummyState())]
    assert estimates == [{"error_m": 12.0}]
