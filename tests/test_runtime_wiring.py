"""Track-A runtime-wiring guards.

These assert the three newly-wired collaborators (M6 frame_source, M4-send
autopilot inject, M2 high_rate tracker) are reachable from the live runtime loop
*and* that every new behaviour is gated behind a default-OFF
``TestFlightOptions`` flag, so a default run stays byte-identical to the frozen
golden oracle (``tests/test_frame_source_freeze.py`` is the canonical identity
guard; here we assert the runner default-flag values + event-stream stability).

Coverage:
    (a) default run (all new flags OFF) reproduces the unchanged event stream;
    (b) a short run with camera_realism ON produces valid (finite) frames;
    (c) a short run with high_rate ON + use_fusion + low_rate_every_n=3 runs
        end-to-end and produces finite fused output (M2 only fires on coast);
    (d) autopilot_inject ON with no connection is a harmless no-op.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from vns.benchmark.fixtures import build_golden_tile_dataset
from vns.runtime.run_config import RunConfig
from vns.runtime.test_flight import TestFlightOptions, TestFlightRunner
from vns.tiles.database import TileDatabase


def _runtime_config(tmp_path: Path) -> Path:
    """A self-contained template-matcher config over the golden 3x3 tile fixture."""
    fixture = build_golden_tile_dataset(tmp_path / "fixture", grid_size=3)
    db = TileDatabase(fixture.db_path)
    tiles = db.get_all_tiles(zoom=fixture.zoom)
    lat_values = [tile["lat_center"] for tile in tiles]
    lon_values = [tile["lon_center"] for tile in tiles]
    config_path = tmp_path / "runtime.yaml"
    config_path.write_text(
        f"""
area_of_interest:
  name: runtime_wiring_test
  lat_min: {min(lat_values)}
  lat_max: {max(lat_values)}
  lon_min: {min(lon_values)}
  lon_max: {max(lon_values)}
tiles:
  zoom: {fixture.zoom}
database:
  path: "{fixture.db_path}"
features:
  model: dinov2_vitb14
  device: cpu
matching:
  index_path: "{tmp_path / 'missing.index'}"
  metadata_path: "{tmp_path / 'missing.npy'}"
""",
        encoding="utf-8",
    )
    return config_path


def _base_options(config_path: Path, tmp_path: Path, **overrides) -> RunConfig:
    """Build the grouped RunConfig the runner consumes.

    Demonstrates the migrated call-site form: flat overrides are folded into a
    TestFlightOptions (the thin shim) and grouped via to_run_config(), so the
    runner receives a RunConfig directly.
    """
    base = dict(
        config=config_path,
        matcher="template",
        duration_s=3.0,
        record_hz=1.0,
        alt_ft=500.0,
        fov_deg=60.0,
        include_frames=True,
        mosaic_cache_dir=tmp_path,
    )
    base.update(overrides)
    return TestFlightOptions(**base).to_run_config()


class _FakeGridExtractor:
    """Deterministic stand-in for a DINO patch extractor (no model weights).

    Maps any PIL/ndarray frame to a ``(G, G, D)`` grid derived from the frame's
    own content, so consecutive (different) frames yield different grids and the
    VisualFrameTracker produces a real, finite correlation.
    """

    grid_size = 16
    patch_size = 14

    def extract_patches(self, image) -> np.ndarray:
        arr = np.asarray(image, dtype=np.float32)
        seed = int(abs(np.sum(arr)) % (2**31))
        rng = np.random.default_rng(seed)
        return rng.standard_normal((self.grid_size, self.grid_size, 16)).astype(np.float32)


# --- (a) default run is unchanged ------------------------------------------


def test_new_flags_default_off():
    """Every Track-A flag defaults OFF so a default run is the frozen path."""
    opts = TestFlightOptions()
    assert opts.camera_realism is False
    assert opts.autopilot_inject is False
    assert opts.high_rate is False


def test_default_run_matches_baseline_event_stream(tmp_path):
    """A default run (all new flags OFF) is byte-stable vs a second default run,
    and the runner does NOT pass a frame_source on the default path."""
    config_path = _runtime_config(tmp_path)

    run_a = TestFlightRunner(_base_options(config_path, tmp_path)).run()
    run_b = TestFlightRunner(_base_options(config_path, tmp_path)).run()

    dicts_a = [e.to_dict() for e in run_a.events]
    dicts_b = [e.to_dict() for e in run_b.events]
    assert dicts_a == dicts_b
    assert run_a.metrics["valid_frames"] > 0

    # Default path must build the source but never select it (camera_realism OFF).
    runner = TestFlightRunner(_base_options(config_path, tmp_path))
    assert runner.frame_source is not None
    assert runner.frame_source.synthesis is None  # geometry-only -> identical render
    assert runner.high_rate is None
    assert runner.autopilot is None


# --- (b) camera_realism ON -> valid frames ---------------------------------


def test_camera_realism_on_produces_valid_frames(tmp_path):
    config_path = _runtime_config(tmp_path)
    runner = TestFlightRunner(
        _base_options(config_path, tmp_path, camera_realism=True, gaussian_sigma=5.0, motion_blur=True)
    )
    # Realism ON wires a synthesis factory into the frame source.
    assert runner.frame_source.synthesis is not None

    events = list(runner.iter_events())
    assert events, "no events produced with camera_realism ON"

    valid = 0
    for event in events:
        if event.camera_frame_b64 is not None:
            assert event.camera_frame_format == runner.options.frame_format
            assert len(event.camera_frame_b64) > 0
            valid += 1
        if event.error_m is not None:
            assert np.isfinite(event.error_m)
    assert valid > 0, "camera_realism ON produced no encoded frames"


# --- (c) high_rate ON + fusion + scheduler runs end-to-end -----------------


def test_high_rate_on_runs_end_to_end_with_finite_fused_output(tmp_path):
    """M2 is exercised only with high_rate ON + use_fusion + low_rate_every_n>1
    (the coast branch only runs when the low-rate scheduler skips a frame)."""
    config_path = _runtime_config(tmp_path)
    runner = TestFlightRunner(
        _base_options(
            config_path,
            tmp_path,
            duration_s=6.0,
            record_hz=2.0,
            use_fusion=True,
            low_rate_every_n=3,
            high_rate=True,
        )
    )
    assert runner.high_rate is not None
    # Inject a deterministic grid extractor so no DINO weights are loaded.
    runner.high_rate.patch_extractor = _FakeGridExtractor()

    events = list(runner.iter_events())
    assert events, "no events produced with high_rate ON"

    # The scheduler must actually skip some frames so the M2 coast path fires.
    coast = [e for e in events if e.status == "coast_predicted"]
    assert coast, "scheduler never coasted -> M2 high_rate path not exercised"

    # Every fused output (coast or fix) must be finite where present.
    for event in events:
        if event.estimated_position is not None:
            assert np.isfinite(event.estimated_position.lat)
            assert np.isfinite(event.estimated_position.lon)
        if event.error_m is not None:
            assert np.isfinite(event.error_m)

    # At least one coast frame carried a finite fused position (predict ran).
    assert any(
        e.estimated_position is not None
        and np.isfinite(e.estimated_position.lat)
        and np.isfinite(e.estimated_position.lon)
        for e in coast
    ), "no coast frame produced a finite fused position"


# --- (c2) coast camera frame: ON shows the rendered frame, OFF stays None ---


def test_high_rate_on_coast_events_carry_camera_frame(tmp_path):
    """M2: when high_rate is ON, the coast branch renders a frame for the visual
    tracker; that frame must be surfaced on the event (camera_frame_b64 != None)
    so the Atlas camera panel does not go blank while coasting."""
    config_path = _runtime_config(tmp_path)
    runner = TestFlightRunner(
        _base_options(
            config_path,
            tmp_path,
            duration_s=6.0,
            record_hz=2.0,
            use_fusion=True,
            low_rate_every_n=3,
            high_rate=True,
        )
    )
    runner.high_rate.patch_extractor = _FakeGridExtractor()

    events = list(runner.iter_events())
    coast = [e for e in events if e.status == "coast_predicted"]
    assert coast, "scheduler never coasted -> nothing to assert"
    # include_frames is ON (default in _base_options) so each coast frame must
    # carry the high_rate-rendered frame, with the matching format and no matcher.
    for event in coast:
        assert event.camera_frame_b64 is not None, "coast frame missing camera_frame_b64"
        assert len(event.camera_frame_b64) > 0
        assert event.camera_frame_format == runner.options.frame_format
        assert event.matcher_debug is None  # no matcher ran on coast


def test_high_rate_off_coast_events_keep_camera_frame_none(tmp_path):
    """Golden-identity: with high_rate OFF the coast branch renders nothing, so
    coast events MUST keep camera_frame_b64 None even with include_frames ON."""
    config_path = _runtime_config(tmp_path)
    runner = TestFlightRunner(
        _base_options(
            config_path,
            tmp_path,
            duration_s=6.0,
            record_hz=2.0,
            use_fusion=True,
            low_rate_every_n=3,
            high_rate=False,
        )
    )
    assert runner.high_rate is None

    events = list(runner.iter_events())
    coast = [e for e in events if e.status == "coast_predicted"]
    assert coast, "scheduler never coasted -> nothing to assert"
    for event in coast:
        assert event.camera_frame_b64 is None, "high_rate OFF leaked a coast frame"
        assert event.camera_frame_format is None


# --- (d) autopilot_inject ON with no connection is a no-op -----------------


def test_autopilot_inject_on_without_connection_is_noop(tmp_path):
    config_path = _runtime_config(tmp_path)
    runner = TestFlightRunner(
        _base_options(config_path, tmp_path, autopilot_inject=True)
    )
    assert runner.autopilot is not None
    assert runner.autopilot.is_connected is False

    # The whole flight must run without raising even though we never connect().
    events = list(runner.iter_events())
    assert events, "no events produced with autopilot_inject ON"

    # send() while disconnected is a safe no-op: nothing was ever transmitted.
    assert runner.autopilot.sent_count == 0
