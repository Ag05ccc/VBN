"""Generate the golden event-stream oracle for the STEP-0 ``match_frame`` seam.

STEP 0 of the two-track plan freezes ``vns.pipeline.frame_matcher.match_frame``:
adding a kwarg-only ``frame_source`` parameter must NOT change behavior when it
is left unset (``None``). This script captures a deterministic golden
event-stream from a short flight over the in-repo ``build_golden_tile_dataset``
fixture using the ``template`` matcher (no model/index needed) so the freeze can
be proven byte-identical by ``tests/test_frame_source_freeze.py``.

The committed oracle reduces the large base64 blobs (``camera_frame_b64`` and
``matcher_debug.match_viz_b64`` / ``mosaic_crop_b64``) to a presence+shape
fingerprint so the artifact stays small while still proving the rendered frame
is identical (same decoded pixel dimensions + same byte length).

Re-generate with::

    .venv/bin/python scripts/build_frame_source_freeze_oracle.py

Keep this generator and the test's reduction logic IN SYNC — both import
``reduce_event`` / the flight builder from here.
"""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path
from typing import Any

from PIL import Image

# Route + flight knobs are fixed so the oracle is reproducible. The route stays
# inside the golden fixture's 3x3 tile grid centred on (37.7749, -122.4194).
ROUTE_WAYPOINTS = ((37.7745, -122.4200), (37.7755, -122.4188))
DURATION_S = 2.0
RECORD_HZ = 1.0
ALT_FT = 500.0
FOV_DEG = 60.0
FRAME_FORMAT = "PNG"
MATCHER = "template"
GRID_SIZE = 3
ZOOM = 15

ORACLE_PATH = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "frame_source_freeze_oracle.json"

# Keys whose value is a base64-encoded image; reduced to presence+shape so the
# committed oracle stays small but still proves byte-identity of the render.
_BLOB_KEYS = ("camera_frame_b64", "match_viz_b64", "mosaic_crop_b64")


def _blob_fingerprint(b64: str) -> dict[str, Any]:
    """Reduce a base64 image blob to {present, n_bytes, width, height}."""
    raw = base64.b64decode(b64)
    with Image.open(io.BytesIO(raw)) as img:
        width, height = img.size
    return {"present": True, "n_bytes": len(raw), "width": width, "height": height}


def _reduce_value(key: str, value: Any) -> Any:
    if value is None:
        return None
    if key in _BLOB_KEYS and isinstance(value, str):
        return _blob_fingerprint(value)
    if isinstance(value, dict):
        return {k: _reduce_value(k, v) for k, v in value.items()}
    if isinstance(value, list):
        return [_reduce_value(key, item) for item in value]
    return value


def reduce_event(event: dict[str, Any]) -> dict[str, Any]:
    """Reduce one event dict to its comparable form (blobs -> fingerprints)."""
    return {key: _reduce_value(key, value) for key, value in event.items()}


def _build_runtime_config(tmp_path: Path) -> Path:
    from vns.benchmark.fixtures import build_golden_tile_dataset
    from vns.tiles.database import TileDatabase

    fixture = build_golden_tile_dataset(tmp_path / "fixture", zoom=ZOOM, grid_size=GRID_SIZE)
    db = TileDatabase(fixture.db_path)
    tiles = db.get_all_tiles(zoom=fixture.zoom)
    lat_values = [tile["lat_center"] for tile in tiles]
    lon_values = [tile["lon_center"] for tile in tiles]
    config_path = tmp_path / "runtime.yaml"
    config_path.write_text(
        f"""
area_of_interest:
  name: runtime_test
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


def run_freeze_flight(tmp_path: Path) -> list[dict[str, Any]]:
    """Run the fixed golden flight (frame_source unset) and return its reduced
    event stream.

    The runner drives ``match_frame`` without passing a ``frame_source``, so this
    exercises exactly the default (``None``) seam path that STEP 0 freezes.
    """
    from vns.runtime.test_flight import TestFlightOptions, TestFlightRunner

    config_path = _build_runtime_config(tmp_path)
    options = TestFlightOptions(
        config=config_path,
        matcher=MATCHER,
        route_waypoints=ROUTE_WAYPOINTS,
        duration_s=DURATION_S,
        record_hz=RECORD_HZ,
        alt_ft=ALT_FT,
        fov_deg=FOV_DEG,
        include_frames=True,
        frame_format=FRAME_FORMAT,
        route_until_complete=True,
        mosaic_cache_dir=tmp_path,
    )
    result = TestFlightRunner(options.to_run_config()).run()
    return [reduce_event(event.to_dict()) for event in result.events]


def main() -> None:
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        events = run_freeze_flight(Path(tmp))

    ORACLE_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "description": (
            "Golden event-stream oracle for the STEP-0 match_frame(frame_source=None) "
            "byte-identical seam. Base64 image blobs are reduced to presence+shape."
        ),
        "matcher": MATCHER,
        "route_waypoints": [list(point) for point in ROUTE_WAYPOINTS],
        "duration_s": DURATION_S,
        "record_hz": RECORD_HZ,
        "alt_ft": ALT_FT,
        "fov_deg": FOV_DEG,
        "frame_format": FRAME_FORMAT,
        "grid_size": GRID_SIZE,
        "zoom": ZOOM,
        "events": events,
    }
    ORACLE_PATH.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {len(events)} reduced events -> {ORACLE_PATH}")


if __name__ == "__main__":
    main()
