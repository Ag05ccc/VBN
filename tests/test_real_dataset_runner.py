"""Unit tests for RealDataBenchmarkRunner on a TINY synthetic fixture.

Strategy (NO heavy FAISS index / model, NO real download):
  * build a small synthetic, georeferenced ``TileMosaic`` directly;
  * carve a few "real captured" drone frames out of it at KNOWN GT lat/lon via
    the real ``CameraModel.render_raw`` (so the frame genuinely corresponds to
    its GT pose, like a real capture would);
  * write those frames + an NN.csv (UAV-VisLoc column format) + a reference
    image to a temp dir;
  * parse with ``UAVVisLocAdapter``;
  * drive ``RealDataBenchmarkRunner`` with the lightweight ``template`` matcher
    bundle built against the SAME synthetic mosaic.

Because the frames are exact crops of the mosaic, the template matcher localizes
them with small error -- proving the full real-data path (adapter -> poses ->
RealImageFrameSource -> matcher dispatch -> haversine error -> flight_metrics ->
BenchmarkSuiteResult) works end-to-end and yields a FINITE CEP, all on synthetic
fixtures.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from vns.benchmark.real_dataset_runner import RealBenchmarkOptions, RealDataBenchmarkRunner
from vns.benchmark.results import BenchmarkSuiteResult
from vns.datasets.uav_visloc import UAVVisLocAdapter
from vns.matching.template_matcher import TemplateMatcher
from vns.pipeline.matcher_factory import MatcherBundle
from vns.simulation.camera_model import CameraModel
from vns.simulation.mosaic import TileMosaic


_ALT_M = 300.0
_FOV_DEG = 60.0


def _synthetic_mosaic(side_px: int = 1024, zoom: int = 15, gsd_m: float = 4.0) -> TileMosaic:
    """A textured, georeferenced mosaic (grid lines give template matching signal)."""
    rng = np.random.default_rng(7)
    img = rng.integers(0, 256, size=(side_px, side_px, 3), dtype=np.uint8)
    img[:, ::48, :] = 255
    img[::48, :, :] = 255
    img[::96, ::96, :] = 0
    return TileMosaic(image=img, zoom=zoom, tx_min=0, ty_min=0, gsd_m=gsd_m)


def _build_real_fixture(tmp_path: Path, mosaic: TileMosaic) -> Path:
    """Carve real-ish drone frames from the mosaic at known GT and lay them out
    in the UAV-VisLoc format. Returns the dataset root."""
    camera = CameraModel(fov_deg=_FOV_DEG, output_size=224, apply_attitude_warp=False)

    # Pick GT pixels well inside the mosaic (away from edges so the crop is full).
    gt_pixels = [(360, 360), (520, 480), (480, 620)]
    gt = []
    for px, py in gt_pixels:
        lat, lon = mosaic.pixel_to_latlon(px, py)
        gt.append((lat, lon))

    root = tmp_path / "uav_real"
    aoi = root / "03"
    drone = aoi / "drone"
    drone.mkdir(parents=True)

    rows = []
    for i, (lat, lon) in enumerate(gt):
        crop = camera.render_raw(mosaic, lat, lon, _ALT_M, heading_deg=0.0)
        assert crop is not None and crop.shape[0] >= 8
        fname = f"03_{i + 1:04d}.JPG"
        Image.fromarray(crop).save(drone / fname)
        rows.append((fname, lat, lon, _ALT_M, 0.0))

    # Reference image (unused by the template matcher, which uses the mosaic).
    Image.fromarray(mosaic.image[:256, :256]).save(aoi / "satellite03.tif")

    with (aoi / "03.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["filename", "latitude", "longitude", "height", "Phi", "date"])
        for fname, lat, lon, h, phi in rows:
            w.writerow([fname, f"{lat:.8f}", f"{lon:.8f}", h, phi, "2023-01-01"])

    return root


def _template_bundle(mosaic: TileMosaic) -> MatcherBundle:
    matcher = TemplateMatcher(mosaic, search_radius_m=None, min_score=0.1)
    return MatcherBundle(mode="template", template_matcher=matcher)


def test_runner_produces_suite_with_finite_cep(tmp_path: Path) -> None:
    mosaic = _synthetic_mosaic()
    root = _build_real_fixture(tmp_path, mosaic)

    sequences = UAVVisLocAdapter(root).load_sequences()
    assert len(sequences) == 1 and len(sequences[0].frames) == 3

    runner = RealDataBenchmarkRunner(
        sequences,
        mosaic=mosaic,
        matcher_bundle=_template_bundle(mosaic),
        camera=None,
        options=RealBenchmarkOptions(
            matcher="template",
            fov_deg=_FOV_DEG,
            default_alt_m=_ALT_M,
            false_lock_threshold_m=500.0,
        ),
    )
    suite = runner.run()

    assert isinstance(suite, BenchmarkSuiteResult)
    assert suite.metadata["camera_realism"] == "real_capture"
    assert suite.metadata["matcher"] == "template"
    assert len(suite.cases) == 1

    case = suite.cases[0]
    assert case.tier == "benchmark-real"
    assert case.name == "real::uav_visloc::03"

    # The whole point: a FINITE CEP from REAL (synthetic-fixture) frames.
    cep50 = case.metrics["cep50_m"]
    cep90 = case.metrics["cep90_m"]
    assert cep50 is not None and math.isfinite(cep50)
    assert cep90 is not None and math.isfinite(cep90)
    assert case.metrics["evaluated_frames"] == 3

    # Cross-sequence rollup present + finite.
    rollup = suite.metadata["rollup"]
    assert rollup["pooled_accepted_frames"] >= 1
    assert math.isfinite(rollup["pooled_cep50_m"])
    assert rollup["sequences_total"] == 1

    # Exact mosaic crops -> template should localize to within a tile or so.
    assert case.metrics["max_error_m"] < 500.0
    assert case.passed  # sanity-only grading (finite CEP, frames evaluated)


def test_runner_to_dict_is_json_safe(tmp_path: Path) -> None:
    mosaic = _synthetic_mosaic()
    root = _build_real_fixture(tmp_path, mosaic)
    sequences = UAVVisLocAdapter(root).load_sequences()
    runner = RealDataBenchmarkRunner(
        sequences,
        mosaic=mosaic,
        matcher_bundle=_template_bundle(mosaic),
        options=RealBenchmarkOptions(matcher="template", fov_deg=_FOV_DEG, default_alt_m=_ALT_M),
    )
    suite = runner.run()
    out_path = suite.save_json(tmp_path / "result.json")
    assert out_path.exists()
    import json

    data = json.loads(out_path.read_text(encoding="utf-8"))
    assert data["name"] == "real_data_benchmark"
    assert data["metadata"]["rollup"]["sequences_total"] == 1


def test_runner_handles_missing_frames_as_skipped(tmp_path: Path) -> None:
    """A frame whose file is missing is recorded as skipped, not a crash."""
    mosaic = _synthetic_mosaic()
    root = _build_real_fixture(tmp_path, mosaic)
    # Delete one drone image to simulate a partial/corrupt capture.
    (root / "03" / "drone" / "03_0002.JPG").unlink()

    sequences = UAVVisLocAdapter(root).load_sequences()
    runner = RealDataBenchmarkRunner(
        sequences,
        mosaic=mosaic,
        matcher_bundle=_template_bundle(mosaic),
        options=RealBenchmarkOptions(matcher="template", fov_deg=_FOV_DEG, default_alt_m=_ALT_M),
    )
    suite = runner.run()
    case = suite.cases[0]
    assert case.metrics["skipped_frames"] >= 1
    # Still finite CEP over the frames that did localize.
    assert case.metrics["cep50_m"] is None or math.isfinite(case.metrics["cep50_m"])
