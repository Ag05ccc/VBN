"""DataTest -- replay real open-source aerial datasets "as a real flight".

A self-contained, loosely-coupled harness for benchmarking the VNS localization
pipeline on REAL captured imagery (UAV-VisLoc, AerialVL, ...). Point it at an
extracted dataset, pick a sequence/zoom, and it:

  1. builds a georeferenced reference DB from the sequence's shipped satellite
     ortho (slice -> tile DB -> DINOv3 features -> FAISS index -> mosaic), and
  2. replays the real frames through the PROVEN matcher (the same
     ``RealDataBenchmarkRunner`` + metric stack), producing a real-imagery CEP.

Coupling is deliberately minimal: this package only *imports* existing modules
(adapters in ``vns.datasets``, the sibling ``RealDataBenchmarkRunner``, the
``vns.pipeline`` preparation/matcher functions, ``TileMosaic``). It adds NOTHING
to ``vns/runtime/test_flight.py`` or the synthetic pipeline. As new open-source
datasets are dropped in, add an adapter and run the same entry point.

Entry points::

    from vns.datatest import DataTestConfig, run_datatest
    res = run_datatest(DataTestConfig(dataset="uav_visloc", sequence_id="03"))

    # or the CLI:
    python -m vns.datatest --dataset uav_visloc --seq 03 --smoke
"""

from __future__ import annotations

from vns.datatest.config import Bbox, DataTestConfig
from vns.datatest.ortho_tiler import ingest_ortho
from vns.datatest.reference_db import ReferenceDB, build_reference_db
from vns.datatest.runner import DataTestResult, run_datatest, run_datatest_pipeline
from vns.datatest.visualize import render_datatest_map
from vns.datatest.automation import (
    CameraStreamCheck,
    DataTestAutomationOptions,
    DataTestAutomationReport,
    ModeCheck,
    run_datatest_automation,
)

__all__ = [
    "Bbox",
    "CameraStreamCheck",
    "DataTestConfig",
    "DataTestAutomationOptions",
    "DataTestAutomationReport",
    "DataTestResult",
    "ModeCheck",
    "ReferenceDB",
    "build_reference_db",
    "ingest_ortho",
    "render_datatest_map",
    "run_datatest",
    "run_datatest_automation",
    "run_datatest_pipeline",
]
