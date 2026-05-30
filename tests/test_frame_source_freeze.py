"""STEP-0 freeze guard: ``match_frame(frame_source=None)`` is byte-identical.

STEP 0 of the two-track plan adds a kwarg-only ``frame_source`` parameter to
``vns.pipeline.frame_matcher.match_frame``. The contract: when ``frame_source``
is unset (``None``, the default), the pipeline behaves EXACTLY as it did before
the seam existed. This test re-runs the deterministic golden flight (the runner
does not pass a ``frame_source``, so the default path is exercised) and asserts
the resulting event stream matches the committed golden oracle, key-set and
values, with base64 image blobs compared by presence+shape+byte-length.

Oracle + flight builder live in ``scripts/build_frame_source_freeze_oracle.py``;
re-generate the oracle with that script if the (intended) behavior ever changes.
"""

from __future__ import annotations

import importlib.util
import inspect
import json
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_ORACLE_PATH = _REPO_ROOT / "tests" / "fixtures" / "frame_source_freeze_oracle.json"


def _load_oracle_builder():
    path = _REPO_ROOT / "scripts" / "build_frame_source_freeze_oracle.py"
    spec = importlib.util.spec_from_file_location("frame_source_freeze_oracle_builder", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_match_frame_accepts_kwarg_only_frame_source_defaulting_none():
    """The frozen seam exists, is keyword-only, and defaults to None."""
    from vns.pipeline.frame_matcher import match_frame

    params = inspect.signature(match_frame).parameters
    assert "frame_source" in params
    param = params["frame_source"]
    assert param.kind is inspect.Parameter.KEYWORD_ONLY
    assert param.default is None


def test_none_path_event_stream_matches_golden_oracle(tmp_path):
    """Re-running the golden flight with frame_source unset reproduces the oracle."""
    builder = _load_oracle_builder()
    oracle = json.loads(_ORACLE_PATH.read_text(encoding="utf-8"))
    expected_events = oracle["events"]

    actual_events = builder.run_freeze_flight(tmp_path)

    # Same number of frames.
    assert len(actual_events) == len(expected_events), (
        f"frame count drift: got {len(actual_events)}, oracle has {len(expected_events)}"
    )

    for index, (actual, expected) in enumerate(zip(actual_events, expected_events)):
        # Key set must be identical (additive-only schema guard).
        assert actual.keys() == expected.keys(), (
            f"event {index} key-set drift: "
            f"extra={set(actual) - set(expected)}, missing={set(expected) - set(actual)}"
        )
        # Values must match exactly. Blobs are already reduced to
        # presence+shape+byte-length by reduce_event in the builder, so a frame
        # render that drifted by even one byte would fail here.
        assert actual == expected, f"event {index} value drift vs oracle"


def test_oracle_blobs_are_reduced_not_raw_bytes():
    """The committed oracle must keep image blobs as fingerprints, not raw b64."""
    oracle = json.loads(_ORACLE_PATH.read_text(encoding="utf-8"))
    frame = oracle["events"][0]["camera_frame_b64"]
    assert isinstance(frame, dict)
    assert frame["present"] is True
    assert frame["width"] > 0 and frame["height"] > 0
    assert frame["n_bytes"] > 0
