"""Fine-zoom LightGlue verify gate (additive, default-OFF).

These tests exercise the WIRING with no GPU and no real models:

* ``matcher_factory.build_matcher_bundle`` routes the verifier's LightGlue
  matcher to a FINER mosaic when ``verify_fine_zoom`` is on AND one is supplied,
  and falls back to the coarse retrieval mosaic otherwise (the default path).
* ``reference_db.build_verify_mosaic`` re-tiles the dataset ortho at the finer
  zoom (default ``zoom + 2``), produces a finer-GSD mosaic, and returns ``None``
  for the off / atlas_esri / non-finer-zoom cases (documented limitations).
* ``DataTestConfig`` carries the new flags with safe defaults.

The heavy DINOv3 + FAISS + SuperPoint path is exercised by the manual GPU
benchmark (see docs/MODULE_STATUS.md), not here.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from vns.datasets.base import DatasetSequence
from vns.datatest.config import DataTestConfig
from vns.datatest.reference_db import _resolve_verify_zoom, build_verify_mosaic
from vns.pipeline import matcher_factory
from vns.pipeline.matcher_factory import MatcherFactoryOptions, build_matcher_bundle
from vns.tiles.database import TileDatabase

# A small AOI + zoom that yields a handful of tiles (mirrors test_datatest.py).
_BBOX = (39.30, 39.33, 30.90, 30.93)  # (lat_min, lat_max, lon_min, lon_max)
_ZOOM = 15


# ---------------------------------------------------------------------------
# factory: verifier renders from the finer mosaic only when wired on
# ---------------------------------------------------------------------------


class _FakeMosaic:
    """Stand-in for TileMosaic; the matcher only reads .gsd_m here."""

    def __init__(self, gsd_m: float) -> None:
        self.gsd_m = gsd_m


class _RecordingLightGlueMatcher:
    """Captures which mosaic the verifier matcher was built against."""

    def __init__(self, mosaic, **kwargs) -> None:
        self.mosaic = mosaic
        self.kwargs = kwargs


def _patch_faiss_stack(monkeypatch) -> None:
    """Replace the heavy FAISS + descriptor + LightGlue construction with fakes."""

    class _FakeExtractor:
        pass

    class _FakeFaissIndex:
        def __init__(self, use_gpu=True):
            self.use_gpu = use_gpu

        def load(self, index_path, metadata_path):
            self.ntotal = 1

    monkeypatch.setattr(
        matcher_factory, "build_descriptor_extractor", lambda cfg: _FakeExtractor()
    )
    import vns.matching.faiss_index as faiss_index

    monkeypatch.setattr(faiss_index, "FaissIndex", _FakeFaissIndex)
    import vns.matching.lightglue_matcher as lg

    monkeypatch.setattr(lg, "LightGlueMatcher", _RecordingLightGlueMatcher)


_CFG = {
    "features": {"backbone": "dinov3", "descriptor": "vlad", "model": "m", "device": "cpu"},
    "matching": {"index_path": "x.index", "metadata_path": "x.npy"},
}


def test_verify_fine_zoom_renders_from_finer_mosaic(monkeypatch) -> None:
    _patch_faiss_stack(monkeypatch)
    coarse = _FakeMosaic(gsd_m=4.0)
    finer = _FakeMosaic(gsd_m=1.0)

    bundle = build_matcher_bundle(
        _CFG,
        coarse,
        object(),
        MatcherFactoryOptions(use_gpu=False, lightglue_verify=True, verify_fine_zoom=True),
        verify_mosaic=finer,
    )

    # The verifier's LightGlue matcher must be built against the FINER mosaic.
    assert bundle.verifier is not None
    assert bundle.verifier.lightglue_matcher.mosaic is finer
    assert bundle.lightglue_matcher.mosaic is finer


def test_verify_fine_zoom_off_uses_coarse_mosaic(monkeypatch) -> None:
    _patch_faiss_stack(monkeypatch)
    coarse = _FakeMosaic(gsd_m=4.0)
    finer = _FakeMosaic(gsd_m=1.0)

    # Flag OFF -> coarse mosaic even if a finer one is supplied (default path).
    bundle = build_matcher_bundle(
        _CFG,
        coarse,
        object(),
        MatcherFactoryOptions(use_gpu=False, lightglue_verify=True, verify_fine_zoom=False),
        verify_mosaic=finer,
    )
    assert bundle.verifier.lightglue_matcher.mosaic is coarse


def test_verify_fine_zoom_on_without_finer_falls_back_to_coarse(monkeypatch) -> None:
    _patch_faiss_stack(monkeypatch)
    coarse = _FakeMosaic(gsd_m=4.0)

    # Flag ON but no finer mosaic available -> graceful fallback to coarse.
    bundle = build_matcher_bundle(
        _CFG,
        coarse,
        object(),
        MatcherFactoryOptions(use_gpu=False, lightglue_verify=True, verify_fine_zoom=True),
        verify_mosaic=None,
    )
    assert bundle.verifier.lightglue_matcher.mosaic is coarse


def test_verify_mosaic_ignored_when_lightglue_verify_off(monkeypatch) -> None:
    _patch_faiss_stack(monkeypatch)
    coarse = _FakeMosaic(gsd_m=4.0)
    finer = _FakeMosaic(gsd_m=1.0)

    # No verifier built at all when lightglue_verify is off; finer mosaic is moot.
    bundle = build_matcher_bundle(
        _CFG,
        coarse,
        object(),
        MatcherFactoryOptions(use_gpu=False, lightglue_verify=False, verify_fine_zoom=True),
        verify_mosaic=finer,
    )
    assert bundle.verifier is None
    assert bundle.lightglue_matcher is None


# ---------------------------------------------------------------------------
# reference_db.build_verify_mosaic + _resolve_verify_zoom
# ---------------------------------------------------------------------------


def _resolve_only_cfg(**kw) -> DataTestConfig:
    return DataTestConfig(zoom=_ZOOM, **kw)


def test_resolve_verify_zoom_default_is_zoom_plus_two() -> None:
    assert _resolve_verify_zoom(_resolve_only_cfg()) == _ZOOM + 2


def test_resolve_verify_zoom_respects_explicit() -> None:
    assert _resolve_verify_zoom(_resolve_only_cfg(verify_reference_zoom=18)) == 18


def _make_ortho(path: Path, w: int = 1200, h: int = 900) -> Path:
    rng = np.random.default_rng(11)
    arr = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
    Image.fromarray(arr).save(path)
    return path


def _seq(sat: Path | None) -> DatasetSequence:
    return DatasetSequence(
        sequence_id="03",
        dataset_name="uav_visloc",
        frames=(),
        satellite_map_path=sat,
        metadata={},
    )


def test_build_verify_mosaic_off_returns_none(tmp_path: Path) -> None:
    sat = _make_ortho(tmp_path / "sat.tif")
    cfg = DataTestConfig(zoom=_ZOOM, work_dir=tmp_path / "wd", verify_fine_zoom=False)
    assert build_verify_mosaic(cfg, _seq(sat), _BBOX) is None


def test_build_verify_mosaic_builds_finer_mosaic(tmp_path: Path) -> None:
    sat = _make_ortho(tmp_path / "sat.tif")
    cfg = DataTestConfig(
        zoom=_ZOOM, work_dir=tmp_path / "wd", verify_fine_zoom=True,
        reference_source="dataset_ortho",
    )
    built = build_verify_mosaic(cfg, _seq(sat), _BBOX)
    assert built is not None
    mosaic, verify_zoom = built
    # Finer zoom (default zoom+2) => smaller (finer) GSD than a coarse-zoom mosaic.
    assert verify_zoom == _ZOOM + 2
    assert mosaic.zoom == _ZOOM + 2
    coarse = TileMosaic_gsd(_BBOX, _ZOOM)
    assert mosaic.gsd_m < coarse
    # Finer tiles live in their OWN db/dir, separate from the coarse retrieval db.
    verify_db = TileDatabase(cfg.work_dir / f"verify_tile_db_z{verify_zoom}.sqlite")
    assert verify_db.count(zoom=verify_zoom) > 0


def test_build_verify_mosaic_respects_explicit_zoom(tmp_path: Path) -> None:
    sat = _make_ortho(tmp_path / "sat.tif")
    cfg = DataTestConfig(
        zoom=_ZOOM, work_dir=tmp_path / "wd", verify_fine_zoom=True,
        verify_reference_zoom=_ZOOM + 1,
    )
    built = build_verify_mosaic(cfg, _seq(sat), _BBOX)
    assert built is not None
    _, verify_zoom = built
    assert verify_zoom == _ZOOM + 1


def test_build_verify_mosaic_atlas_esri_returns_none(tmp_path: Path) -> None:
    # atlas_esri ships only coarse downloaded tiles -> no full-res ortho to re-tile.
    cfg = DataTestConfig(
        zoom=_ZOOM, work_dir=tmp_path / "wd", verify_fine_zoom=True,
        reference_source="atlas_esri",
    )
    sat = _make_ortho(tmp_path / "sat.tif")
    assert build_verify_mosaic(cfg, _seq(sat), _BBOX) is None


def test_build_verify_mosaic_non_finer_zoom_returns_none(tmp_path: Path) -> None:
    # Requesting a "finer" zoom that is not actually finer than retrieval -> skip.
    sat = _make_ortho(tmp_path / "sat.tif")
    cfg = DataTestConfig(
        zoom=_ZOOM, work_dir=tmp_path / "wd", verify_fine_zoom=True,
        verify_reference_zoom=_ZOOM,  # equal, not finer
    )
    assert build_verify_mosaic(cfg, _seq(sat), _BBOX) is None


def test_build_verify_mosaic_no_ortho_returns_none(tmp_path: Path) -> None:
    cfg = DataTestConfig(
        zoom=_ZOOM, work_dir=tmp_path / "wd", verify_fine_zoom=True,
        reference_source="dataset_ortho",
    )
    assert build_verify_mosaic(cfg, _seq(None), _BBOX) is None


# ---------------------------------------------------------------------------
# DataTestConfig defaults
# ---------------------------------------------------------------------------


def test_datatest_config_fine_zoom_defaults_off() -> None:
    cfg = DataTestConfig()
    assert cfg.verify_fine_zoom is False
    assert cfg.verify_reference_zoom is None


# ---------------------------------------------------------------------------
# helper: coarse mosaic GSD for the comparison above (avoids tiling twice)
# ---------------------------------------------------------------------------


def TileMosaic_gsd(bbox, zoom: int) -> float:
    """Analytic mosaic GSD (m/px) at the bbox center latitude for ``zoom``."""
    import math

    lat_c = 0.5 * (bbox[0] + bbox[1])
    return 40_075_016.686 * math.cos(math.radians(lat_c)) / (256 * 2 ** zoom)
