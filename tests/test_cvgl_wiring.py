"""Wiring tests for the CVGL descriptor adapters (no model downloads).

Locks in: (1) the default DINOv3 work_dir naming is UNCHANGED, (2) non-default
backbones get their own work_dir (per-model feature/index caches must not
clobber the dinov3 ones), (3) DataTestConfig.build_cfg carries the checkpoint
through to the features cfg, (4) factory dispatch for the new backbones exists
and fails loudly (missing asset) rather than silently falling through.
"""

from pathlib import Path

import pytest

from vns.datatest.config import DataTestConfig
from vns.features.descriptor_factory import build_descriptor_extractor


def test_default_dinov3_workdir_unchanged():
    cfg = DataTestConfig(dataset="uav_visloc", sequence_id="03", zoom=16)
    assert cfg.work_dir == Path("data/datatest/uav_visloc_03_z16")


def test_non_default_backbone_gets_own_workdir():
    cfg = DataTestConfig(
        dataset="uav_visloc", sequence_id="03", zoom=16,
        backbone="game4loc", descriptor="global",
        model="vit_base_patch16_rope_reg1_gap_256.sbb_in1k",
        checkpoint="data/models/game4loc/ckpt.pth",
    )
    assert cfg.work_dir == Path("data/datatest/uav_visloc_03_z16_game4loc")


def test_build_cfg_carries_checkpoint():
    cfg = DataTestConfig(
        dataset="uav_visloc", sequence_id="03", zoom=16,
        backbone="game4loc", descriptor="global", model="m",
        checkpoint="data/models/game4loc/ckpt.pth",
    )
    feats = cfg.build_cfg((0.0, 1.0, 0.0, 1.0))["features"]
    assert feats["backbone"] == "game4loc"
    assert feats["checkpoint"] == "data/models/game4loc/ckpt.pth"

    default = DataTestConfig(dataset="uav_visloc", sequence_id="03", zoom=16)
    assert default.build_cfg((0.0, 1.0, 0.0, 1.0))["features"]["checkpoint"] is None


def test_factory_anyloc_fails_loudly_without_vocabulary():
    with pytest.raises((FileNotFoundError, TypeError)):
        build_descriptor_extractor({
            "features": {
                "backbone": "anyloc", "descriptor": "vlad",
                "model": "dinov2_vitg14",
                "checkpoint": "/nonexistent/c_centers.pt",
            }
        })


def test_factory_unknown_backbone_still_raises():
    with pytest.raises(ValueError):
        build_descriptor_extractor({
            "features": {"backbone": "nope", "descriptor": "what"}
        })
