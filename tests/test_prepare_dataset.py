import argparse
import sys
from pathlib import Path

from vns.cli import prepare_dataset as module


def _args(**overrides):
    defaults = {
        "skip_features": False,
        "skip_index": False,
        "crop_index": False,
        "zoom": None,
        "model": None,
        "batch_size": None,
        "device": None,
        "index_type": None,
        "overwrite": False,
        "no_gpu": False,
        "dry_run": False,
    }
    defaults.update(overrides)
    return argparse.Namespace(**defaults)


def test_build_options_maps_cli_overrides():
    options = module.build_options(
        _args(
            zoom=17,
            model="dinov2_vits14",
            batch_size=8,
            device="cpu",
            index_type="ivf",
            overwrite=True,
            no_gpu=True,
            skip_features=True,
        )
    )

    assert options.features.zoom == 17
    assert options.features.model_name == "dinov2_vits14"
    assert options.features.batch_size == 8
    assert options.features.device == "cpu"
    assert options.features.overwrite
    assert options.index.index_type == "ivf"
    assert not options.index.use_gpu
    assert options.skip_features


def test_build_crop_index_command_is_optional():
    assert module.build_crop_index_command(_args(), Path("configs/atlas_local.yaml")) is None

    command = module.build_crop_index_command(
        _args(crop_index=True, device="cpu", batch_size=8),
        Path("configs/atlas_local.yaml"),
    )

    assert command[0] == sys.executable
    assert command[1].endswith("scripts/build_crop_index.py")
    assert command[-4:] == ["--device", "cpu", "--batch-size", "8"]


def test_run_crop_index_command_dry_run_does_not_call_subprocess(monkeypatch):
    called = []

    def fake_run(*args, **kwargs):
        called.append((args, kwargs))

    monkeypatch.setattr(module.subprocess, "run", fake_run)
    module.run_crop_index_command(["python", "fake.py"], dry_run=True)

    assert called == []
