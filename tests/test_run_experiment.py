import importlib.util
import sys
from pathlib import Path

from vns.cli import run_experiment as cli_module
from vns.tiles.database import TileDatabase


def _load_run_experiment():
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "run_experiment.py"
    spec = importlib.util.spec_from_file_location("run_experiment", script_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_build_experiment_command_uses_dataset_and_profile():
    module = _load_run_experiment()

    command = module.build_experiment_command(
        dataset_config="atlas_local",
        experiment_name="quick_faiss",
    )

    assert command[0] == sys.executable
    assert command[1].endswith("scripts/run_jsbsim_loop.py")
    assert command[2:4] == ["--config", "configs/atlas_local.yaml"]
    assert "--duration" in command
    assert "120" in command
    assert "--no-final-window" in command


def test_build_experiment_command_appends_extra_args():
    module = _load_run_experiment()

    command = module.build_experiment_command(
        dataset_config="atlas_local",
        experiment_name="quick_faiss",
        extra_args=["--", "--duration", "5", "--route", "diagonal"],
    )

    assert command[-4:] == ["--duration", "5", "--route", "diagonal"]


def test_faiss_preflight_reports_missing_artifacts(tmp_path):
    db_path = tmp_path / "tiles.sqlite"
    db = TileDatabase(db_path)
    db.insert_tile(15, 1, 1, 10.0, 20.0, "tile.png")
    config_path = tmp_path / "dataset.yaml"
    config_path.write_text(
        f"""
tiles:
  zoom: 15
database:
  path: "{db_path}"
features:
  store_path: "{tmp_path / 'missing.h5'}"
matching:
  index_path: "{tmp_path / 'missing.index'}"
  metadata_path: "{tmp_path / 'missing.npy'}"
""",
        encoding="utf-8",
    )
    profile = cli_module.load_experiment_profile("quick_faiss")

    error = cli_module._preflight_dataset(config_path, profile)

    assert "prepared artifacts are missing" in error


def test_template_preflight_does_not_require_faiss(tmp_path):
    db_path = tmp_path / "tiles.sqlite"
    db = TileDatabase(db_path)
    db.insert_tile(15, 1, 1, 10.0, 20.0, "tile.png")
    profile_path = tmp_path / "template.yaml"
    profile_path.write_text(
        """
name: template
parameters:
  template: true
""",
        encoding="utf-8",
    )
    config_path = tmp_path / "dataset.yaml"
    config_path.write_text(
        f"""
tiles:
  zoom: 15
database:
  path: "{db_path}"
""",
        encoding="utf-8",
    )
    profile = cli_module.load_experiment_profile(profile_path)

    assert cli_module._preflight_dataset(config_path, profile) is None
