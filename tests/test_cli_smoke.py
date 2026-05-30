import json
import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]


def _run_script(*args):
    return subprocess.run(
        [sys.executable, *args],
        cwd=REPO_ROOT,
        text=True,
        capture_output=True,
        check=True,
    )


def test_prepare_dataset_dry_run_smoke():
    result = _run_script(
        "scripts/prepare_dataset.py",
        "--config",
        "atlas_local",
        "--dry-run",
        "--no-gpu",
    )

    assert "Would extract tile features" in result.stderr
    assert "Would build FAISS index" in result.stderr


def test_run_experiment_list_smoke():
    result = _run_script("scripts/run_experiment.py", "--list")

    assert "Dataset profiles:" in result.stderr
    assert "Experiment profiles:" in result.stderr
    assert "quick_faiss" in result.stderr


def test_run_experiment_dry_run_smoke():
    result = _run_script(
        "scripts/run_experiment.py",
        "--dataset",
        "atlas_local",
        "--experiment",
        "quick_faiss",
        "--dry-run",
    )

    assert "run_jsbsim_loop.py" in result.stderr
    assert "--no-final-window" in result.stderr


def test_inspect_dataset_json_smoke():
    result = _run_script("scripts/inspect_dataset.py", "--config", "atlas_local", "--json")
    data = json.loads(result.stdout)

    assert data["dataset_name"] == "atlas_local"
    assert "ready_for_localization" in data


def test_run_benchmark_smoke(tmp_path):
    result = _run_script(
        "-m",
        "vns.cli.run_benchmark",
        "--output-dir",
        str(tmp_path / "golden"),
    )

    assert "Benchmark suite: golden_controlled" in result.stdout
    assert "Passed: True" in result.stdout
