import json
import subprocess
import sys
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.benchmark


def test_run_benchmark_cli_writes_json(tmp_path):
    json_path = tmp_path / "benchmark.json"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "vns.cli.run_benchmark",
            "--output-dir",
            str(tmp_path / "golden"),
            "--json",
            str(json_path),
        ],
        cwd=REPO_ROOT,
        text=True,
        capture_output=True,
        check=True,
    )

    data = json.loads(json_path.read_text(encoding="utf-8"))
    assert "Benchmark suite: golden_controlled" in result.stdout
    assert data["passed"] is True
