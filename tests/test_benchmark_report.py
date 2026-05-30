import json
import subprocess
import sys
from pathlib import Path

from vns.benchmark.report import render_benchmark_html, write_benchmark_report


REPO_ROOT = Path(__file__).resolve().parents[1]


def _result_json(path: Path) -> Path:
    data = {
        "name": "sample",
        "created_at": "2026-05-24T00:00:00+00:00",
        "passed": True,
        "metadata": {"matcher": "template"},
        "cases": [
            {
                "name": "exact_tile",
                "description": "sample case",
                "passed": True,
                "metrics": {
                    "total_frames": 1,
                    "valid_frames": 1,
                    "held_frames": 0,
                    "skipped_frames": 0,
                    "max_error_m": 0.1,
                    "mean_error_m": 0.1,
                    "cep90_m": 0.1,
                    "fps": 10.0,
                },
                "records": [{"error_m": 0.1, "status": "accepted", "distance": 0.0}],
            }
        ],
    }
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_write_benchmark_report_renders_html(tmp_path):
    result_path = _result_json(tmp_path / "result.json")

    html_path = write_benchmark_report(result_path)

    html = html_path.read_text(encoding="utf-8")
    assert "VBN Benchmark Report" in html
    assert "exact_tile" in html
    assert "0.100 m" in html


def test_route_cases_merge_into_one_comparison_table():
    data = {
        "name": "faiss_verify_compare",
        "passed": True,
        "metadata": {"routes": ["sweep-7"]},
        "cases": [
            {
                "name": "faiss_raw[sweep-7]",
                "passed": True,
                "metrics": {
                    "cep90_m": 3518.6, "max_error_m": 23581.9, "mean_error_m": 800.0,
                    "accepted_frames": 41, "held": 0, "false_lock_rate": 0.97,
                    "held_rate": 0.0, "evaluated_frames": 41, "total_frames": 41, "valid_frames": 41,
                },
            },
            {
                "name": "faiss_verify[sweep-7]",
                "passed": True,
                "metrics": {
                    "cep90_m": 5.40, "max_error_m": 6.30, "mean_error_m": 3.75,
                    "accepted_frames": 37, "held": 4, "false_lock_rate": 0.0,
                    "held_rate": 0.098, "evaluated_frames": 41, "total_frames": 41, "valid_frames": 37,
                },
            },
        ],
    }
    html = render_benchmark_html(data)
    # The two cases collapse into ONE route card with a raw|verify table.
    assert html.count("<h3>sweep-7</h3>") == 1
    assert "faiss_raw[sweep-7]" not in html and "faiss_verify[sweep-7]" not in html
    assert "<th>Metric</th><th>raw</th><th>verify</th>" in html
    # Both raw and verify values are shown separately.
    assert "3518.600 m" in html and "5.400 m" in html       # CEP90 raw / verify
    assert "23581.900 m" in html and "6.300 m" in html       # Max error raw / verify
    assert "0.970" in html and "0.000" in html               # false-lock rate raw / verify


def test_view_benchmark_cli_writes_report(tmp_path):
    result_path = _result_json(tmp_path / "result.json")
    output_path = tmp_path / "report.html"

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "vns.cli.view_benchmark",
            str(result_path),
            "--output",
            str(output_path),
        ],
        cwd=REPO_ROOT,
        text=True,
        capture_output=True,
        check=True,
    )

    assert output_path.exists()
    assert "Benchmark report:" in result.stdout
