from pathlib import Path

from PIL import Image

from vns.datatest.automation import (
    DataTestAutomationOptions,
    check_camera_stream,
    run_datatest_automation,
)
from vns.datatest.runner import DataTestResult


def test_camera_stream_check_decodes_raw_frames(tmp_path, monkeypatch):
    paths = []
    for i in range(3):
        p = tmp_path / f"{i}.jpg"
        Image.new("RGB", (32, 24), color=(i, 10, 20)).save(p)
        paths.append(p)

    import vns.datatest.automation as automation

    monkeypatch.setattr(
        automation,
        "inspect_payload",
        lambda dataset, sequence_id, max_points=1: {
            "dataset": dataset,
            "sequence_id": sequence_id,
            "n_frames": len(paths),
        },
    )
    monkeypatch.setattr(
        automation,
        "inspect_frame_path",
        lambda dataset, sequence_id, i: paths[i] if 0 <= i < len(paths) else None,
    )

    result = check_camera_stream("sample", "03", fps=4.0, frames=3)

    assert result.passed
    assert result.checked_frames == 3
    assert result.missing_frames == []
    assert result.decode_errors == []
    assert result.mean_decode_ms is not None


def test_run_datatest_automation_runs_modes_and_writes_report(tmp_path, monkeypatch):
    paths = []
    for i in range(2):
        p = tmp_path / f"{i}.jpg"
        Image.new("RGB", (16, 16), color=(i, 0, 0)).save(p)
        paths.append(p)

    import vns.datatest.automation as automation

    monkeypatch.setattr(
        automation,
        "inspect_payload",
        lambda dataset, sequence_id, max_points=1: {
            "dataset": dataset,
            "sequence_id": sequence_id,
            "n_frames": len(paths),
        },
    )
    monkeypatch.setattr(
        automation,
        "inspect_frame_path",
        lambda dataset, sequence_id, i: paths[i] if 0 <= i < len(paths) else None,
    )

    calls = []

    def fake_run_mode(cfg, mode):
        calls.append((mode, cfg.reference_source, cfg.max_frames, cfg.result_dir.name))
        return DataTestResult(
            dataset="uav_visloc",
            sequence_id="03",
            n_tiles=4,
            n_frames=cfg.max_frames or 0,
            evaluated_frames=cfg.max_frames or 0,
            cep50_m=12.0,
            cep90_m=20.0,
            held_rate=0.0,
            passed=True,
            bbox=(1.0, 2.0, 3.0, 4.0),
            result_json=cfg.result_json,
            suite=None,
            events=[],
        )

    report = run_datatest_automation(
        DataTestAutomationOptions(
            dataset="uav_visloc_sample",
            sequence_id="03",
            reference_source="atlas_esri",
            modes=("low_rate", "high_rate", "fusion"),
            max_frames=2,
            camera_frames=2,
            result_root=tmp_path / "runs",
        ),
        run_mode=fake_run_mode,
    )

    assert report.passed
    assert [c[0] for c in calls] == ["low_rate", "high_rate", "fusion"]
    assert all(c[1] == "atlas_esri" for c in calls)
    assert all(c[2] == 2 for c in calls)
    assert report.report_path.exists()
    assert "atlas_esri" in report.report_path.read_text(encoding="utf-8")
