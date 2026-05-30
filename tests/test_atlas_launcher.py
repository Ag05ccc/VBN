import sys

from vns.cli import atlas_viewer as launcher


def test_legacy_tile_viewer_forwards_atlas_arguments(monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        ["tile_viewer.py", "--port", "8080", "--no-browser"],
    )

    args = launcher.parse_args()

    assert args.atlas_args == ["--port", "8080", "--no-browser"]


def test_legacy_tile_viewer_main_runs_atlas_script(monkeypatch):
    calls = {}
    monkeypatch.setattr(
        sys,
        "argv",
        ["tile_viewer.py", "--port", "8080", "--no-browser"],
    )

    def fake_run_path(path, run_name):
        calls["path"] = path
        calls["run_name"] = run_name
        calls["argv"] = list(sys.argv)

    monkeypatch.setattr(launcher.runpy, "run_path", fake_run_path)

    launcher.main()

    assert calls["path"].endswith("Atlas/scripts/tile_viewer.py")
    assert calls["run_name"] == "__main__"
    assert calls["argv"][1:] == ["--port", "8080", "--no-browser"]
