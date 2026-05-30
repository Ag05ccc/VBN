from pathlib import Path

import pytest

from vns.pipeline.experiment_profiles import (
    ExperimentProfileError,
    list_experiment_profiles,
    load_experiment_profile,
    parameter_to_cli_args,
    profile_to_cli_args,
)


def test_list_experiment_profiles_includes_defaults():
    profiles = list_experiment_profiles()

    assert "quick_faiss" in profiles
    assert "no_gate_baseline" in profiles


def test_load_experiment_profile_by_name():
    profile = load_experiment_profile("quick_faiss")

    assert profile.name == "quick_faiss"
    assert profile.parameters["duration"] == 120
    assert profile.parameters["no_final_window"] is True


def test_profile_to_cli_args_converts_snake_case_and_bools():
    profile = load_experiment_profile("no_gate_baseline")
    args = profile_to_cli_args(profile)

    assert "--alt-ft" in args
    assert "500" in args
    assert "--no-attitude-warp" in args
    assert "--no-gate" in args
    assert "--no-final-window" in args


def test_parameter_to_cli_args_omits_false_and_none():
    assert parameter_to_cli_args("viz", False) == []
    assert parameter_to_cli_args("distance", None) == []


def test_load_experiment_profile_rejects_unknown_parameter(tmp_path: Path):
    profile_path = tmp_path / "bad.yaml"
    profile_path.write_text(
        "name: bad\nparameters:\n  unknown_flag: true\n",
        encoding="utf-8",
    )

    with pytest.raises(ExperimentProfileError):
        load_experiment_profile(profile_path)
