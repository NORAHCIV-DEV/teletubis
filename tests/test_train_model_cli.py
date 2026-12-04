from pathlib import Path
import subprocess
import sys

import pytest

from train_model import DATASET_FILES, _cli_paths


@pytest.mark.parametrize("use_artifacts", [False, True])
def test_training_cli_keeps_documented_destinations(tmp_path, use_artifacts):
    dataset, output = _cli_paths(tmp_path, "B", None, use_artifacts_dir=use_artifacts)
    assert dataset == tmp_path / DATASET_FILES["B"]
    assert output == (tmp_path / "artifacts" if use_artifacts else tmp_path)


@pytest.mark.parametrize("override", ["../outside.csv", "nested/not-csv.txt"])
def test_training_cli_rejects_dataset_outside_contract(tmp_path, override):
    with pytest.raises(ValueError, match="debe ser un CSV"):
        _cli_paths(tmp_path, "A", Path(override), use_artifacts_dir=False)


def test_training_cli_rejects_outside_symlinks(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    csv = outside / "outside.csv"
    csv.touch()
    alias = project / "local.csv"
    alias.symlink_to(csv)
    with pytest.raises(ValueError, match="debe ser un CSV"):
        _cli_paths(project, "A", alias, use_artifacts_dir=False)

    manifest = project / "manifest_scenario_b.json"
    manifest.symlink_to(outside / manifest.name)
    with pytest.raises(ValueError, match="manifiesto"):
        _cli_paths(project, "B", None, use_artifacts_dir=False)

    (project / "artifacts").symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="enlaces simbólicos"):
        _cli_paths(project, "A", None, use_artifacts_dir=True)

    target = outside / "model.joblib"
    (project / "modelo_deslizamientos.joblib").symlink_to(target)
    with pytest.raises(ValueError, match="enlaces simbólicos"):
        _cli_paths(project, "A", None, use_artifacts_dir=False)
    assert not target.exists()


def test_training_entrypoint_rejects_external_output(tmp_path):
    script = Path(__file__).resolve().parents[1] / "train_model.py"
    external = tmp_path / "external"
    result = subprocess.run(
        [sys.executable, str(script), "--scenario", "B", "--output-dir", str(external)],
        capture_output=True, text=True, check=False,
    )
    assert result.returncode == 2
    assert "--output-dir" in result.stderr
    assert not external.exists()
