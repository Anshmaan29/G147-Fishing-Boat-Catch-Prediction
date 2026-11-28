"""Exercise the rebuild command with a small, synthetic assignment ZIP."""

import hashlib
import json
import sys
from pathlib import Path
from zipfile import ZipFile

import pytest
import yaml

from scripts import rebuild_registry


@pytest.fixture
def rebuild_inputs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    checkout = tmp_path / "checkout"
    (checkout / "src").mkdir(parents=True)
    (checkout / "reports").mkdir()
    (checkout / "params.yaml").write_text("mlflow: {}\n", encoding="utf-8")
    (checkout / "reports/findings.yaml").write_text(
        "tracking:\n  best_run_id: original\n", encoding="utf-8"
    )
    (checkout / "mlflow.db").write_bytes(b"original registry")

    datasets = {
        "train.csv": b"record_id,catch_kg\n1,200\n",
        "later.csv": b"record_id,catch_kg\n2,300\n",
        "holdout_features.csv": b"record_id,trip_hours\n3,10\n",
    }
    audit = {
        "raw_sha256_verified": {name: hashlib.sha256(data).hexdigest() for name, data in datasets.items()}
    }
    (checkout / "reports/data_audit.json").write_text(json.dumps(audit), encoding="utf-8")
    archive_path = tmp_path / "G147_MP211.zip"
    with ZipFile(archive_path, "w") as archive:
        for name, data in datasets.items():
            archive.writestr(f"G147_MP211/data/{name}", data)
    monkeypatch.setattr(rebuild_registry, "PROJECT_ROOT", checkout)
    return checkout, archive_path, datasets


def test_rebuild_runs_all_stages_in_a_new_registry(
    rebuild_inputs, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    checkout, archive_path, datasets = rebuild_inputs
    output = tmp_path / "new registry"
    commands = []

    def run(command, *, cwd, env, check):
        assert cwd == output
        assert env["PYTHONPATH"] == str(output / "src")
        assert env["MLFLOW_REGISTRY_URI"] == "sqlite:///mlflow.db"
        assert check
        for name, data in datasets.items():
            assert (cwd / "data/raw" / name).read_bytes() == data
        if command[2] == "mp211.train":
            (cwd / "reports/training_metrics.json").write_text(
                '{"best_run_id": "rebuilt"}', encoding="utf-8"
            )
        commands.append(command)

    monkeypatch.setattr(rebuild_registry.subprocess, "run", run)
    rebuild_registry.rebuild_registry(archive_path, output)

    assert commands == [
        [sys.executable, "-m", "mp211.data", "--clean", "--save-audit"],
        [sys.executable, "-m", "mp211.train"],
        [sys.executable, "-m", "mp211.monitoring"],
        [sys.executable, "-m", "mp211.predict"],
    ]
    rebuilt_findings = yaml.safe_load((output / "reports/findings.yaml").read_text(encoding="utf-8"))
    assert rebuilt_findings["tracking"]["best_run_id"] == "rebuilt"
    assert (checkout / "mlflow.db").read_bytes() == b"original registry"
    assert not (checkout / "data").exists()


def test_rebuild_rejects_modified_data_before_creating_output(rebuild_inputs, tmp_path: Path):
    _, archive_path, _ = rebuild_inputs
    with ZipFile(archive_path, "w") as archive:
        archive.writestr("G147_MP211/data/train.csv", b"wrong data")
    output = tmp_path / "rebuild"

    with pytest.raises(ValueError, match="train.csv does not match"):
        rebuild_registry.rebuild_registry(archive_path, output)

    assert not output.exists()


def test_rebuild_refuses_to_overwrite_existing_registry(rebuild_inputs):
    checkout, archive_path, _ = rebuild_inputs

    with pytest.raises(FileExistsError):
        rebuild_registry.rebuild_registry(archive_path, checkout)

    assert (checkout / "mlflow.db").read_bytes() == b"original registry"
