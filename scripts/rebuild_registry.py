"""Rebuild the local MP211 MLflow registry in a new directory."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_FILES = ("train.csv", "later.csv", "holdout_features.csv")
STAGES = (
    ("mp211.data", "--clean", "--save-audit"),
    ("mp211.train",),
    ("mp211.monitoring",),
    ("mp211.predict",),
)

#not defining that.
def rebuild_registry(archive_path: Path, output_dir: Path) -> None:
    output_dir = output_dir.expanduser().resolve()
    audit = json.loads((PROJECT_ROOT / "reports/data_audit.json").read_text(encoding="utf-8"))

    datasets: dict[str, bytes] = {}
    with ZipFile(archive_path.expanduser()) as archive:
        for filename in RAW_FILES:
            
            member = f"G147_MP211/data/{filename}"
            try:
                with archive.open(member) as source:
                    # Each original CSV is under 100 KiB. Bound reads before checking the hash.
                    content = source.read(100 * 1024)
            except KeyError as exc:
                raise ValueError(f"The G147 archive is missing {member}.") from exc
            if hashlib.sha256(content).hexdigest() != audit["raw_sha256_verified"][filename]:
                raise ValueError(f"{filename} does not match the original G147 data checksum.")
            datasets[filename] = content

    # MLflow stores absolute artifact paths, so run in the final directory from the start.
    output_dir.mkdir(parents=True, exist_ok=False)
    shutil.copytree(
        PROJECT_ROOT / "src", output_dir / "src", ignore=shutil.ignore_patterns("__pycache__")
    )
    shutil.copy2(PROJECT_ROOT / "params.yaml", output_dir / "params.yaml")
    raw_dir = output_dir / "data/raw"
    raw_dir.mkdir(parents=True)
    for filename, content in datasets.items():
        (raw_dir / filename).write_bytes(content)
    findings = output_dir / "reports/findings.yaml"
    findings.parent.mkdir()
    shutil.copy2(PROJECT_ROOT / "reports/findings.yaml", findings)

    env = {
        **os.environ,
        "PYTHONPATH": str(output_dir / "src"),
        "MLFLOW_REGISTRY_URI": "sqlite:///mlflow.db",
        
    }
    for module, *flags in STAGES:
        subprocess.run([sys.executable, "-m", module, *flags], cwd=output_dir, env=env, check=True)

    training = json.loads((output_dir / "reports/training_metrics.json").read_text(encoding="utf-8"))
    findings_data = yaml.safe_load(findings.read_text(encoding="utf-8"))
    findings_data["tracking"]["best_run_id"] = training["best_run_id"]
    findings.write_text(yaml.safe_dump(findings_data, sort_keys=False), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Path to the original G147_MP211.zip")
    parser.add_argument("output_dir", type=Path, help="New directory for the rebuilt registry and outputs")
    args = parser.parse_args()
    try:
        rebuild_registry(args.archive, args.output_dir)
    except FileExistsError:
        parser.error(f"Output directory already exists. Choose a new path: {args.output_dir}")
    except (BadZipFile, OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"Registry rebuild failed: {exc}\n")
    print(f"Rebuilt MLflow registry: {args.output_dir.expanduser().resolve() / 'mlflow.db'}")


if __name__ == "__main__":
    main()
