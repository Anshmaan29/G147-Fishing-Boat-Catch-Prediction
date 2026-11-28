"""Shared configuration, path resolution, and hashing utilities for MP211."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import yaml


def get_project_root() -> Path:
    """Return the repository root directory (parent of src/mp211)."""
    return Path(__file__).resolve().parents[2]


def resolve_path(path_like: str | Path, root: Path | None = None) -> Path:
    """Resolve a relative path against the repository root."""
    candidate = Path(path_like)
    if candidate.is_absolute():
        return candidate
    base = root if root is not None else get_project_root()
    return base / candidate


def load_yaml(path_like: str | Path, root: Path | None = None) -> dict[str, Any]:
    """Load any YAML file safely using yaml.safe_load."""
    file_path = resolve_path(path_like, root=root)
    with file_path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping in YAML file: {file_path}")
    return data


def load_params(params_path: str | Path = "params.yaml", root: Path | None = None) -> dict[str, Any]:
    """Load pipeline parameters from params.yaml via yaml.safe_load."""
    return load_yaml(params_path, root=root)


def compute_sha256(path_like: str | Path, root: Path | None = None) -> str:
    """Compute the lowercase hex SHA-256 hash of a file without modifying it."""
    file_path = resolve_path(path_like, root=root)
    digest = hashlib.sha256()
    with file_path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()
