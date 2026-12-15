"""Run metadata and checksums required by the model-v2 artifact contract."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def git_state(repo: str | Path) -> dict[str, Any]:
    root = Path(repo)
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True, stderr=subprocess.DEVNULL
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=root, text=True, stderr=subprocess.DEVNULL
        )
        return {"commit": commit, "short_commit": commit[:7], "dirty": bool(status.strip())}
    except (subprocess.CalledProcessError, FileNotFoundError):
        return {"commit": "unknown", "short_commit": "unknown", "dirty": False}


def runtime_versions() -> dict[str, str]:
    packages = ("jax", "jaxlib", "numpy", "scipy", "pandas", "pyyaml")
    versions: dict[str, str] = {}
    for package in packages:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "unavailable"
    return versions


def write_run_manifest(
    path: str | Path,
    *,
    issue: int,
    command: list[str],
    run_config_path: Path,
    run_config_sha256: str,
    frozen_config_path: Path,
    frozen_config_sha256: str,
    artifact_id: str,
    profile: str,
    paper_eligible: bool,
    git: dict[str, Any],
) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    run_snapshot = destination.parent / "run_config.snapshot.yaml"
    frozen_snapshot = destination.parent / "frozen_config.snapshot.yaml"
    run_snapshot.write_bytes(run_config_path.read_bytes())
    frozen_snapshot.write_bytes(frozen_config_path.read_bytes())
    payload = {
        "schema_version": 1,
        "model_version": "model-v2",
        "issue": issue,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "command": command,
        "run_config": str(run_config_path),
        "run_config_sha256": run_config_sha256,
        "run_config_snapshot": run_snapshot.name,
        "frozen_config": str(frozen_config_path),
        "frozen_config_sha256": frozen_config_sha256,
        "frozen_config_snapshot": frozen_snapshot.name,
        "input_artifact_id": artifact_id,
        "execution_profile": profile,
        "paper_eligible": paper_eligible,
        "git": git,
        "python": sys.version,
        "platform": platform.platform(),
        "packages": runtime_versions(),
    }
    destination.write_text(json.dumps(payload, indent=2, sort_keys=True))


def assert_resume_manifest(
    path: str | Path,
    *,
    run_config_sha256: str,
    frozen_config_sha256: str,
    artifact_id: str,
    profile: str,
    paper_eligible: bool,
    git_commit: str,
) -> None:
    manifest_path = Path(path)
    if not manifest_path.exists():
        raise RuntimeError(f"Partial output has no run manifest: {manifest_path.parent}")
    payload = json.loads(manifest_path.read_text())
    expected = {
        "run_config_sha256": run_config_sha256,
        "frozen_config_sha256": frozen_config_sha256,
        "input_artifact_id": artifact_id,
        "execution_profile": profile,
        "paper_eligible": paper_eligible,
    }
    observed = {key: payload.get(key) for key in expected}
    observed["git_commit"] = payload.get("git", {}).get("commit")
    expected["git_commit"] = git_commit
    if observed != expected:
        raise RuntimeError(
            "Refusing to resume model-v2 output created by a different config, artifact, or commit"
        )


def write_checksums(directory: str | Path) -> Path:
    root = Path(directory)
    destination = root / "checksums.sha256"
    rows: list[str] = []
    for path in sorted(item for item in root.rglob("*") if item.is_file()):
        if path == destination:
            continue
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        rows.append(f"{digest.hexdigest()}  {path.relative_to(root)}")
    destination.write_text("\n".join(rows) + "\n")
    return destination


def verify_checksums(directory: str | Path) -> None:
    root = Path(directory)
    manifest = root / "checksums.sha256"
    if not manifest.exists():
        raise RuntimeError(f"Completed output has no checksum manifest: {root}")
    for line in manifest.read_text().splitlines():
        expected, relative = line.split("  ", maxsplit=1)
        path = root / relative
        if not path.is_file():
            raise RuntimeError(f"Checksummed output is missing: {path}")
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != expected:
            raise RuntimeError(f"Output checksum mismatch: {path}")


def mark_manifest_complete(path: str | Path) -> None:
    manifest_path = Path(path)
    payload = json.loads(manifest_path.read_text())
    payload["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    payload["status"] = "completed"
    manifest_path.write_text(json.dumps(payload, indent=2, sort_keys=True))
