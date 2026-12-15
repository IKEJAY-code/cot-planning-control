"""Immutable frozen-contract and user-facing run configuration."""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


FROZEN_MODEL_V2_SHA256 = "ff582566f479e822d90519502817477061d628f5f966c9048bbcb38254b83905"
PRIMARY_MODELS = {
    "hosted_vllm/qwen3-14b",
    "hosted_vllm/gemma-4-12b-it",
    "hosted_vllm/glm-4.7-flash",
    "hosted_vllm/qwen3.5-35b-a3b",
}
PRIMARY_INPUT_SHA256 = {
    ("hosted_vllm/qwen3-14b", "cot"): (
        "3664bfdd9ce47032e7886f216ebf8c12d699058278aaf12bd7c548453c3f8639"
    ),
    ("hosted_vllm/qwen3-14b", "nocot"): (
        "fc9b916d265e2ae1b78cc1c65a4dd03b1d2ac8c33598429c702d2bd51f3477bf"
    ),
    ("hosted_vllm/gemma-4-12b-it", "cot"): (
        "a1693de7afa59a62574343ca9b5f7e5fbb6c22828b801cdb56eda16de14eea6d"
    ),
    ("hosted_vllm/gemma-4-12b-it", "nocot"): (
        "823f02fe3c31ff77451a532653629350e430b2b7b1c3d5d04f7ad60ac588bfef"
    ),
    ("hosted_vllm/glm-4.7-flash", "cot"): (
        "298eac4b72a4a41f5064358a0338458717311a51ccaf532fe453261349a9520c"
    ),
    ("hosted_vllm/glm-4.7-flash", "nocot"): (
        "470804a2219430858cb8c47b176d8ffac9ab654d322a423dfdf8a583dc98a567"
    ),
    ("hosted_vllm/qwen3.5-35b-a3b", "cot"): (
        "b60f39d61968c72b6830023bb7ea7c4caec20a1d3c20e51a422bda2325cbf77e"
    ),
    ("hosted_vllm/qwen3.5-35b-a3b", "nocot"): (
        "bc90fc9560c6a7efd57fe4fa5f41657ae185de5c63135400127c2dd3e6890792"
    ),
}


def _expand(value: Any) -> Any:
    if isinstance(value, str):
        return os.path.expandvars(value)
    if isinstance(value, list):
        return [_expand(item) for item in value]
    if isinstance(value, dict):
        return {key: _expand(item) for key, item in value.items()}
    return value


def load_yaml(path: str | Path) -> dict[str, Any]:
    with Path(path).open() as handle:
        raw = yaml.safe_load(handle)
    if not isinstance(raw, dict):
        raise ValueError(f"Expected a YAML mapping in {path}")
    return _expand(raw)


def _resolve_config_path(value: str | Path, *, config_dir: Path, field: str) -> Path:
    text = str(value)
    unresolved = re.findall(r"\$\{[^}]+\}|\$[A-Za-z_][A-Za-z0-9_]*", text)
    if unresolved:
        names = ", ".join(sorted(set(unresolved)))
        raise ValueError(f"Unresolved environment variable(s) in {field}: {names}")
    path = Path(text)
    if not path.is_absolute():
        path = config_dir / path
    return path.resolve()


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class FrozenConfig:
    path: Path
    raw: dict[str, Any]
    sha256: str

    @classmethod
    def load(cls, path: str | Path) -> "FrozenConfig":
        config_path = Path(path).resolve()
        raw = load_yaml(config_path)
        digest = file_sha256(config_path)
        if digest != FROZEN_MODEL_V2_SHA256:
            raise ValueError(
                "Frozen model-v2 config checksum mismatch; a new specification version is required"
            )
        if raw.get("model_version") != "model-v2" or raw.get("status") != "frozen_for_implementation":
            raise ValueError("The selected config is not the frozen model-v2 implementation contract")
        if raw["cross_validation"]["k_candidates"] != [1, 2, 3, 4, 5, 6]:
            raise ValueError("Frozen K candidates were modified")
        if raw["cross_validation"]["candidates"] != ["full", "no_mbr"]:
            raise ValueError("Frozen candidates were modified")
        return cls(path=config_path, raw=raw, sha256=digest)

    @property
    def optimization(self) -> dict[str, Any]:
        return self.raw["optimization"]

    @property
    def cross_validation(self) -> dict[str, Any]:
        return self.raw["cross_validation"]

    def derive_seed(
        self,
        *,
        purpose: str,
        model: str,
        condition: str,
        candidate: str,
        outer: int | str,
        inner: int | str,
        k: int | str,
        index: int,
        base: int | None = None,
    ) -> int:
        base_seed = int(self.raw["randomness"]["optimization_seed_base"] if base is None else base)
        key = "|".join(
            map(str, (base_seed, purpose, model, condition, candidate, outer, inner, k, index))
        )
        return int.from_bytes(hashlib.sha256(key.encode("utf-8")).digest()[:8], "big") % (2**32)


@dataclass(frozen=True)
class CellConfig:
    model: str
    condition: str
    input_jsonl: Path


@dataclass(frozen=True)
class RunConfig:
    path: Path
    frozen: FrozenConfig
    issue: int
    artifact_id: str
    output_root: Path
    cells: tuple[CellConfig, ...]
    resume: bool
    workers: int
    profile: str
    smoke_k_candidates: tuple[int, ...]
    smoke_inner_starts: int
    smoke_outer_starts: int
    smoke_maxiter: int

    @classmethod
    def load(cls, path: str | Path) -> "RunConfig":
        config_path = Path(path).resolve()
        raw = load_yaml(config_path)
        if raw.get("model_version") != "model-v2":
            raise ValueError("Run config model_version must be model-v2")
        frozen_path = _resolve_config_path(
            raw["frozen_config"], config_dir=config_path.parent, field="frozen_config"
        )
        frozen = FrozenConfig.load(frozen_path)
        if str(raw["artifact_id"]) != str(frozen.raw["data"]["artifact_id"]):
            raise ValueError("Run artifact_id does not match the frozen model-v2 data contract")
        execution = raw.get("execution", {})
        issue = int(raw["issue"])
        if issue < 1:
            raise ValueError("Run issue must be a positive GitHub issue number")
        profile = str(execution.get("profile", "primary"))
        if profile not in {"primary", "smoke"}:
            raise ValueError("execution.profile must be 'primary' or 'smoke'")
        cells = tuple(
            CellConfig(
                model=str(item["model"]),
                condition=str(item["condition"]),
                input_jsonl=_resolve_config_path(
                    item["input_jsonl"],
                    config_dir=config_path.parent,
                    field=f"cells[{index}].input_jsonl",
                ),
            )
            for index, item in enumerate(raw["cells"])
        )
        if len({(cell.model, cell.condition) for cell in cells}) != len(cells):
            raise ValueError("Run config contains duplicate model-condition cells")
        if profile == "primary":
            conditions_by_model: dict[str, set[str]] = {}
            for cell in cells:
                conditions_by_model.setdefault(cell.model, set()).add(cell.condition)
            if len(cells) != 8 or len(conditions_by_model) != 4 or any(
                conditions != {"cot", "nocot"} for conditions in conditions_by_model.values()
            ):
                raise ValueError(
                    "A paper-eligible primary run requires exactly four models x cot/nocot cells"
                )
            if set(conditions_by_model) != PRIMARY_MODELS:
                raise ValueError("Primary run model identities do not match frozen baseline-v1")
            if issue != 6:
                raise ValueError("Paper-eligible model-v2 validation runs are registered to Issue #6")
        smoke = execution.get("smoke", {})
        workers = int(execution.get("workers", 1))
        if workers < 1:
            raise ValueError("execution.workers must be at least 1")
        smoke_k = tuple(int(x) for x in smoke.get("k_candidates", [1, 2]))
        if not smoke_k or len(set(smoke_k)) != len(smoke_k) or any(
            k not in range(1, 7) for k in smoke_k
        ):
            raise ValueError("Smoke K candidates must be unique values from 1,...,6")
        smoke_inner_starts = int(smoke.get("inner_starts", 2))
        smoke_outer_starts = int(smoke.get("outer_starts", 3))
        smoke_maxiter = int(smoke.get("maxiter", 100))
        if min(smoke_inner_starts, smoke_outer_starts, smoke_maxiter) < 1:
            raise ValueError("Smoke starts and maxiter must all be positive")
        return cls(
            path=config_path,
            frozen=frozen,
            issue=issue,
            artifact_id=str(raw["artifact_id"]),
            output_root=_resolve_config_path(
                raw["output_root"], config_dir=config_path.parent, field="output_root"
            ),
            cells=cells,
            resume=bool(execution.get("resume", True)),
            workers=workers,
            profile=profile,
            smoke_k_candidates=smoke_k,
            smoke_inner_starts=smoke_inner_starts,
            smoke_outer_starts=smoke_outer_starts,
            smoke_maxiter=smoke_maxiter,
        )

    def effective_settings(self) -> dict[str, Any]:
        opt = self.frozen.optimization
        if self.profile == "primary":
            return {
                "k_candidates": tuple(self.frozen.cross_validation["k_candidates"]),
                "inner_starts": int(opt["inner_routing_starts"]),
                "outer_starts": int(opt["outer_selected_refit_starts"]),
                "maxiter": int(opt["maxiter"]),
                "paper_eligible": True,
            }
        return {
            "k_candidates": self.smoke_k_candidates,
            "inner_starts": self.smoke_inner_starts,
            "outer_starts": self.smoke_outer_starts,
            "maxiter": self.smoke_maxiter,
            "paper_eligible": False,
        }

    def canonical_json(self) -> str:
        return json.dumps(load_yaml(self.path), sort_keys=True, separators=(",", ":"))
