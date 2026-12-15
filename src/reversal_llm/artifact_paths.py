from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

Condition = Literal["cot", "nocot"]

MODEL_KEYS = (
    "qwen3_14b",
    "gemma4_12b",
    "glm47_flash",
    "qwen35_35b_a3b",
)


@dataclass(frozen=True)
class BaselineArtifacts:
    """Paths to immutable inputs shared by baseline and model-v2 analyses."""

    root: Path

    @classmethod
    def from_environment(cls, version: str = "baseline-v1") -> "BaselineArtifacts":
        artifact_root = os.environ.get("ARTIFACT_ROOT")
        if not artifact_root:
            raise RuntimeError("ARTIFACT_ROOT is not set; load the repository-local .env file")
        return cls(Path(artifact_root) / version)

    def behavior(self, model_key: str, condition: Condition) -> Path:
        self._validate_model(model_key)
        return self.root / "behavior" / condition / f"{model_key}.jsonl"

    def activations(self, model_key: str, condition: Condition) -> Path:
        self._validate_model(model_key)
        return self.root / "activations" / f"{model_key}_{condition}"

    def moa_trials(self, model_key: str, condition: Condition) -> Path:
        self._validate_model(model_key)
        collection = self.root / "model_inputs" / "moa_adapter" / f"{model_key}_v1"
        return collection / f"{model_key}_{condition}_moa_twostep_trials.csv"

    def validate(self) -> list[str]:
        missing: list[str] = []
        for model_key in MODEL_KEYS:
            for condition in ("cot", "nocot"):
                paths = (
                    self.behavior(model_key, condition),
                    self.activations(model_key, condition),
                    self.moa_trials(model_key, condition),
                )
                missing.extend(str(path) for path in paths if not path.exists())
        return missing

    @staticmethod
    def _validate_model(model_key: str) -> None:
        if model_key not in MODEL_KEYS:
            raise ValueError(f"Unknown model key {model_key!r}; expected one of {MODEL_KEYS}")
