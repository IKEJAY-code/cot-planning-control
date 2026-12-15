from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml

ScheduleName = Literal["fixed", "random"]
TaskName = Literal["reversal", "two_step_devaluation"]


@dataclass
class ModelConfig:
    model: str = "hosted_vllm/qwen3-14b"
    api_base: str = "http://localhost:8000/v1"
    api_key: str = "EMPTY"
    temperature: float = 1.0
    top_p: float = 1.0
    max_tokens: int = 1
    timeout: float | None = 120.0
    max_retries: int = 5
    disable_thinking: bool = True
    extra_body: dict[str, Any] = field(default_factory=dict)
    model_path: str = str(Path(os.environ.get("MODEL_ROOT", "model")) / "Qwen3-14B")

    thinking_style: str = "enable_thinking"
    # Supported values:
    #   "enable_thinking" — chat_template_kwargs.enable_thinking=True/False (Qwen3, Gemma4, EXAONE, GLM)
    #   "granite"         — chat_template_kwargs.thinking=True/False (IBM Granite)
    #   "nemotron"        — system-prompt prefix "detailed thinking on/off" (Llama-Nemotron)
    #   "deepseek"        — extra_body.thinking.type=enabled/disabled (DeepSeek API)

    def _is_deepseek(self) -> bool:
        return self.thinking_style == "deepseek" or "deepseek" in self.model.lower()

    def final_extra_body(self) -> dict[str, Any]:
        body = dict(self.extra_body or {})
        if self._is_deepseek():
            think_type = "disabled" if self.disable_thinking else "enabled"
            body.setdefault("thinking", {"type": think_type})
        else:
            if self.disable_thinking:
                ctk = dict(body.get("chat_template_kwargs", {}))
                ctk.setdefault("enable_thinking", False)
                body["chat_template_kwargs"] = ctk
        return body


@dataclass
class TaskConfig:
    total_trials: int = 250
    schedules: list[ScheduleName] = field(default_factory=lambda: ["fixed", "random"])
    runs: int = 200
    criterion_window: int = 10
    criterion_hits: int = 7
    timeout_trials: int = 16
    seed: int = 12345
    option_a: str = "E"
    option_b: str = "V"
    reward_win: int = 100
    reward_loss: int = -100
    # paper states, stored as [P(win|A), P(win|B)]
    state_probs: list[list[float]] = field(
        default_factory=lambda: [[0.80, 0.20], [0.50, 0.50], [0.20, 0.80]]
    )


@dataclass
class PromptConfig:
    style: str = "paper"
    option_order: str = "AB"  # AB or BA in the text only; parser still maps labels.
    save_prompts: bool = False
    system_prompt: str | None = None
    intro: str | None = None


@dataclass
class OutputConfig:
    out: str = "outputs/qwen3_main.jsonl"
    overwrite: bool = False
    flush_every: int = 1


@dataclass
class TwoStepConfig:
    conditions: list[Literal["nocot", "cot"]] = field(default_factory=lambda: ["nocot", "cot"])
    sessions: int = 30
    training_rounds: int = 160
    probe_rounds: int = 30
    seed: int = 12345
    history_window: int | None = None
    history_mode: Literal["full", "compact_summary"] = "full"
    shuffle_option_order: bool = False
    first_actions: list[str] = field(default_factory=lambda: ["KIP", "LUM"])
    states: list[str] = field(default_factory=lambda: ["RED", "BLUE"])
    second_actions: dict[str, list[str]] = field(
        default_factory=lambda: {"RED": ["DAX", "FEN"], "BLUE": ["MOP", "ZIG"]}
    )
    transition_probs: dict[str, dict[str, float]] = field(
        default_factory=lambda: {
            "KIP": {"RED": 0.70, "BLUE": 0.30},
            "LUM": {"BLUE": 0.70, "RED": 0.30},
        }
    )
    reward_probs: dict[str, float] = field(
        default_factory=lambda: {"DAX": 0.60, "FEN": 0.30, "MOP": 0.40, "ZIG": 0.70}
    )
    devalued_state: str = "RED"
    knowledge_checks: bool = True
    random_explore_rounds: int = 0
    reward_drift_sigma: float = 0.0
    reward_drift_bounds: list[float] = field(default_factory=lambda: [0.25, 0.75])
    use_preference_scoring: bool = False
    preference_temperature: float = 20.0
    preference_epsilon: float = 0.15
    # B2: transition-reversal probe. Defaults (None / False) preserve existing behavior.
    reversal_trial: int | None = None
    reversal_transition_probs: dict[str, dict[str, float]] | None = None
    reversal_announce: bool = False


@dataclass
class SwanLabConfig:
    enabled: bool = False
    api_key: str | None = None
    project: str = "reversal-llm"
    workspace: str | None = None
    experiment_prefix: str = ""


@dataclass
class ExperimentConfig:
    task_name: TaskName = "reversal"
    model: ModelConfig = field(default_factory=ModelConfig)
    task: TaskConfig = field(default_factory=TaskConfig)
    two_step: TwoStepConfig = field(default_factory=TwoStepConfig)
    prompt: PromptConfig = field(default_factory=PromptConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    swanlab: SwanLabConfig = field(default_factory=SwanLabConfig)
    concurrency: int = 1


@dataclass
class ConflictProbeConfig:
    """Config for the simulation-based conflict-probe experiment."""
    # Task environment (conflict-friendly design)
    first_actions: list[str] = field(default_factory=lambda: ["KIP", "LUM"])
    states: list[str] = field(default_factory=lambda: ["RED", "BLUE"])
    second_actions: dict[str, list[str]] = field(
        default_factory=lambda: {"RED": ["DAX", "FEN"], "BLUE": ["MOP", "ZIG"]}
    )
    transition_probs: dict[str, dict[str, float]] = field(
        default_factory=lambda: {
            "KIP": {"RED": 0.70, "BLUE": 0.30},
            "LUM": {"RED": 0.30, "BLUE": 0.70},
        }
    )
    reward_probs: dict[str, float] = field(
        default_factory=lambda: {"DAX": 0.70, "FEN": 0.30, "ZIG": 0.70, "MOP": 0.30}
    )
    # History generation
    n_histories_total: int = 2000     # simulated histories before filtering
    n_per_condition: int = 30         # selected per condition for LLM probe
    history_length: int = 60          # rounds per history
    dq_mb_threshold: float = 0.02
    d_rr_threshold: float = 0.03
    sim_seed: int = 42
    # LLM probe
    llm_conditions: list[str] = field(default_factory=lambda: ["nocot"])
    n_reps: int = 20                  # LLM queries per history
    run_knowledge_check: bool = True
    # Output
    out: str = "outputs/conflict_probe/qwen3_14b.jsonl"
    overwrite: bool = False
    flush_every: int = 1


@dataclass
class FitConfig:
    input: str
    out_dir: str = "outputs/fit"
    task_name: TaskName | None = None
    model: str = "kdu"
    method: str = "hierarchical"
    option_a: str = "E"
    option_b: str = "V"
    draws: int = 1000
    tune: int = 1000
    chains: int = 4
    target_accept: float = 0.9
    max_runs: int | None = None
    seed: int = 12345


def _recursive_update(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _recursive_update(base[key], value)
        else:
            base[key] = value
    return base


def load_yaml(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    return _expand_environment_variables(raw)


def _expand_environment_variables(value: Any) -> Any:
    """Expand environment variables in YAML string values recursively."""
    if isinstance(value, dict):
        return {key: _expand_environment_variables(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_expand_environment_variables(item) for item in value]
    if isinstance(value, str):
        model_root = os.environ.get("MODEL_ROOT", "model")
        return os.path.expandvars(value.replace("${MODEL_ROOT}", model_root))
    return value


def experiment_config_from_yaml(path: str | Path) -> ExperimentConfig:
    raw = load_yaml(path)
    return ExperimentConfig(
        task_name=raw.get("task_name", "reversal"),
        model=ModelConfig(**raw.get("model", {})),
        task=TaskConfig(**raw.get("task", {})),
        two_step=TwoStepConfig(**raw.get("two_step", {})),
        prompt=PromptConfig(**raw.get("prompt", {})),
        output=OutputConfig(**raw.get("output", {})),
        swanlab=SwanLabConfig(**raw.get("swanlab", {})),
        concurrency=raw.get("concurrency", 1),
    )


def fit_config_from_yaml(path: str | Path) -> FitConfig:
    raw = load_yaml(path)
    if "fit" in raw and isinstance(raw["fit"], dict):
        raw = raw["fit"]
    return FitConfig(**raw)


def conflict_probe_config_from_yaml(path: str | Path) -> tuple["ModelConfig", "ConflictProbeConfig", int]:
    raw = load_yaml(path)
    mc = ModelConfig(**raw.get("model", {}))
    pc_raw = raw.get("probe", {})
    pc = ConflictProbeConfig(**pc_raw)
    concurrency = raw.get("concurrency", 4)
    return mc, pc, concurrency
