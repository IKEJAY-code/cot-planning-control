"""Command-line interface for two-step LLM rollouts and activation extraction."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer

from .config import ModelConfig, experiment_config_from_yaml

app = typer.Typer(
    no_args_is_help=True,
    help="Two-step behavioural rollouts and teacher-forced activation extraction.",
)


@app.command("two-step")
def two_step(
    config: Path = typer.Option(..., "--config", "-c", help="Two-step experiment YAML config."),
    overwrite: bool = typer.Option(False, help="Overwrite existing output JSONL."),
) -> None:
    """Run a two-step behavioural rollout from an immutable YAML config."""
    from .two_step_runner import run_two_step_experiment

    cfg = experiment_config_from_yaml(config)
    if overwrite:
        cfg.output.overwrite = True
    path = run_two_step_experiment(cfg)
    typer.echo(f"Wrote trial records: {path}")


@app.command("two-step-reversal")
def two_step_reversal(
    config: Path = typer.Option(..., "--config", "-c", help="YAML config for transition-reversal."),
    overwrite: bool = typer.Option(False, help="Overwrite existing output JSONL."),
) -> None:
    """Run a transition-reversal two-step experiment."""
    from .two_step_runner import run_two_step_reversal_experiment

    cfg = experiment_config_from_yaml(config)
    if overwrite:
        cfg.output.overwrite = True
    path = run_two_step_reversal_experiment(cfg)
    typer.echo(f"Wrote trial records: {path}")


@app.command("extract-activations")
def extract_activations(
    input: Path = typer.Option(..., "--input", "-i", help="Experiment JSONL."),
    out_dir: Path = typer.Option(..., "--out-dir", help="Directory for activation matrices."),
    model_path: str = typer.Option(
        ModelConfig().model_path,
        help="Local Hugging Face model path used for teacher forcing.",
    ),
    model_family: str = typer.Option(
        "auto",
        help="Activation chat-template adapter: auto, qwen, glm, exaone, gemma, granite, or nemotron.",
    ),
    layers: str = typer.Option(
        "all",
        help="Layers to extract ('all', '1-40', or comma-separated ranges).",
    ),
    layer_index_base: str = typer.Option(
        "one",
        help="Layer numbering convention for --layers: one or zero.",
    ),
    token_types: str = typer.Option(
        "auto",
        help="auto, or comma-separated target tokens: assistant,think_end,im_end.",
    ),
    batch_size: int = typer.Option(1, help="Teacher-forcing batch size."),
    phases: Optional[str] = typer.Option(None, help="Optional comma-separated phase filter."),
    steps: Optional[str] = typer.Option(None, help="Optional comma-separated step filter."),
    max_records: Optional[int] = typer.Option(None, help="Optional record cap for smoke tests."),
    strict: bool = typer.Option(True, help="Fail if any requested target token cannot be aligned."),
    output_dtype: str = typer.Option("float16", help="Saved activation dtype: float16 or float32."),
    compress: bool = typer.Option(False, help="Use compressed NPZ files."),
) -> None:
    """Extract teacher-forced residual-stream activations for archived trajectories."""
    if layer_index_base not in {"one", "zero"}:
        raise typer.BadParameter("layer-index-base must be 'one' or 'zero'")
    if output_dtype not in {"float16", "float32"}:
        raise typer.BadParameter("output-dtype must be 'float16' or 'float32'")
    if model_family not in {"auto", "qwen", "glm", "exaone", "gemma", "granite", "nemotron"}:
        raise typer.BadParameter(
            "model-family must be auto, qwen, glm, exaone, gemma, granite, or nemotron"
        )
    from .activations import extract_activations_from_jsonl

    paths = extract_activations_from_jsonl(
        input,
        out_dir,
        model_path=model_path,
        model_family=model_family,
        layers=layers,
        layer_index_base=layer_index_base,  # type: ignore[arg-type]
        token_types=token_types,
        batch_size=batch_size,
        phases=phases,
        steps=steps,
        max_records=max_records,
        strict=strict,
        output_dtype=output_dtype,  # type: ignore[arg-type]
        compress=compress,
    )
    for name, path in paths.items():
        typer.echo(f"{name}: {path}")
