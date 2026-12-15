from __future__ import annotations

import csv
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from tqdm import tqdm

from .io import ensure_parent, write_json

TargetToken = Literal["assistant", "think_end", "im_end"]
ModelFamily = Literal["auto", "qwen", "glm", "exaone", "gemma", "granite", "nemotron"]

PHASE_ORDER = {"train": 0, "probe": 1, "knowledge_check": 2}
STEP_ORDER = {"first": 0, "second": 1, "question": 2}
DEFAULT_MODEL_PATH = str(Path(os.environ.get("MODEL_ROOT", "model")) / "Qwen3-14B")


@dataclass(frozen=True)
class ActivationItem:
    record: dict[str, Any]
    source_record_index: int
    sequence_text: str
    spans: dict[str, tuple[int, int]]
    target_tokens: list[TargetToken]


def parse_layers(layers: str | list[int]) -> list[int]:
    """Parse a layer specification into a sorted list of layer numbers.

    Accepted formats (strings):
      - ``"all"``        → empty list sentinel; caller resolves to full range after model load
      - ``"1-40"``       → inclusive range
      - ``"1,5,10-20"``  → mixed comma-separated integers and ranges
      - ``"10,20,30"``   → plain comma-separated integers
    """
    if not isinstance(layers, str):
        parsed = [int(layer) for layer in layers]
        if not parsed:
            raise ValueError("At least one layer is required.")
        if len(set(parsed)) != len(parsed):
            raise ValueError(f"Duplicate layers are not allowed: {parsed}")
        return parsed

    if layers.strip().lower() == "all":
        return []  # sentinel: resolved to full range after model is loaded

    parsed: list[int] = []
    for part in layers.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            parsed.extend(range(int(lo.strip()), int(hi.strip()) + 1))
        else:
            parsed.append(int(part))

    if not parsed:
        raise ValueError("At least one layer is required.")
    if len(set(parsed)) != len(parsed):
        raise ValueError(f"Duplicate layers are not allowed: {parsed}")
    return parsed


def parse_target_tokens(token_types: str | list[str]) -> list[TargetToken] | None:
    if isinstance(token_types, str):
        if token_types.strip().lower() == "auto":
            return None
        raw = [part.strip() for part in token_types.split(",") if part.strip()]
    else:
        raw = list(token_types)
    allowed = {"assistant", "think_end", "im_end"}
    unknown = [token for token in raw if token not in allowed]
    if unknown:
        raise ValueError(f"Unknown token type(s): {unknown}. Valid values: {sorted(allowed)}")
    return [token for token in raw]  # type: ignore[return-value]


def _condition_target_tokens(condition: str, override: list[TargetToken] | None) -> list[TargetToken]:
    if override is not None:
        return override
    if condition == "cot":
        return ["assistant", "think_end", "im_end"]
    return ["assistant", "im_end"]


def _enable_thinking(condition: str) -> bool:
    return condition == "cot"


def _rich_message(message: dict[str, Any], *, condition: str, family: str) -> dict[str, Any]:
    content = str(message.get("content") or "")
    provider_fields = message.get("provider_specific_fields") or {}
    reasoning_content = message.get("reasoning_content") or provider_fields.get("reasoning_content")
    reasoning = message.get("reasoning") or provider_fields.get("reasoning")

    if family == "exaone" and condition != "cot" and not content:
        content = str(reasoning_content or reasoning or "")

    out: dict[str, Any] = {"role": str(message.get("role", "")), "content": content}
    if reasoning_content:
        out["reasoning_content"] = str(reasoning_content)
    if reasoning:
        out["reasoning"] = str(reasoning)
    for key in ("tool_calls", "function_call"):
        if message.get(key) is not None:
            out[key] = message[key]
    return out


def _sort_key(record: dict[str, Any], source_record_index: int) -> tuple[Any, ...]:
    return (
        str(record.get("condition", "")),
        int(record.get("session_id", record.get("run_id", record.get("run", 0))) or 0),
        PHASE_ORDER.get(str(record.get("phase", "train")), 99),
        int(record.get("round", record.get("trial", source_record_index)) or 0),
        STEP_ORDER.get(str(record.get("step", "")), 99),
        source_record_index,
    )


def _session_key(record: dict[str, Any]) -> tuple[str, int]:
    condition = str(record.get("condition") or record.get("schedule") or "unknown")
    session_id = int(record.get("session_id", record.get("run_id", record.get("run", 0))) or 0)
    return condition, session_id


def _load_records(
    input_path: Path,
    *,
    phases: set[str] | None,
    steps: set[str] | None,
    max_records: int | None,
) -> list[tuple[int, dict[str, Any]]]:
    records: list[tuple[int, dict[str, Any]]] = []
    with open(input_path, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if not line.strip():
                continue
            rec = json.loads(line)
            if phases is not None and str(rec.get("phase", "train")) not in phases:
                continue
            if steps is not None and str(rec.get("step", "")) not in steps:
                continue
            records.append((idx, rec))
            if max_records is not None and len(records) >= max_records:
                break
    records.sort(key=lambda pair: _sort_key(pair[1], pair[0]))
    return records


def _span_last(text: str, literal: str, *, after: int = 0) -> tuple[int, int] | None:
    idx = text.rfind(literal)
    if idx < after:
        return None
    return idx, idx + len(literal)


def _assistant_span(text: str, family: str) -> tuple[int, int] | None:
    markers = {
        "qwen": "<|im_start|>assistant",
        "glm": "<|assistant|>",
        "exaone": "[|assistant|]",
        "gemma": "<|turn>model\n",
        "granite": "<|start_of_role|>assistant<|end_of_role|>",
        "nemotron": "<|start_header_id|>assistant<|end_header_id|>",
    }
    marker = markers.get(family, markers["qwen"])
    idx = text.rfind(marker)
    if idx < 0:
        return None
    if family == "qwen":
        start = idx + len("<|im_start|>")
        return start, start + len("assistant")
    return idx, idx + len(marker)


def _infer_model_family(model_path: str | Path) -> str:
    lower = str(model_path).lower()
    if "gemma" in lower:
        return "gemma"
    if "exaone" in lower:
        return "exaone"
    if "glm" in lower:
        return "glm"
    if "granite" in lower:
        return "granite"
    if "nemotron" in lower or "llama" in lower:
        return "nemotron"
    return "qwen"


def _template_kwargs(condition: str, family: str) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "tokenize": False,
        "add_generation_prompt": False,
    }
    if family in {"qwen", "glm", "exaone", "gemma", "nemotron"}:
        kwargs["enable_thinking"] = _enable_thinking(condition)
    if family == "exaone":
        kwargs["skip_think"] = False
    return kwargs


def _final_answer_text(message: dict[str, Any]) -> str:
    content = str(message.get("content") or "")
    return content.strip() if content.strip() else content


def _build_gemma_sequence(tokenizer: Any, messages: list[dict[str, Any]], assistant: dict[str, Any], condition: str) -> str:
    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=_enable_thinking(condition),
    )
    reasoning = assistant.get("reasoning_content") or assistant.get("reasoning") or ""
    answer = _final_answer_text(assistant)
    if condition == "cot" and reasoning:
        return f"{prompt}<|channel>thought\n{reasoning}\n<channel|>{answer}<turn|>\n"
    return f"{prompt}{answer}<turn|>\n"


def _apply_chat_template(
    tokenizer: Any,
    messages: list[dict[str, Any]],
    assistant: dict[str, Any],
    condition: str,
    family: str,
) -> str:
    if family == "gemma":
        return _build_gemma_sequence(tokenizer, messages, assistant, condition)
    return tokenizer.apply_chat_template(
        [*messages, assistant],
        **_template_kwargs(condition, family),
    )


def _spans_for_sequence(text: str, family: str) -> dict[str, tuple[int, int]]:
    spans: dict[str, tuple[int, int]] = {}
    assistant = _assistant_span(text, family)
    if assistant is not None:
        spans["assistant"] = assistant

    think_marker = "<channel|>" if family == "gemma" else "</think>"
    think_end = _span_last(text, think_marker, after=assistant[1] if assistant else 0)
    if think_end is not None:
        spans["think_end"] = think_end

    end_markers = {
        "qwen": "<|im_end|>",
        "exaone": "[|endofturn|]",
        "gemma": "<turn|>",
        "granite": "<|end_of_text|>",
        "nemotron": "<|eot_id|>",
    }
    end_marker = end_markers.get(family)
    if end_marker:
        im_end = _span_last(text, end_marker, after=assistant[1] if assistant else 0)
    else:
        im_end = None
    if im_end is None and assistant is not None:
        im_end = (max(assistant[1], len(text.rstrip()) - 1), len(text.rstrip()))
    if im_end is not None:
        spans["im_end"] = im_end
    return spans


def _resolve_attr_path(obj: Any, path: tuple[str, ...]) -> Any:
    current = obj
    for name in path:
        current = getattr(current, name, None)
        if current is None:
            return None
    return current


def _get_model_layers(model: Any) -> Any:
    candidates = [
        ("model", "layers"),
        ("model", "language_model", "layers"),
        ("model", "text_model", "layers"),
        ("language_model", "layers"),
        ("language_model", "model", "layers"),
        ("text_model", "layers"),
        ("transformer", "h"),
        ("gpt_neox", "layers"),
        ("layers",),
    ]
    for path in candidates:
        layers = _resolve_attr_path(model, path)
        if layers is not None:
            return layers
    raise AttributeError(
        "Expected Hugging Face causal LM with transformer blocks at one of: "
        "model.layers, model.language_model.layers, model.text_model.layers, "
        "language_model.layers, language_model.model.layers, text_model.layers, "
        "transformer.h, gpt_neox.layers, or layers."
    )


def _build_item(
    tokenizer: Any,
    record: dict[str, Any],
    source_record_index: int,
    token_override: list[TargetToken] | None,
    *,
    model_family: ModelFamily | str = "qwen",
) -> ActivationItem:
    condition = str(record.get("condition", "nocot"))
    family = "qwen" if model_family == "auto" else str(model_family)
    messages = [
        _rich_message(message, condition=condition, family=family)
        for message in record.get("messages", [])
    ]
    assistant = _rich_message(
        record.get("assistant_message") or {"role": "assistant", "content": ""},
        condition=condition,
        family=family,
    )
    if not messages:
        conversation = [
            _rich_message(message, condition=condition, family=family)
            for message in record.get("conversation_messages", [])
        ]
    else:
        conversation = [*messages, assistant]
    if not conversation or conversation[-1].get("role") != "assistant":
        raise ValueError(
            f"Record {source_record_index} does not contain an assistant message to teacher-force."
        )

    if not messages:
        messages = conversation[:-1]
        assistant = conversation[-1]

    sequence_text = _apply_chat_template(tokenizer, messages, assistant, condition, family)
    spans = _spans_for_sequence(sequence_text, family)

    return ActivationItem(
        record=record,
        source_record_index=source_record_index,
        sequence_text=sequence_text,
        spans=spans,
        target_tokens=_condition_target_tokens(condition, token_override),
    )


def _token_index_for_span(offsets: list[tuple[int, int]], span: tuple[int, int]) -> int | None:
    start, end = span
    hits = [idx for idx, (tok_start, tok_end) in enumerate(offsets) if tok_end > start and tok_start < end]
    if not hits:
        return None
    return hits[-1]


def _select_hidden_positions(hidden: Any, positions: Any) -> Any:
    import torch

    positions_on_device = positions.to(hidden.device)
    batch_arange = torch.arange(positions_on_device.shape[0], device=hidden.device).unsqueeze(1)
    return hidden[batch_arange, positions_on_device]


def _metadata_row(
    *,
    row_index: int,
    item: ActivationItem,
    token_type: str,
    token_position: int,
    token_id: int,
    token_text: str,
    sequence_length: int,
) -> dict[str, Any]:
    rec = item.record
    return {
        "row_index": row_index,
        "source_record_index": item.source_record_index,
        "condition": rec.get("condition"),
        "session_id": rec.get("session_id"),
        "global_session_index": rec.get("global_session_index"),
        "phase": rec.get("phase"),
        "round": rec.get("round"),
        "step": rec.get("step"),
        "choice": rec.get("choice"),
        "valid_response": rec.get("valid_response"),
        "target_token_type": token_type,
        "token_position": token_position,
        "token_id": token_id,
        "token_text": token_text,
        "sequence_length": sequence_length,
    }


def _write_rows_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    ensure_parent(path)
    fieldnames = [
        "row_index",
        "source_record_index",
        "condition",
        "session_id",
        "global_session_index",
        "phase",
        "round",
        "step",
        "choice",
        "valid_response",
        "target_token_type",
        "token_position",
        "token_id",
        "token_text",
        "sequence_length",
    ]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _activation_dtype(name: str) -> Any:
    if name == "float32":
        return np.float32
    if name == "float16":
        return np.float16
    raise ValueError("output_dtype must be 'float16' or 'float32'.")


def extract_activations_from_jsonl(
    input_path: str | Path,
    out_dir: str | Path,
    *,
    model_path: str = DEFAULT_MODEL_PATH,
    model_family: ModelFamily | str = "auto",
    layers: str | list[int] = "10,20,30",
    layer_index_base: Literal["one", "zero"] = "one",
    token_types: str | list[str] = "auto",
    batch_size: int = 1,
    phases: str | None = None,
    steps: str | None = None,
    max_records: int | None = None,
    strict: bool = True,
    output_dtype: Literal["float16", "float32"] = "float16",
    compress: bool = False,
) -> dict[str, Path]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    input_path = Path(input_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    layer_numbers_raw = parse_layers(layers)  # empty list means "all" — resolved after model load
    token_override = parse_target_tokens(token_types)
    phase_filter = {part.strip() for part in phases.split(",") if part.strip()} if phases else None
    step_filter = {part.strip() for part in steps.split(",") if part.strip()} if steps else None
    batch_size = max(1, int(batch_size))
    np_dtype = _activation_dtype(output_dtype)

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    resolved_family = _infer_model_family(model_path) if model_family == "auto" else str(model_family)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    records = _load_records(input_path, phases=phase_filter, steps=step_filter, max_records=max_records)
    if not records:
        raise ValueError(f"No records selected from {input_path}")
    items = [
        _build_item(tokenizer, rec, idx, token_override, model_family=resolved_family)
        for idx, rec in records
    ]
    by_session: dict[tuple[str, int], list[ActivationItem]] = {}
    for item in items:
        by_session.setdefault(_session_key(item.record), []).append(item)

    load_kwargs: dict[str, Any] = {"trust_remote_code": True, "torch_dtype": "auto"}
    try:
        import accelerate  # noqa: F401
    except ImportError:
        use_device_map = False
    else:
        use_device_map = True
        load_kwargs["device_map"] = "auto"
    model = AutoModelForCausalLM.from_pretrained(model_path, **load_kwargs)
    if not use_device_map:
        model.to(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    model.eval()
    model_layers = _get_model_layers(model)
    n_layers = len(model_layers)

    # Resolve "all" sentinel now that we know the model depth
    if not layer_numbers_raw:
        start = 1 if layer_index_base == "one" else 0
        layer_numbers = list(range(start, start + n_layers))
    else:
        layer_numbers = layer_numbers_raw

    zero_based_layers = [layer - 1 if layer_index_base == "one" else layer for layer in layer_numbers]
    if any(layer < 0 or layer >= n_layers for layer in zero_based_layers):
        raise ValueError(f"Requested layers {layer_numbers}, but model has {n_layers} layers.")

    written: dict[str, Path] = {}
    index_rows: list[dict[str, Any]] = []
    missing_rows: list[dict[str, Any]] = []
    device = next(model.parameters()).device

    for (condition, session_id), session_items in tqdm(
        by_session.items(), desc="sessions", unit="session"
    ):
        vectors: list[np.ndarray] = []
        metadata_rows: list[dict[str, Any]] = []
        row_index = 0

        for start in tqdm(
            range(0, len(session_items), batch_size),
            desc=f"{condition}/session_{session_id:03d}",
            unit="batch",
            leave=False,
        ):
            batch_items = session_items[start : start + batch_size]
            encoded = tokenizer(
                [item.sequence_text for item in batch_items],
                add_special_tokens=False,
                padding=True,
                return_offsets_mapping=True,
                return_tensors="pt",
            )
            offsets_batch = encoded.pop("offset_mapping").tolist()
            input_ids_cpu = encoded["input_ids"]
            positions: list[list[int]] = []
            selected_meta: list[list[dict[str, Any]]] = []
            max_targets = max(len(item.target_tokens) for item in batch_items)
            for batch_idx, item in enumerate(batch_items):
                item_positions: list[int] = []
                item_meta: list[dict[str, Any]] = []
                for token_type in item.target_tokens:
                    span = item.spans.get(token_type)
                    token_position = (
                        _token_index_for_span(offsets_batch[batch_idx], span) if span is not None else None
                    )
                    if token_position is None:
                        missing = {
                            "source_record_index": item.source_record_index,
                            "condition": item.record.get("condition"),
                            "session_id": item.record.get("session_id"),
                            "phase": item.record.get("phase"),
                            "round": item.record.get("round"),
                            "step": item.record.get("step"),
                            "target_token_type": token_type,
                        }
                        missing_rows.append(missing)
                        if strict:
                            raise ValueError(f"Could not align target token: {missing}")
                        continue
                    token_id = int(input_ids_cpu[batch_idx, token_position].item())
                    token_text = tokenizer.convert_ids_to_tokens([token_id])[0]
                    item_positions.append(token_position)
                    item_meta.append(
                        _metadata_row(
                            row_index=row_index + len(item_meta),
                            item=item,
                            token_type=token_type,
                            token_position=token_position,
                            token_id=token_id,
                            token_text=token_text,
                            sequence_length=int(encoded["attention_mask"][batch_idx].sum().item()),
                        )
                    )
                if not item_positions:
                    item_positions = [0]
                while len(item_positions) < max_targets:
                    item_positions.append(item_positions[-1])
                positions.append(item_positions)
                selected_meta.append(item_meta)

            encoded = {key: value.to(device) for key, value in encoded.items()}
            pos_tensor = torch.tensor(positions, dtype=torch.long, device=device)
            captured: dict[int, torch.Tensor] = {}
            handles = []

            def make_hook(layer_number: int):
                def hook(_module: Any, _inputs: Any, output: Any) -> None:
                    hidden = output[0] if isinstance(output, tuple) else output
                    selected = _select_hidden_positions(hidden, pos_tensor)
                    captured[layer_number] = selected.detach().to("cpu")

                return hook

            for display_layer, zero_layer in zip(layer_numbers, zero_based_layers):
                handles.append(model_layers[zero_layer].register_forward_hook(make_hook(display_layer)))
            try:
                with torch.inference_mode():
                    model(**encoded, use_cache=False)
            finally:
                for handle in handles:
                    handle.remove()

            layer_arrays = [captured[layer].to(torch.float32).numpy() for layer in layer_numbers]
            stacked = np.stack(layer_arrays, axis=2).astype(np_dtype, copy=False)
            for batch_idx, item_meta in enumerate(selected_meta):
                for target_idx, meta in enumerate(item_meta):
                    meta["row_index"] = row_index
                    metadata_rows.append(meta)
                    vectors.append(stacked[batch_idx, target_idx])
                    row_index += 1

        if not vectors:
            continue
        activations = np.stack(vectors, axis=0)
        condition_dir = out_dir / condition
        npz_path = condition_dir / f"session_{session_id:03d}.npz"
        rows_path = condition_dir / f"session_{session_id:03d}_rows.csv"
        ensure_parent(npz_path)
        save_fn = np.savez_compressed if compress else np.savez
        save_fn(
            npz_path,
            activations=activations,
            layers=np.asarray(layer_numbers, dtype=np.int32),
            layer_index_base=np.asarray(layer_index_base),
        )
        _write_rows_csv(rows_path, metadata_rows)
        key = f"{condition}_session_{session_id:03d}"
        written[f"{key}_activations"] = npz_path
        written[f"{key}_rows"] = rows_path
        index_rows.append(
            {
                "condition": condition,
                "session_id": session_id,
                "n_source_records": len(session_items),
                "n_activation_rows": int(activations.shape[0]),
                "n_layers": int(activations.shape[1]),
                "hidden_size": int(activations.shape[2]),
                "activations_path": str(npz_path),
                "rows_path": str(rows_path),
            }
        )

    index_path = out_dir / "index.csv"
    with open(index_path, "w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "condition",
            "session_id",
            "n_source_records",
            "n_activation_rows",
            "n_layers",
            "hidden_size",
            "activations_path",
            "rows_path",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in index_rows:
            writer.writerow(row)
    written["index"] = index_path

    if missing_rows:
        missing_path = out_dir / "missing_tokens.csv"
        with open(missing_path, "w", newline="", encoding="utf-8") as f:
            fieldnames = [
                "source_record_index",
                "condition",
                "session_id",
                "phase",
                "round",
                "step",
                "target_token_type",
            ]
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for row in missing_rows:
                writer.writerow(row)
        written["missing_tokens"] = missing_path

    manifest = {
        "input": str(input_path),
        "out_dir": str(out_dir),
        "model_path": model_path,
        "model_family": resolved_family,
        "layers": layer_numbers,
        "layer_index_base": layer_index_base,
        "zero_based_layers": zero_based_layers,
        "token_types": token_types,
        "batch_size": batch_size,
        "phases": sorted(phase_filter) if phase_filter else None,
        "steps": sorted(step_filter) if step_filter else None,
        "strict": strict,
        "output_dtype": output_dtype,
        "compress": compress,
        "n_selected_records": len(items),
        "n_sessions": len(index_rows),
        "files": {name: str(path) for name, path in written.items()},
    }
    manifest_path = out_dir / "manifest.json"
    write_json(manifest_path, manifest)
    written["manifest"] = manifest_path
    return written
