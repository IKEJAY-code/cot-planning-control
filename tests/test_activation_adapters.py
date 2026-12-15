from __future__ import annotations

from typing import Any

import pytest

torch = pytest.importorskip("torch")

from reversal_llm.activations import _build_item, _get_model_layers, _select_hidden_positions


class FakeTokenizer:
    def __init__(self, family: str):
        self.family = family
        self.calls: list[dict[str, Any]] = []

    def apply_chat_template(self, conversation, **kwargs):
        self.calls.append({"conversation": conversation, "kwargs": kwargs})
        assistant = conversation[-1]
        content = assistant.get("content") or ""
        reasoning = assistant.get("reasoning_content") or assistant.get("reasoning") or ""
        if self.family == "qwen":
            body = (
                f"<think>\n{reasoning}\n</think>\n\n{content}"
                if reasoning
                else content
            )
            return f"<|im_start|>user\nprompt<|im_end|>\n<|im_start|>assistant\n{body}<|im_end|>\n"
        if self.family == "glm":
            body = f"<think>{reasoning}</think>{content}" if reasoning else content
            return f"<|user|>prompt<|assistant|>{body}"
        if self.family == "exaone":
            body = (
                f"<think>\n{reasoning}\n</think>\n\n{content}"
                if reasoning and not kwargs.get("skip_think", True)
                else f"<think>\n\n</think>\n\n{content}"
            )
            return f"[|user|]\nprompt[|endofturn|]\n[|assistant|]\n{body}[|endofturn|]\n"
        if self.family == "granite":
            return (
                "<|start_of_role|>user<|end_of_role|>prompt<|end_of_text|>\n"
                f"<|start_of_role|>assistant<|end_of_role|>{content}<|end_of_text|>\n"
            )
        if self.family == "nemotron":
            return (
                "<|start_header_id|>user<|end_header_id|>\n\nprompt<|eot_id|>"
                f"<|start_header_id|>assistant<|end_header_id|>\n\n{content}<|eot_id|>"
            )
        if self.family == "gemma":
            if kwargs.get("add_generation_prompt"):
                return "<bos><|turn>user\nprompt<turn|>\n<|turn>model\n"
            return f"<bos><|turn>user\nprompt<turn|>\n<|turn>model\n{content}<turn|>\n"
        raise AssertionError(self.family)


def _record(*, content: str, reasoning_content: str | None, condition: str = "cot") -> dict[str, Any]:
    assistant: dict[str, Any] = {"role": "assistant", "content": content}
    if reasoning_content is not None:
        assistant["reasoning_content"] = reasoning_content
    return {
        "condition": condition,
        "messages": [{"role": "user", "content": "prompt"}],
        "assistant_message": assistant,
    }


def test_qwen_adapter_preserves_qwen3_content_think_blocks():
    tokenizer = FakeTokenizer("qwen")
    item = _build_item(
        tokenizer,
        _record(content="<think>\nold reasoning\n</think>\n\nKIP", reasoning_content=None),
        0,
        None,
        model_family="qwen",
    )

    assert "old reasoning" in item.sequence_text
    assert item.spans["assistant"]
    assert item.spans["think_end"]
    assert item.spans["im_end"]


def test_qwen_adapter_preserves_qwen35_reasoning_content():
    tokenizer = FakeTokenizer("qwen")
    item = _build_item(
        tokenizer,
        _record(content="\n\nLUM", reasoning_content="qwen35 real reasoning"),
        0,
        None,
        model_family="qwen",
    )

    assert "qwen35 real reasoning" in item.sequence_text
    assert item.target_tokens == ["assistant", "think_end", "im_end"]


def test_glm_adapter_preserves_reasoning_and_uses_glm_markers():
    tokenizer = FakeTokenizer("glm")
    item = _build_item(
        tokenizer,
        _record(content="LUM", reasoning_content="glm real reasoning"),
        0,
        None,
        model_family="glm",
    )

    assert "glm real reasoning" in item.sequence_text
    assert "<|assistant|>" in item.sequence_text
    assert item.spans["assistant"]
    assert item.spans["think_end"]
    assert item.spans["im_end"]


def test_exaone_adapter_uses_skip_think_false_and_nocot_reasoning_fallback():
    tokenizer = FakeTokenizer("exaone")
    item = _build_item(
        tokenizer,
        _record(content="", reasoning_content="KIP", condition="nocot"),
        0,
        None,
        model_family="exaone",
    )

    assert tokenizer.calls[-1]["kwargs"]["skip_think"] is False
    assert "KIP" in item.sequence_text
    assert item.target_tokens == ["assistant", "im_end"]
    assert item.spans["assistant"]
    assert item.spans["im_end"]


def test_gemma_adapter_manually_reconstructs_reasoning_channel():
    tokenizer = FakeTokenizer("gemma")
    item = _build_item(
        tokenizer,
        _record(content="KIP", reasoning_content="gemma real reasoning"),
        0,
        None,
        model_family="gemma",
    )

    assert "<|turn>model\n" in item.sequence_text
    assert "<|channel>thought\ngemma real reasoning\n<channel|>" in item.sequence_text
    assert item.sequence_text.endswith("KIP<turn|>\n")
    assert item.spans["assistant"]
    assert item.spans["think_end"]
    assert item.spans["im_end"]


def test_granite_and_nemotron_nocot_markers_are_supported():
    granite = _build_item(
        FakeTokenizer("granite"),
        _record(content="LUM", reasoning_content=None, condition="nocot"),
        0,
        None,
        model_family="granite",
    )
    nemotron = _build_item(
        FakeTokenizer("nemotron"),
        _record(content="KIP", reasoning_content=None, condition="nocot"),
        0,
        None,
        model_family="nemotron",
    )

    assert granite.spans["assistant"]
    assert granite.spans["im_end"]
    assert nemotron.spans["assistant"]
    assert nemotron.spans["im_end"]


class _Obj:
    pass


def test_get_model_layers_supports_common_hf_layouts():
    layers = ["l0", "l1"]

    qwen = _Obj()
    qwen.model = _Obj()
    qwen.model.layers = layers
    assert _get_model_layers(qwen) is layers

    gemma_like = _Obj()
    gemma_like.language_model = _Obj()
    gemma_like.language_model.layers = layers
    assert _get_model_layers(gemma_like) is layers

    gemma4_like = _Obj()
    gemma4_like.model = _Obj()
    gemma4_like.model.language_model = _Obj()
    gemma4_like.model.language_model.layers = layers
    assert _get_model_layers(gemma4_like) is layers


def test_select_hidden_positions_moves_indices_to_hidden_device():
    hidden = torch.arange(2 * 5 * 3, dtype=torch.float32).reshape(2, 5, 3)
    positions = torch.tensor([[1, 3], [0, 4]], dtype=torch.long)

    selected = _select_hidden_positions(hidden, positions)

    assert selected.device == hidden.device
    torch.testing.assert_close(
        selected,
        torch.stack(
            [
                torch.stack([hidden[0, 1], hidden[0, 3]]),
                torch.stack([hidden[1, 0], hidden[1, 4]]),
            ]
        ),
    )
