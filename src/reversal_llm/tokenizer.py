from __future__ import annotations

from typing import Any


def _load_tokenizer(model_path: str) -> Any:
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)


_tokenizer_cache: dict[str, Any] = {}


def get_tokenizer(model_path: str) -> Any:
    if model_path not in _tokenizer_cache:
        _tokenizer_cache[model_path] = _load_tokenizer(model_path)
    return _tokenizer_cache[model_path]


def tokenize_messages(messages: list[dict[str, str]], model_path: str) -> dict[str, Any]:
    tokenizer = get_tokenizer(model_path)
    token_ids = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True
    )
    tokens = tokenizer.convert_ids_to_tokens(token_ids)
    return {
        "token_ids": token_ids,
        "tokens": tokens,
        "token_count": len(token_ids),
    }
