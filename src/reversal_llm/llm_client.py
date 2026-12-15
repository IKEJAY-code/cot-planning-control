from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Iterable


_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)
_UNCLOSED_THINK_RE = re.compile(r"<think>.*", re.IGNORECASE | re.DOTALL)


def strip_think_blocks(text: str) -> str:
    without_closed_blocks = _THINK_BLOCK_RE.sub("", text)
    return _UNCLOSED_THINK_RE.sub("", without_closed_blocks).strip()


def parse_choice(raw_response: str, valid_choices: Iterable[str]) -> str | None:
    parsed = strip_think_blocks(raw_response)
    return parsed if parsed in set(valid_choices) else None


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _message_to_dict(message: Any) -> dict[str, Any]:
    if hasattr(message, "model_dump"):
        data = message.model_dump()
    elif isinstance(message, dict):
        data = dict(message)
    else:
        data = {}
        for key in ("role", "content", "reasoning_content", "tool_calls"):
            if hasattr(message, key):
                data[key] = getattr(message, key)
    return _jsonable(data)


@dataclass(frozen=True)
class CompletionResult:
    content: str
    message: dict[str, Any]


@dataclass(frozen=True)
class LLMResponse:
    choice: str
    raw_response: str
    retries: int
    valid: bool
    assistant_message: dict[str, Any]
    attempts: list[dict[str, Any]]


class LiteLLMChatClient:
    """Thin wrapper around LiteLLM for OpenAI-compatible vLLM endpoints."""

    def __init__(
        self,
        *,
        model: str,
        api_base: str,
        api_key: str = "EMPTY",
        temperature: float = 1.0,
        top_p: float = 1.0,
        max_tokens: int = 1,
        timeout: float | None = 120.0,
        extra_body: dict[str, Any] | None = None,
    ) -> None:
        self.model = model
        self.api_base = api_base
        self.api_key = api_key
        self.temperature = temperature
        self.top_p = top_p
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.extra_body = extra_body or {}

    def complete_once_result(self, messages: list[dict[str, str]]) -> CompletionResult:
        try:
            import litellm
        except ImportError as exc:
            raise ImportError(
                "LiteLLM is required for model calls. Install with `pip install litellm` "
                "or `pip install -e .`."
            ) from exc

        response = litellm.completion(
            model=self.model,
            api_base=self.api_base,
            api_key=self.api_key,
            messages=messages,
            temperature=self.temperature,
            top_p=self.top_p,
            max_tokens=self.max_tokens,
            timeout=self.timeout,
            extra_body=self.extra_body,
        )
        message = response.choices[0].message
        message_dict = _message_to_dict(message)
        # Some models (e.g. EXAONE NoCoT) return content=null when the parser
        # routes everything to reasoning_content/reasoning. Fall back so
        # parse_choice() still receives the actual answer text.
        content = (
            message_dict.get("content")
            or message_dict.get("reasoning_content")
            or message_dict.get("reasoning")
            or ""
        )
        return CompletionResult(content=content, message=message_dict)

    def complete_once(self, messages: list[dict[str, str]]) -> str:
        return self.complete_once_result(messages).content

    def choose_with_retry(
        self,
        messages: list[dict[str, str]],
        valid_choices: Iterable[str],
        max_retries: int = 5,
    ) -> LLMResponse:
        valid = set(valid_choices)
        last_raw = ""
        last_message: dict[str, Any] = {}
        attempts: list[dict[str, Any]] = []
        for attempt in range(max_retries + 1):
            result = self.complete_once_result(messages)
            raw = result.content
            last_raw = raw
            last_message = result.message
            parsed = parse_choice(raw, valid)
            attempts.append(
                {
                    "attempt": attempt,
                    "message": result.message,
                    "raw_response": raw,
                    "parsed_choice": parsed,
                    "valid": parsed is not None,
                }
            )
            if parsed is not None:
                return LLMResponse(
                    choice=parsed,
                    raw_response=raw,
                    retries=attempt,
                    valid=True,
                    assistant_message=result.message,
                    attempts=attempts,
                )
        return LLMResponse(
            choice="",
            raw_response=last_raw,
            retries=max_retries + 1,
            valid=False,
            assistant_message=last_message,
            attempts=attempts,
        )
