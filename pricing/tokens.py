from __future__ import annotations

import json
from typing import Any, Iterable, Mapping, Optional

from llm_observability.core.types import TokenUsage


def _as_mapping(value: Any) -> Optional[Mapping[str, Any]]:
    if isinstance(value, Mapping):
        return value
    return None


def _get(value: Any, key: str, default: Any = None) -> Any:
    mapping = _as_mapping(value)
    if mapping is not None:
        return mapping.get(key, default)
    return getattr(value, key, default)


def _first_int(value: Any, keys: Iterable[str]) -> int:
    for key in keys:
        candidate = _get(value, key)
        if isinstance(candidate, bool):
            continue
        if isinstance(candidate, int):
            return candidate
        if isinstance(candidate, float):
            return int(candidate)
        if isinstance(candidate, str):
            try:
                return int(candidate)
            except ValueError:
                continue
    return 0


def _extract_content_text(content: Any) -> Optional[str]:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
                continue
            text = _get(item, "text")
            if isinstance(text, str):
                parts.append(text)
        if parts:
            return "".join(parts)
    return None


class ResponseProcessor:
    """Normalize LLM response shapes before they are forwarded to Langfuse."""

    # Updated to include Gemini format (prompt_token_count, candidates_token_count)
    _USAGE_SHAPES: tuple[tuple[tuple[str, ...], tuple[str, ...]], ...] = (
        # OpenAI format: prompt_tokens, completion_tokens
        (("prompt_tokens", "input_tokens"), ("completion_tokens", "output_tokens")),
        # Anthropic format: input_tokens, output_tokens
        (("input_tokens", "prompt_tokens"), ("output_tokens", "completion_tokens")),
        # Gemini format: prompt_token_count, candidates_token_count
        (("prompt_token_count", "input_tokens"), ("candidates_token_count", "output_tokens")),
    )

    def extract_token_usage(
        self,
        response: Any,
        *,
        model: Optional[str] = None,
        input_payload: Any = None,
        input_text: Optional[str] = None,
    ) -> TokenUsage:
        usage = self._extract_usage_from_response(response)
        return self.finalize_token_usage(
            usage,
            model=model,
            input_payload=input_payload,
            input_text=input_text,
        )

    def finalize_token_usage(
        self,
        usage: TokenUsage,
        *,
        model: Optional[str] = None,
        input_payload: Any = None,
        input_text: Optional[str] = None,
    ) -> TokenUsage:
        return usage

    def serialize_input(self, value: Any) -> str:
        if value is None:
            return ""
        if isinstance(value, str):
            return value
        if isinstance(value, bytes):
            return value.decode("utf-8", errors="replace")
        if isinstance(value, (list, tuple, dict)):
            try:
                return json.dumps(value, default=str, sort_keys=True, ensure_ascii=True)
            except TypeError:
                return str(value)
        return str(value)

    def extract_text(self, response: Any) -> str:
        if response is None:
            return ""
        if isinstance(response, str):
            return response

        for key in ("text", "delta", "output_text"):
            text = _get(response, key)
            if isinstance(text, str):
                return text

        content = _extract_content_text(_get(response, "content"))
        if content is not None:
            return content

        message = _get(response, "message")
        message_content = _extract_content_text(_get(message, "content"))
        if message_content is not None:
            return message_content

        choices = _get(response, "choices")
        if isinstance(choices, list) and choices:
            first = choices[0]
            choice_text = _get(first, "text")
            if isinstance(choice_text, str):
                return choice_text

            message = _get(first, "message")
            message_content = _extract_content_text(_get(message, "content"))
            if message_content is not None:
                return message_content

        return str(response)

    def _extract_usage_from_response(self, response: Any) -> TokenUsage:
        if response is None:
            return TokenUsage()

        if _get(response, "type") == "metadata":
            payload = _get(response, "data")
            usage = self._extract_usage_from_response(payload)
            if usage.total_tokens:
                return usage

        # Check multiple possible locations for usage data:
        # 1. response.usage (OpenAI/Anthropic pattern)
        # 2. response.usage_metadata (Gemini pattern)
        # 3. response itself (if it's a dict with usage keys)
        for candidate in (
            _get(response, "usage"),
            _get(response, "usage_metadata"),
            response,
        ):
            if candidate is None:
                continue
            for input_keys, output_keys in self._USAGE_SHAPES:
                input_tokens = _first_int(candidate, input_keys)
                output_tokens = _first_int(candidate, output_keys)
                if input_tokens or output_tokens:
                    return TokenUsage(
                        input_tokens=input_tokens,
                        output_tokens=output_tokens,
                    )

        return TokenUsage()


_DEFAULT_RESPONSE_PROCESSOR = ResponseProcessor()


def extract_token_usage(
    response: Any,
    *,
    model: Optional[str] = None,
    input_payload: Any = None,
    input_text: Optional[str] = None,
) -> TokenUsage:
    return _DEFAULT_RESPONSE_PROCESSOR.extract_token_usage(
        response,
        model=model,
        input_payload=input_payload,
        input_text=input_text,
    )


def extract_text(response: Any) -> str:
    return _DEFAULT_RESPONSE_PROCESSOR.extract_text(response)
