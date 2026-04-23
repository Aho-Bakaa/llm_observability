from __future__ import annotations

import json
from typing import Any, Mapping, Optional, Sequence

from llm_observability.core.contracts import (
    NormalizedObservationUpdate,
    NormalizedTraceUpdate,
    merge_framework_metadata,
    normalize_cost_details,
    normalize_semantics,
    normalize_tags,
)
from llm_observability.core.span_state import current_span
from llm_observability.core.types import TokenUsage

_UNSET = object()

try:
    from langfuse._client.attributes import LangfuseOtelSpanAttributes as _LangfuseAttrs
except Exception:
    class _LangfuseAttrs:
        TRACE_NAME = "langfuse.trace.name"
        TRACE_USER_ID = "user.id"
        TRACE_SESSION_ID = "session.id"
        TRACE_TAGS = "langfuse.trace.tags"
        TRACE_PUBLIC = "langfuse.trace.public"
        TRACE_METADATA = "langfuse.trace.metadata"
        TRACE_INPUT = "langfuse.trace.input"
        TRACE_OUTPUT = "langfuse.trace.output"
        OBSERVATION_METADATA = "langfuse.observation.metadata"
        OBSERVATION_OUTPUT = "langfuse.observation.output"
        OBSERVATION_MODEL = "langfuse.observation.model.name"
        OBSERVATION_USAGE_DETAILS = "langfuse.observation.usage_details"
        OBSERVATION_COST_DETAILS = "langfuse.observation.cost_details"


def _try_get_config() -> Any:
    try:
        from llm_observability.core.config import FrameworkConfig

        return FrameworkConfig.get_config()
    except Exception:
        return None


def _get_current_otel_span() -> Any:
    try:
        from opentelemetry import trace as otel_trace_api
    except Exception:
        return None

    span = otel_trace_api.get_current_span()
    if span is None:
        return None

    is_recording = getattr(span, "is_recording", None)
    if callable(is_recording) and not is_recording():
        return None
    return span


def _serialize(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return json.dumps(value, default=str)


def _validate_metadata(metadata: Optional[Mapping[str, Any]]) -> dict[str, Any]:
    if metadata is None:
        return {}

    config = _try_get_config()
    if config is None:
        return dict(metadata)

    return config.metadata_validator.validate(metadata, config.metadata_mode)


def _apply_span_attributes(attributes: Mapping[str, Any]) -> bool:
    span = _get_current_otel_span()
    if span is None:
        return False

    for key, value in attributes.items():
        if value is None:
            continue
        span.set_attribute(key, value)
    return True


def _observation_attributes_from_update(update: NormalizedObservationUpdate) -> dict[str, Any]:
    attributes: dict[str, Any] = {}
    metadata = merge_framework_metadata(
        update.metadata,
        semantics=update.semantics,
    )

    if update.model is not None:
        attributes[_LangfuseAttrs.OBSERVATION_MODEL] = update.model
    if update.output is not None:
        attributes[_LangfuseAttrs.OBSERVATION_OUTPUT] = _serialize(update.output)
    if update.usage is not None:
        attributes[_LangfuseAttrs.OBSERVATION_USAGE_DETAILS] = _serialize(
            {
                "input": update.usage.input_tokens,
                "output": update.usage.output_tokens,
                "total": update.usage.total_tokens,
                "unit": "TOKENS",
            }
        )
    if update.cost_details is not None:
        attributes[_LangfuseAttrs.OBSERVATION_COST_DETAILS] = _serialize(update.cost_details)
    for key, value in metadata.items():
        attributes[f"{_LangfuseAttrs.OBSERVATION_METADATA}.{key}"] = _serialize(value)

    return attributes


def _trace_attributes_from_update(update: NormalizedTraceUpdate) -> dict[str, Any]:
    attributes: dict[str, Any] = {}

    if update.session_id is not None:
        attributes[_LangfuseAttrs.TRACE_SESSION_ID] = update.session_id
    if update.user_id is not None:
        attributes[_LangfuseAttrs.TRACE_USER_ID] = update.user_id
    if update.tags:
        attributes[_LangfuseAttrs.TRACE_TAGS] = list(update.tags)
    if update.name is not None:
        attributes[_LangfuseAttrs.TRACE_NAME] = update.name
    if update.public is not None:
        attributes[_LangfuseAttrs.TRACE_PUBLIC] = update.public
    if update.input_payload is not None:
        attributes[_LangfuseAttrs.TRACE_INPUT] = _serialize(update.input_payload)
    if update.output is not None:
        attributes[_LangfuseAttrs.TRACE_OUTPUT] = _serialize(update.output)
    for key, value in update.metadata.items():
        attributes[f"{_LangfuseAttrs.TRACE_METADATA}.{key}"] = _serialize(value)

    return attributes


def _build_usage(
    *,
    usage: Optional[TokenUsage],
    input_tokens: Optional[int],
    output_tokens: Optional[int],
) -> Optional[TokenUsage]:
    if usage is not None:
        return usage
    if input_tokens is None and output_tokens is None:
        return None
    return TokenUsage(input_tokens=input_tokens or 0, output_tokens=output_tokens or 0)


def update_current_observation(
    *,
    model: Optional[str] = None,
    output: Any = _UNSET,
    metadata: Optional[Mapping[str, Any]] = None,
    semantic_kind: Optional[str] = None,
    semantic_attributes: Optional[Mapping[str, Any]] = None,
    usage: Optional[TokenUsage] = None,
    input_tokens: Optional[int] = None,
    output_tokens: Optional[int] = None,
    cost_details: Optional[Mapping[str, Any]] = None,
) -> None:
    """Apply a late update to the active observation.

    Inside framework-managed spans, the update is stored and merged into the final
    observation update. When a native OTel/Langfuse span is active, the same data is
    also written as span attributes so native integrations can pick it up.
    """
    normalized_update = NormalizedObservationUpdate(
        model=model,
        output=None if output is _UNSET else output,
        usage=_build_usage(
            usage=usage,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        ),
        cost_details=normalize_cost_details(cost_details),
        metadata=_validate_metadata(metadata),
        semantics=normalize_semantics(
            kind=semantic_kind,
            attributes=semantic_attributes,
        ),
    )

    has_framework_state = False
    try:
        span_state = current_span()
    except RuntimeError:
        span_state = None
    if span_state is not None:
        span_state.apply_update(normalized_update)
        has_framework_state = True

    has_native_state = _apply_span_attributes(_observation_attributes_from_update(normalized_update))
    if not has_framework_state and not has_native_state:
        raise RuntimeError(
            "update_current_observation() called without an active observation context."
        )


def update_current_trace(
    *,
    session_id: Optional[str] = None,
    user_id: Optional[str] = None,
    tags: Optional[Sequence[str]] = None,
    metadata: Optional[Mapping[str, Any]] = None,
    name: Optional[str] = None,
    public: Optional[bool] = None,
    input_payload: Any = _UNSET,
    output: Any = _UNSET,
) -> None:
    """Apply a late update to the active trace.

    When the configured client supports trace updates directly, use that path.
    Otherwise, write the corresponding attributes onto the active OTel span.
    """
    normalized_update = NormalizedTraceUpdate(
        session_id=session_id,
        user_id=user_id,
        tags=normalize_tags(tags),
        metadata=_validate_metadata(metadata),
        name=name,
        public=public,
        input_payload=None if input_payload is _UNSET else input_payload,
        output=None if output is _UNSET else output,
    )

    config = _try_get_config()
    has_client_update = False
    if config is not None:
        if session_id is not None:
            config.identity_manager.set_session_id(session_id)
        if user_id is not None:
            config.identity_manager.set_user_id(user_id)

        update_trace = getattr(config.client, "update_current_trace", None)
        if callable(update_trace):
            payload: dict[str, Any] = {}
            if session_id is not None:
                payload["session_id"] = session_id
            if user_id is not None:
                payload["user_id"] = user_id
            if normalized_update.tags:
                payload["tags"] = list(normalized_update.tags)
            if normalized_update.metadata:
                payload["metadata"] = dict(normalized_update.metadata)
            if normalized_update.name is not None:
                payload["name"] = normalized_update.name
            if normalized_update.public is not None:
                payload["public"] = normalized_update.public
            if normalized_update.input_payload is not None:
                payload["input"] = normalized_update.input_payload
            if normalized_update.output is not None:
                payload["output"] = normalized_update.output

            if payload:
                update_trace(**payload)
                has_client_update = True

    has_native_state = _apply_span_attributes(_trace_attributes_from_update(normalized_update))
    if not has_client_update and not has_native_state:
        raise RuntimeError("update_current_trace() called without an active trace context.")


def set_current_usage(*, input_tokens: int = 0, output_tokens: int = 0) -> None:
    update_current_observation(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
    )


def set_current_model(name: str) -> None:
    update_current_observation(model=name)


def set_current_cost_details(
    *,
    input: float = 0.0,
    output: float = 0.0,
    total: Optional[float] = None,
) -> None:
    update_current_observation(
        cost_details={
            "input": float(input),
            "output": float(output),
            "total": float(total) if total is not None else float(input) + float(output),
        }
    )


def set_current_semantics(
    kind: str,
    *,
    attributes: Optional[Mapping[str, Any]] = None,
    **kwargs: Any,
) -> None:
    merged_attributes = dict(attributes or {})
    merged_attributes.update(kwargs)
    update_current_observation(
        semantic_kind=kind,
        semantic_attributes=merged_attributes,
    )
