from __future__ import annotations

import asyncio
import inspect
import warnings
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, AsyncIterator, Callable, Dict, Iterator, Mapping, Optional, Sequence

from llm_observability.core.contracts import (
    ObservationSemantics,
    ObservationSource,
    merge_framework_metadata,
    normalize_semantics,
)
from llm_observability.core.context import IdentityManager
from llm_observability.core.metadata import MetadataValidator
from llm_observability.core.span_state import SpanState, _span_state_var
from llm_observability.engine.data_resolution import resolve_observation_data
from llm_observability.pricing.tokens import ResponseProcessor
from llm_observability.core.types import TokenUsage
_UNSET = object()


def _as_bool(value: Any, *, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return bool(value)
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"1", "true", "yes", "on"}:
            return True
        if normalized in {"0", "false", "no", "off", ""}:
            return False
    return bool(value)


def _coerce_int(value: Any, *, default: int) -> int:
    if isinstance(value, bool):
        return default
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    if isinstance(value, str):
        try:
            return int(value)
        except ValueError:
            return default
    return default


def _first_present(mapping: Mapping[str, Any], names: Sequence[str]) -> Optional[Any]:
    for name in names:
        if name in mapping and mapping[name] is not None:
            return mapping[name]
    return None


def _merge_tags(
    default_tags: Sequence[str],
    custom_tags: Optional[Sequence[str]],
    environment: Optional[str],
) -> tuple[str, ...]:
    merged = list(default_tags)
    if custom_tags:
        merged.extend(custom_tags)
    if environment:
        merged.append(f"env:{environment}")
    return tuple(dict.fromkeys(merged))

def _build_input_payload(
    args: Sequence[Any],
    kwargs: Mapping[str, Any],
    func: Optional[Callable] = None, 
) -> Dict[str, Any]:
    if func is not None:
        try:
            sig = inspect.signature(func)
            bound = sig.bind(*args, **kwargs)
            bound.apply_defaults()
            result = dict(bound.arguments)
            result.pop("cost_details", None)
            result.pop("self", None)
            result.pop("cls", None)
            return result   
        except (TypeError, ValueError):
            pass

    sanitized_kwargs = dict(kwargs)
    sanitized_kwargs.pop("cost_details", None)
    return {"args": list(args), "kwargs": sanitized_kwargs}


@dataclass(frozen=True)
class PreparedObservation:
    name: str
    as_type: str
    observation_source: ObservationSource
    semantics: ObservationSemantics
    model: str
    input_payload: Any
    input_text: str
    metadata: Dict[str, Any]
    level: str
    session_id: Optional[str]
    user_id: Optional[str]
    tags: tuple[str, ...]
    trace_context: Optional[Dict[str, str]]
    explicit_usage: Optional[TokenUsage]
    explicit_cost_details: Optional[Dict[str, float]]
    max_stream_output_chars: int
    io_processor: Optional[Callable[[Any], Any]] = None
    capture_input: bool = True
    capture_output: bool = True


@dataclass
class EnrichedExecution:
    result: Any
    model: str
    output: str
    usage: Optional[TokenUsage]
    include_usage_details: bool
    cost_details: Optional[Dict[str, float]]
    metadata: Dict[str, Any]
    # Store end_time for latency calculation by Langfuse
    end_time: Optional[datetime] = None

    def to_update_payload(self) -> Dict[str, Any]:
        """Build payload for Langfuse update/end call.

        Uses native Langfuse usage parameter format (Change Five):
        - usage: {input, output, unit, input_cost, output_cost, total_cost}
        - level: passed as top-level parameter
        - output: passed as top-level parameter
        """
        payload: Dict[str, Any] = {
            "model": self.model,
            "output": self.output,
            "metadata": dict(self.metadata),
        }

        usage_dict: Dict[str, Any] = {}
        if self.include_usage_details and self.usage is not None:
            usage_dict.update(
                {
                    "input": self.usage.input_tokens,
                    "output": self.usage.output_tokens,
                    "total": self.usage.total_tokens,
                    "unit": "TOKENS",
                }
            )
        if self.cost_details is not None:
            usage_dict["input_cost"] = self.cost_details.get("input", 0.0)
            usage_dict["output_cost"] = self.cost_details.get("output", 0.0)
            usage_dict["total_cost"] = self.cost_details.get("total", 0.0)

        if usage_dict:
            payload["usage_details"] = usage_dict

        return payload


class TraceEnricher:
    """Prepare call metadata and enrich execution results before Langfuse updates."""

    def __init__(
        self,
        response_processor: ResponseProcessor,
        metadata_validator: MetadataValidator,
        identity_manager: IdentityManager,
    ) -> None:
        self.response_processor = response_processor
        self.metadata_validator = metadata_validator
        self.identity_manager = identity_manager

    def prepare_observation(
        self,
        *,
        config: Any,
        func: Optional[Callable] = None,
        name: str,
        as_type: str,
        observation_source: ObservationSource = "framework_decorator",
        args: Sequence[Any],
        kwargs: Mapping[str, Any],
        model: Optional[str] = None,
        tags: Optional[Sequence[str]] = None,
        metadata: Optional[Mapping[str, Any]] = None,
        semantic_kind: Optional[str] = None,
        semantic_attributes: Optional[Mapping[str, Any]] = None,
        level: Optional[str] = None,
        session_id: Optional[str] = None,
        user_id: Optional[str] = None,
        trace_context: Optional[Mapping[str, str]] = None,
        input_payload: Any = _UNSET,
        capture_input: bool = True,
        capture_output: bool = True,
    ) -> PreparedObservation:
        resolved_model = self._resolve_model(config, model)
        resolved_session_id = self._resolve_session_id(config, kwargs, session_id)
        resolved_user_id = self._resolve_user_id(config, kwargs, user_id)
        resolved_level = level or self.identity_manager.get_level() or "INFO"
        validated_metadata = self.metadata_validator.validate(metadata, config.metadata_mode)
        resolved_semantics = normalize_semantics(
            kind=semantic_kind,
            attributes=semantic_attributes,
        )
        merged_tags = _merge_tags(config.default_tags, tags, config.environment)
        explicit_usage = self._resolve_usage_override(config, kwargs)
        explicit_cost_details = self._resolve_cost_override(kwargs)
        resolved_input_payload = (
            _build_input_payload(args, kwargs, func=func)
            if input_payload is _UNSET
            else input_payload
        )

        # Apply I/O processor for redaction if configured
        io_processor = getattr(config, "io_processor", None)
        if io_processor is not None and capture_input and resolved_input_payload is not None:
            resolved_input_payload = io_processor(resolved_input_payload)


        return PreparedObservation(
            name=name,
            as_type=as_type,
            observation_source=observation_source,
            semantics=resolved_semantics,
            model=resolved_model,
            input_payload=resolved_input_payload if capture_input else None,
            input_text=self.response_processor.serialize_input(resolved_input_payload) if capture_input else "",
            metadata=merge_framework_metadata(validated_metadata, semantics=resolved_semantics),
            level=resolved_level,
            session_id=resolved_session_id,
            user_id=resolved_user_id,
            tags=merged_tags,
            trace_context=dict(trace_context) if trace_context is not None else None,
            explicit_usage=explicit_usage,
            explicit_cost_details=explicit_cost_details,
            max_stream_output_chars=max(
                0,
                _coerce_int(config.extra.get("max_stream_output_chars"), default=4000),
            ),
            io_processor=io_processor,
            capture_input=capture_input,
            capture_output=capture_output,
        )

    def wrap_execution(
        self,
        func: Any,
        args: Sequence[Any],
        kwargs: Mapping[str, Any],
        prepared: PreparedObservation,
    ) -> Any:
        # Push SpanState into context for manual reporting via current_span()
        span_state = SpanState(
            trace_id=self.identity_manager.get_trace_id(),
            observation_source=prepared.observation_source,
        )
        span_token = _span_state_var.set(span_state)

        if inspect.isasyncgenfunction(func):
            return AsyncStreamingExecution(
                source=func(*args, **kwargs),
                enricher=self,
                prepared=prepared,
                span_state_token=span_token,
            )

        if inspect.isgeneratorfunction(func):
            return StreamingExecution(
                source=func(*args, **kwargs),
                enricher=self,
                prepared=prepared,
                span_state_token=span_token,
            )

        try:
            if asyncio.iscoroutinefunction(func):
                async def _run() -> EnrichedExecution:
                    result = await func(*args, **kwargs)
                    return self._enrich_result(result, prepared, span_state)

                return _run()

            result = func(*args, **kwargs)
            return self._enrich_result(result, prepared, span_state)
        finally:
            if not (inspect.isasyncgenfunction(func) or inspect.isgeneratorfunction(func)):
                _span_state_var.reset(span_token)

    def build_error_payload(
        self,
        prepared: PreparedObservation,
        exc: BaseException,
    ) -> Dict[str, Any]:
        """Build error payload with level and status_message as top-level parameters (Change Eight)."""
        return {
            "level": "ERROR",
            "status_message": str(exc),
            "metadata": {**prepared.metadata, "error": str(exc)},
        }

    def extract_stream_text(self, chunk: Any) -> str:
        if chunk is None:
            return ""
        if isinstance(chunk, str):
            return chunk
        if isinstance(chunk, Mapping):
            delta = chunk.get("delta")
            if isinstance(delta, str):
                return delta
            data = chunk.get("data")
            if isinstance(data, Mapping):
                nested_text = data.get("text")
                if isinstance(nested_text, str):
                    return nested_text

        extracted = self.response_processor.extract_text(chunk)
        return "" if extracted == str(chunk) else extracted

    def build_stream_outcome(
        self,
        *,
        prepared: PreparedObservation,
        span_state: Optional[SpanState],
        usage: Optional[TokenUsage],
        usage_source: Optional[str],
        output: str,
    ) -> EnrichedExecution:
        # Capture end_time for Langfuse latency calculation
        end_time = datetime.now(timezone.utc)

        resolved = resolve_observation_data(
            prepared=prepared,
            span_state=span_state,
            default_output=output,
            provider_usage=usage,
            provider_source="sdk_adapter",
        )
        resolved_output = resolved.output
        if resolved_output and prepared.io_processor is not None:
            resolved_output = prepared.io_processor(resolved_output)
        return EnrichedExecution(
            result=output,
            model=resolved.model,
            output=resolved_output,
            usage=resolved.usage,
            include_usage_details=resolved.include_usage_details,
            cost_details=resolved.cost_details,
            metadata=resolved.metadata,
            end_time=end_time,
        )

    def _resolve_model(self, config: Any, explicit_model: Optional[str]) -> str:
        if explicit_model:
            return explicit_model
        if config.default_model:
            return config.default_model

        if _as_bool(config.extra.get("strict_model_resolution"), default=False):
            raise ValueError(
                "No model configured for observation. "
                "Set configure(default_model=...) or pass model=... to @observe(...)."
            )

        warnings.warn(
            "No model configured for observation; defaulting to 'unknown-model'. "
            "Set configure(default_model=...) or pass model=... to @observe(...).",
            stacklevel=4,
        )
        return "unknown-model"

    def _resolve_session_id(
        self,
        config: Any,
        kwargs: Mapping[str, Any],
        explicit_session_id: Optional[str],
    ) -> Optional[str]:
        if explicit_session_id is not None:
            return explicit_session_id

        resolved = _first_present(kwargs, config.session_id_keys)
        if resolved is not None:
            return str(resolved)

        return self.identity_manager.get_session_id() or self.identity_manager.get_conversation_id()

    def _resolve_user_id(
        self,
        config: Any,
        kwargs: Mapping[str, Any],
        explicit_user_id: Optional[str],
    ) -> Optional[str]:
        if explicit_user_id is not None:
            return explicit_user_id

        resolved = _first_present(kwargs, config.user_id_keys)
        if resolved is not None:
            return str(resolved)

        return self.identity_manager.get_user_id()

    def _resolve_usage_override(
        self,
        config: Any,
        kwargs: Mapping[str, Any],
    ) -> Optional[TokenUsage]:
        input_tokens = _first_present(kwargs, config.input_token_keys)
        output_tokens = _first_present(kwargs, config.output_token_keys)

        if input_tokens is None and output_tokens is None:
            return None

        return TokenUsage(
            input_tokens=_coerce_int(input_tokens, default=0),
            output_tokens=_coerce_int(output_tokens, default=0),
        )

    def _resolve_cost_override(
        self,
        kwargs: Mapping[str, Any],
    ) -> Optional[Dict[str, float]]:
        raw_cost_details = kwargs.get("cost_details")
        if not isinstance(raw_cost_details, Mapping):
            return None

        normalized: Dict[str, float] = {}
        for key, value in raw_cost_details.items():
            if isinstance(key, str) and isinstance(value, (int, float)) and not isinstance(value, bool):
                normalized[key] = float(value)
        return normalized or None

    def _enrich_result(
        self,
        result: Any,
        prepared: PreparedObservation,
        span_state: Optional[SpanState] = None,
    ) -> EnrichedExecution:
        # Capture end_time for Langfuse latency calculation 
        end_time = datetime.now(timezone.utc)

        # Resolution chain: explicit decorator args > manual SpanState > automatic extraction
        resolved_model = prepared.model
        if span_state is not None and span_state.model is not None:
            resolved_model = span_state.model

        output_text = self.response_processor.extract_text(result)
        extracted_usage = self.response_processor.extract_token_usage(
            result,
            model=resolved_model,
            input_text=prepared.input_text,
        )
        resolved = resolve_observation_data(
            prepared=prepared,
            span_state=span_state,
            default_output=output_text,
            provider_usage=extracted_usage,
            provider_source="sdk_adapter",
        )
        output_text = resolved.output
        if prepared.capture_output and prepared.io_processor is not None:
            output_text = prepared.io_processor(output_text)

        return EnrichedExecution(
            result=result,
            model=resolved.model,
            output=output_text if prepared.capture_output else "",
            usage=resolved.usage,
            include_usage_details=resolved.include_usage_details,
            cost_details=resolved.cost_details,
            metadata=resolved.metadata,
            end_time=end_time,
        )


class StreamingExecution(Iterator[Any]):
    def __init__(
        self,
        *,
        source: Iterator[Any],
        enricher: TraceEnricher,
        prepared: PreparedObservation,
        span_state_token: Any = None,
    ) -> None:
        self._source = source
        self._enricher = enricher
        self._prepared = prepared
        self._span_state_token = span_state_token
        self._usage = TokenUsage()
        self._output_chunks: list[str] = []
        self._output_chars = 0
        self.outcome: Optional[EnrichedExecution] = None

    def __iter__(self) -> "StreamingExecution":
        return self

    def __next__(self) -> Any:
        try:
            chunk = next(self._source)
        except StopIteration:
            self.finalize()
            raise

        self._record_chunk(chunk)
        return chunk

    def finalize(self) -> EnrichedExecution:
        if self.outcome is None:
            # Check SpanState for manual usage override
            span_state = _span_state_var.get()
            manual_usage = span_state.usage if span_state is not None else None
            base_usage = self._prepared.explicit_usage or manual_usage
            usage_source: Optional[str] = (
                "explicit"
                if self._prepared.explicit_usage is not None
                else "manual"
                if manual_usage is not None
                else None
            )
            if base_usage is None and self._usage.total_tokens > 0:
                base_usage = self._usage
                usage_source = "provider"

            self.outcome = self._enricher.build_stream_outcome(
                prepared=self._prepared,
                span_state=span_state,
                usage=base_usage,
                usage_source=usage_source,
                output="".join(self._output_chunks),
            )
            if self._span_state_token is not None:
                _span_state_var.reset(self._span_state_token)
                self._span_state_token = None
        return self.outcome

    def fail(self) -> EnrichedExecution:
        return self.finalize()

    def _record_chunk(self, chunk: Any) -> None:
        chunk_usage = self._enricher.response_processor.extract_token_usage(chunk)
        self._usage = TokenUsage(
            input_tokens=self._usage.input_tokens + chunk_usage.input_tokens,
            output_tokens=self._usage.output_tokens + chunk_usage.output_tokens,
        )
        if not self._prepared.capture_output:
            return

        chunk_text = self._enricher.extract_stream_text(chunk)
        if not chunk_text or self._output_chars >= self._prepared.max_stream_output_chars:
            return

        remaining = self._prepared.max_stream_output_chars - self._output_chars
        slice_text = chunk_text[:remaining]
        if slice_text:
            self._output_chunks.append(slice_text)
            self._output_chars += len(slice_text)


class AsyncStreamingExecution(AsyncIterator[Any]):
    def __init__(
        self,
        *,
        source: AsyncIterator[Any],
        enricher: TraceEnricher,
        prepared: PreparedObservation,
        span_state_token: Any = None,
    ) -> None:
        self._source = source
        self._enricher = enricher
        self._prepared = prepared
        self._span_state_token = span_state_token
        self._usage = TokenUsage()
        self._output_chunks: list[str] = []
        self._output_chars = 0
        self.outcome: Optional[EnrichedExecution] = None

    def __aiter__(self) -> "AsyncStreamingExecution":
        return self

    async def __anext__(self) -> Any:
        try:
            chunk = await self._source.__anext__()
        except StopAsyncIteration:
            self.finalize()
            raise

        self._record_chunk(chunk)
        return chunk

    def finalize(self) -> EnrichedExecution:
        if self.outcome is None:
            # Check SpanState for manual usage override
            span_state = _span_state_var.get()
            manual_usage = span_state.usage if span_state is not None else None
            base_usage = self._prepared.explicit_usage or manual_usage
            usage_source: Optional[str] = (
                "explicit"
                if self._prepared.explicit_usage is not None
                else "manual"
                if manual_usage is not None
                else None
            )
            if base_usage is None and self._usage.total_tokens > 0:
                base_usage = self._usage
                usage_source = "provider"

            self.outcome = self._enricher.build_stream_outcome(
                prepared=self._prepared,
                span_state=span_state,
                usage=base_usage,
                usage_source=usage_source,
                output="".join(self._output_chunks),
            )
            if self._span_state_token is not None:
                _span_state_var.reset(self._span_state_token)
                self._span_state_token = None
        return self.outcome

    def fail(self) -> EnrichedExecution:
        return self.finalize()

    def _record_chunk(self, chunk: Any) -> None:
        chunk_usage = self._enricher.response_processor.extract_token_usage(chunk)
        self._usage = TokenUsage(
            input_tokens=self._usage.input_tokens + chunk_usage.input_tokens,
            output_tokens=self._usage.output_tokens + chunk_usage.output_tokens,
        )
        if not self._prepared.capture_output:
            return

        chunk_text = self._enricher.extract_stream_text(chunk)
        if not chunk_text or self._output_chars >= self._prepared.max_stream_output_chars:
            return

        remaining = self._prepared.max_stream_output_chars - self._output_chars
        slice_text = chunk_text[:remaining]
        if slice_text:
            self._output_chunks.append(slice_text)
            self._output_chars += len(slice_text)
