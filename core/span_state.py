from __future__ import annotations

import contextvars
from typing import Any, Mapping, Optional

from llm_observability.core.contracts import (
    NormalizedObservationUpdate,
    ObservationSemantics,
    ObservationSource,
    normalize_cost_details,
    normalize_semantics,
)
from llm_observability.core.types import TokenUsage

_span_state_var: contextvars.ContextVar[Optional["SpanState"]] = contextvars.ContextVar(
    "lf_span_state",
    default=None,
)
_observation_stack_var: contextvars.ContextVar[tuple[str, ...]] = contextvars.ContextVar(
    "lf_observation_stack",
    default=(),
)


class SpanState:
    """Mutable state for the currently active span / generation.

    Created automatically by the decorator and stored in a context variable.
    Retrieve it inside a decorated function via ``current_span()`` to report
    usage data or model name that the decorator cannot extract automatically.
    """

    def __init__(
        self,
        *,
        trace_id: Optional[str] = None,
        observation_source: ObservationSource = "framework_decorator",
    ) -> None:
        self._trace_id = trace_id
        self._usage: Optional[TokenUsage] = None
        self._model: Optional[str] = None
        self._observation_source = observation_source
        self._pending_update = NormalizedObservationUpdate()

    @property
    def trace_id(self) -> Optional[str]:
        """Root trace ID for the current context."""
        return self._trace_id

    @property
    def usage(self) -> Optional[TokenUsage]:
        return self._usage

    @property
    def model(self) -> Optional[str]:
        return self._model

    @property
    def observation_source(self) -> ObservationSource:
        return self._observation_source

    @property
    def cost_details(self) -> Optional[dict[str, float]]:
        return self._pending_update.cost_details

    @property
    def metadata_updates(self) -> Mapping[str, Any]:
        return dict(self._pending_update.metadata)

    @property
    def output(self) -> Any:
        return self._pending_update.output

    @property
    def pending_update(self) -> NormalizedObservationUpdate:
        return self._pending_update

    @property
    def semantics(self) -> ObservationSemantics:
        return self._pending_update.semantics

    def set_usage(self, *, input_tokens: int = 0, output_tokens: int = 0) -> None:
        """Manually report token usage for the current span."""
        self._usage = TokenUsage(input_tokens=input_tokens, output_tokens=output_tokens)
        self._pending_update = self._pending_update.merged_with(
            NormalizedObservationUpdate(usage=self._usage)
        )

    def set_model(self, name: str) -> None:
        """Manually report the model name for the current span."""
        self._model = name
        self._pending_update = self._pending_update.merged_with(
            NormalizedObservationUpdate(model=name)
        )

    def set_cost_details(
        self,
        *,
        input: float = 0.0,
        output: float = 0.0,
        total: Optional[float] = None,
    ) -> None:
        """Manually report cost details for the current span."""
        resolved_total = float(total) if total is not None else float(input) + float(output)
        self._pending_update = self._pending_update.merged_with(
            NormalizedObservationUpdate(
                cost_details={
                    "input": float(input),
                    "output": float(output),
                    "total": resolved_total,
                }
            )
        )

    def update_metadata(
        self,
        metadata: Optional[Mapping[str, Any]] = None,
        **kwargs: Any,
    ) -> None:
        """Merge additional metadata into the current span update state."""
        merged_metadata = dict(metadata or {})
        merged_metadata.update(kwargs)
        if not merged_metadata:
            return
        self._pending_update = self._pending_update.merged_with(
            NormalizedObservationUpdate(metadata=merged_metadata)
        )

    def set_output(self, output: Any) -> None:
        """Override the recorded output for the current span."""
        self._pending_update = self._pending_update.merged_with(
            NormalizedObservationUpdate(output=output)
        )

    def set_semantics(
        self,
        kind: Optional[str] = None,
        attributes: Optional[Mapping[str, Any]] = None,
        **kwargs: Any,
    ) -> None:
        """Attach or update framework-level semantics for the current span."""
        merged_attributes = dict(attributes or {})
        merged_attributes.update(kwargs)
        semantics = normalize_semantics(
            kind=kind,
            attributes=merged_attributes,
        )
        if semantics.is_empty:
            return
        self._pending_update = self._pending_update.merged_with(
            NormalizedObservationUpdate(semantics=semantics)
        )

    def apply_update(self, update: NormalizedObservationUpdate) -> None:
        """Merge a normalized observation update into the current state."""
        if update.usage is not None:
            self._usage = update.usage
        if update.model is not None:
            self._model = update.model

        normalized_cost_details = normalize_cost_details(update.cost_details)
        self._pending_update = self._pending_update.merged_with(
            NormalizedObservationUpdate(
                model=update.model,
                output=update.output,
                usage=update.usage,
                cost_details=normalized_cost_details,
                metadata=dict(update.metadata),
                semantics=update.semantics,
                source=update.source,
            )
        )


def current_span() -> SpanState:
    """Return the mutable state for the currently active traced context.

    Raises ``RuntimeError`` if called outside of a ``@observe``-decorated
    function.
    """
    state = _span_state_var.get()
    if state is None:
        raise RuntimeError(
            "current_span() called outside of a traced context. "
            "It must be called inside a function decorated with @observe(...)."
        )
    return state


def current_trace_id() -> Optional[str]:
    """Return the root trace ID for the currently active context, or None."""
    state = _span_state_var.get()
    if state is not None:
        return state.trace_id
    return None


def push_current_observation_id(
    observation_id: Optional[str],
) -> Optional[contextvars.Token[tuple[str, ...]]]:
    """Push an active observation ID onto the current context-local stack."""
    if observation_id is None:
        return None
    current_stack = _observation_stack_var.get()
    return _observation_stack_var.set((*current_stack, observation_id))


def pop_current_observation_id(
    token: Optional[contextvars.Token[tuple[str, ...]]],
) -> None:
    """Restore the previous observation stack after a nested span exits."""
    if token is not None:
        _observation_stack_var.reset(token)


def get_current_parent_id() -> Optional[str]:
    """Return the active parent observation ID for the current traced context."""
    current_stack = _observation_stack_var.get()
    if current_stack:
        return current_stack[-1]
    return None
