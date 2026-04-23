from __future__ import annotations

import functools
import inspect
import sys
from contextlib import contextmanager
from typing import Any, AsyncGenerator, Callable, Dict, Generator, Mapping, Optional, Sequence, TypeVar

from llm_observability.engine.enricher import AsyncStreamingExecution, StreamingExecution

F = TypeVar("F", bound=Callable[..., Any])


class UnifiedDecorator:
    """User-facing decorator API built on the enricher and Langfuse adapter.
    """

    def __init__(self, *, trace_enricher: Any, langfuse_adapter: Any) -> None:
        self.trace_enricher = trace_enricher
        self.langfuse_adapter = langfuse_adapter

    def observe(
        self,
        _func: Optional[F] = None,
        *,
        name: Optional[str] = None,
        model: Optional[str] = None,
        tags: Optional[Sequence[str]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        semantic_kind: Optional[str] = None,
        semantic_attributes: Optional[Mapping[str, Any]] = None,
        level: Optional[str] = None,
        session_id: Optional[str] = None,
        user_id: Optional[str] = None,
        trace_context: Optional[Dict[str, str]] = None,
        as_type: str = "generation",
        capture_input: bool = True,
        capture_output: bool = True,
    ) -> Callable[[F], F] | F:
        def decorator(func: F) -> F:
            resolved_name = name or func.__name__

            if inspect.isasyncgenfunction(func):
                @functools.wraps(func)
                async def async_gen_wrapper(*args: Any, **kwargs: Any) -> AsyncGenerator[Any, None]:
                    from llm_observability.core.config import FrameworkConfig

                    config = FrameworkConfig.get_config()
                    prepared = self.trace_enricher.prepare_observation(
                        config=config,
                        func=func,
                        name=resolved_name,
                        as_type=as_type,
                        observation_source="framework_decorator",
                        args=args,
                        kwargs=kwargs,
                        model=model,
                        tags=tags,
                        metadata=metadata,
                        semantic_kind=semantic_kind,
                        semantic_attributes=semantic_attributes,
                        level=level,
                        session_id=session_id,
                        user_id=user_id,
                        trace_context=trace_context,
                        capture_input=capture_input,
                        capture_output=capture_output,
                    )
                    context_manager = self.langfuse_adapter.observation_context(prepared)
                    observation = context_manager.__enter__()
                    execution: Optional[AsyncStreamingExecution] = None
                    exit_exc: tuple[Any, Any, Any] = (None, None, None)

                    try:
                        execution = self.trace_enricher.wrap_execution(func, args, kwargs, prepared)
                        async for chunk in execution:
                            yield chunk
                    except Exception as exc:
                        exit_exc = sys.exc_info()
                        self.langfuse_adapter.update_error(
                            observation,
                            payload=self.trace_enricher.build_error_payload(prepared, exc),
                        )
                        raise
                    finally:
                        try:
                            if execution is not None:
                                enriched = execution.fail() if exit_exc[0] else execution.finalize()
                                self.langfuse_adapter.update_observation(observation, enriched)
                        finally:
                            context_manager.__exit__(*exit_exc)

                return async_gen_wrapper  # type: ignore[return-value]

            if inspect.isgeneratorfunction(func):
                @functools.wraps(func)
                def gen_wrapper(*args: Any, **kwargs: Any) -> Generator[Any, None, None]:
                    from llm_observability.core.config import FrameworkConfig

                    config = FrameworkConfig.get_config()
                    prepared = self.trace_enricher.prepare_observation(
                        config=config,
                        func=func,
                        name=resolved_name,
                        as_type=as_type,
                        observation_source="framework_decorator",
                        args=args,
                        kwargs=kwargs,
                        model=model,
                        tags=tags,
                        metadata=metadata,
                        semantic_kind=semantic_kind,
                        semantic_attributes=semantic_attributes,
                        level=level,
                        session_id=session_id,
                        user_id=user_id,
                        trace_context=trace_context,
                        capture_input=capture_input,
                        capture_output=capture_output,
                    )
                    context_manager = self.langfuse_adapter.observation_context(prepared)
                    observation = context_manager.__enter__()
                    execution: Optional[StreamingExecution] = None
                    exit_exc: tuple[Any, Any, Any] = (None, None, None)

                    try:
                        execution = self.trace_enricher.wrap_execution(func, args, kwargs, prepared)
                        for chunk in execution:
                            yield chunk
                    except Exception as exc:
                        exit_exc = sys.exc_info()
                        self.langfuse_adapter.update_error(
                            observation,
                            payload=self.trace_enricher.build_error_payload(prepared, exc),
                        )
                        raise
                    finally:
                        try:
                            if execution is not None:
                                enriched = execution.fail() if exit_exc[0] else execution.finalize()
                                self.langfuse_adapter.update_observation(observation, enriched)
                        finally:
                            context_manager.__exit__(*exit_exc)

                return gen_wrapper  # type: ignore[return-value]

            if inspect.iscoroutinefunction(func):
                @functools.wraps(func)
                async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
                    from llm_observability.core.config import FrameworkConfig

                    config = FrameworkConfig.get_config()
                    prepared = self.trace_enricher.prepare_observation(
                        config=config,
                        func=func,
                        name=resolved_name,
                        as_type=as_type,
                        observation_source="framework_decorator",
                        args=args,
                        kwargs=kwargs,
                        model=model,
                        tags=tags,
                        metadata=metadata,
                        semantic_kind=semantic_kind,
                        semantic_attributes=semantic_attributes,
                        level=level,
                        session_id=session_id,
                        user_id=user_id,
                        trace_context=trace_context,
                        capture_input=capture_input,
                        capture_output=capture_output,
                    )
                    with self.langfuse_adapter.observation_context(prepared) as observation:
                        try:
                            enriched = await self.trace_enricher.wrap_execution(
                                func,
                                args,
                                kwargs,
                                prepared,
                            )
                        except Exception as exc:
                            self.langfuse_adapter.update_error(
                                observation,
                                payload=self.trace_enricher.build_error_payload(prepared, exc),
                            )
                            raise

                        self.langfuse_adapter.update_observation(observation, enriched)
                        return enriched.result

                return async_wrapper  # type: ignore[return-value]

            @functools.wraps(func)
            def wrapper(*args: Any, **kwargs: Any) -> Any:
                from llm_observability.core.config import FrameworkConfig

                config = FrameworkConfig.get_config()
                prepared = self.trace_enricher.prepare_observation(
                    config=config,
                    func=func,
                    name=resolved_name,
                    as_type=as_type,
                    observation_source="framework_decorator",
                    args=args,
                    kwargs=kwargs,
                    model=model,
                    tags=tags,
                    metadata=metadata,
                    semantic_kind=semantic_kind,
                    semantic_attributes=semantic_attributes,
                    level=level,
                    session_id=session_id,
                    user_id=user_id,
                    trace_context=trace_context,
                    capture_input=capture_input,
                    capture_output=capture_output,
                )
                with self.langfuse_adapter.observation_context(prepared) as observation:
                    try:
                        enriched = self.trace_enricher.wrap_execution(func, args, kwargs, prepared)
                    except Exception as exc:
                        self.langfuse_adapter.update_error(
                            observation,
                            payload=self.trace_enricher.build_error_payload(prepared, exc),
                        )
                        raise

                    self.langfuse_adapter.update_observation(observation, enriched)
                    return enriched.result

            return wrapper  # type: ignore[return-value]

        if _func is None:
            return decorator
        return decorator(_func)

    @contextmanager
    def span(
        self,
        *,
        name: str,
        as_type: str = "span",
        model: Optional[str] = None,
        tags: Optional[Sequence[str]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        semantic_kind: Optional[str] = None,
        semantic_attributes: Optional[Mapping[str, Any]] = None,
        level: Optional[str] = None,
        session_id: Optional[str] = None,
        user_id: Optional[str] = None,
        input_payload: Optional[Any] = None,
        trace_context: Optional[Dict[str, str]] = None,
    ) -> Generator[Any, None, None]:
        from llm_observability.core.config import FrameworkConfig
        from llm_observability.core.span_state import (
            SpanState,
            _span_state_var,
        )

        config = FrameworkConfig.get_config()
        prepared = self.trace_enricher.prepare_observation(
            config=config,
            name=name,
            as_type=as_type,
            observation_source="framework_context_manager",
            args=(),
            kwargs={},
            model=model,
            tags=tags,
            metadata=metadata,
            semantic_kind=semantic_kind,
            semantic_attributes=semantic_attributes,
            level=level,
            session_id=session_id,
            user_id=user_id,
            trace_context=trace_context,
            input_payload=input_payload,
        )

        trace_id = self.langfuse_adapter.identity_manager.get_trace_id()
        span_state = SpanState(
            trace_id=trace_id,
            observation_source="framework_context_manager",
        )
        span_token = _span_state_var.set(span_state)

        try:
            with self.langfuse_adapter.observation_context(prepared) as observation:
                yield observation
        finally:
            _span_state_var.reset(span_token)

    # Backward-compatible alias
    observe_span = span


def _get_unified_decorator() -> UnifiedDecorator:
    from llm_observability.core.config import FrameworkConfig

    return FrameworkConfig.get_config().unified_decorator


def observe(
    _func: Optional[F] = None,
    *,
    name: Optional[str] = None,
    model: Optional[str] = None,
    tags: Optional[Sequence[str]] = None,
    metadata: Optional[Dict[str, Any]] = None,
    semantic_kind: Optional[str] = None,
    semantic_attributes: Optional[Mapping[str, Any]] = None,
    level: Optional[str] = None,
    session_id: Optional[str] = None,
    user_id: Optional[str] = None,
    trace_context: Optional[Dict[str, str]] = None,
    as_type: str = "generation",
    capture_input: bool = True,
    capture_output: bool = True,
) -> Callable[[F], F] | F:
    """Call-site escape hatch for tracing functions you cannot decorate at definition.

    Use this for:
    - Third-party library functions you can't modify
    - Lambdas or anonymous functions
    - Specific call sites where you need call-site-specific tracing
    - LLM generation calls where you want ``as_type="generation"``

    For your own functions, prefer ``@trace`` instead.
    Creates a ``"generation"`` observation by default.
    """
    return _get_unified_decorator().observe(
        _func,
        name=name,
        model=model,
        tags=tags,
        metadata=metadata,
        semantic_kind=semantic_kind,
        semantic_attributes=semantic_attributes,
        level=level,
        session_id=session_id,
        user_id=user_id,
        trace_context=trace_context,
        as_type=as_type,
        capture_input=capture_input,
        capture_output=capture_output,
    )


def trace(
    _func: Optional[F] = None,
    *,
    name: Optional[str] = None,
    model: Optional[str] = None,
    tags: Optional[Sequence[str]] = None,
    metadata: Optional[Dict[str, Any]] = None,
    semantic_kind: Optional[str] = None,
    semantic_attributes: Optional[Mapping[str, Any]] = None,
    level: Optional[str] = None,
    session_id: Optional[str] = None,
    user_id: Optional[str] = None,
    trace_context: Optional[Dict[str, str]] = None,
    as_type: str = "span",
    capture_input: bool = True,
    capture_output: bool = True,
) -> Callable[[F], F] | F:
    """Primary definition-time decorator for tracing functions.

    Put ``@trace`` on any function that represents a meaningful operation:
    entry points, business logic, data processing, API handlers,
    background tasks, integrations — anything you want visible in traces.

    LLM calls are auto-instrumented separately.

    Creates a ``"span"`` observation by default (not a ``"generation"``).
    Use ``@observe()`` instead for LLM generation call-site wrapping.
    """
    return _get_unified_decorator().observe(
        _func,
        name=name,
        model=model,
        tags=tags,
        metadata=metadata,
        semantic_kind=semantic_kind,
        semantic_attributes=semantic_attributes,
        level=level,
        session_id=session_id,
        user_id=user_id,
        trace_context=trace_context,
        as_type=as_type,
        capture_input=capture_input,
        capture_output=capture_output,
    )


@contextmanager
def span(
    *,
    name: str,
    as_type: str = "span",
    model: Optional[str] = None,
    tags: Optional[Sequence[str]] = None,
    metadata: Optional[Dict[str, Any]] = None,
    semantic_kind: Optional[str] = None,
    semantic_attributes: Optional[Mapping[str, Any]] = None,
    level: Optional[str] = None,
    session_id: Optional[str] = None,
    user_id: Optional[str] = None,
    input_payload: Optional[Any] = None,
    trace_context: Optional[Dict[str, str]] = None,
) -> Generator[Any, None, None]:
    """Context manager for tracing code blocks that aren't separate functions.

    Use for inline logic, conditional branches, sections of a larger function,
    or any block-level operation you want visible as a span.
    """
    with _get_unified_decorator().span(
        name=name,
        as_type=as_type,
        model=model,
        tags=tags,
        metadata=metadata,
        semantic_kind=semantic_kind,
        semantic_attributes=semantic_attributes,
        level=level,
        session_id=session_id,
        user_id=user_id,
        input_payload=input_payload,
        trace_context=trace_context,
    ) as observation:
        yield observation


# Backward-compatible alias
observe_span = span
