from __future__ import annotations
import inspect
import warnings
from contextlib import contextmanager, nullcontext
from typing import Any, Callable, Dict, Iterator, Optional, Sequence
from llm_observability.core.context import IdentityManager
from llm_observability.core.span_state import (
    get_current_parent_id,
    pop_current_observation_id,
    push_current_observation_id,
)

_OBSERVATION_KWARG_SUPPORT_CACHE: Dict[type, Optional[set[str]]] = {}
_OBSERVATION_KWARG_WARNINGS: set[tuple[type, str]] = set()
_TRACE_KWARG_SUPPORT_CACHE: Dict[type, Optional[set[str]]] = {}
_TRACE_KWARG_WARNINGS: set[tuple[type, str]] = set()
_UPDATE_KWARG_WARNINGS: set[tuple[type, str]] = set()
_CUSTOM_STARTER_KWARG_SUPPORT_CACHE: Dict[type, Optional[set[str]]] = {}
_CUSTOM_STARTER_KWARG_WARNINGS: set[tuple[type, str]] = set()


def _supported_kwargs_from_callable(
    callable_obj: Any,
    cache: Dict[type, Optional[set[str]]],
    cache_key: type,
) -> Optional[set[str]]:
    supported_kwargs = cache.get(cache_key)
    if supported_kwargs is None and cache_key not in cache:
        try:
            signature = inspect.signature(callable_obj)
            parameters = signature.parameters.values()
            has_var_kwargs = any(
                parameter.kind == inspect.Parameter.VAR_KEYWORD for parameter in parameters
            )
            if has_var_kwargs:
                cache[cache_key] = None
            else:
                cache[cache_key] = {
                    parameter.name
                    for parameter in parameters
                    if parameter.kind
                    in (
                        inspect.Parameter.POSITIONAL_OR_KEYWORD,
                        inspect.Parameter.KEYWORD_ONLY,
                    )
                    and parameter.name != "self"
                }
        except (TypeError, ValueError):
            cache[cache_key] = None

        supported_kwargs = cache[cache_key]

    return supported_kwargs


class LangfuseAdapter:
    """Translate framework concepts into Langfuse client calls.

    Updated for Langfuse Python SDK v3/v4:
    - Uses start_as_current_observation() with context managers
    - Uses observation.update() for updates
    - Uses usage_details for token/cost info in generations
    - Session/user_id set via propagate_attributes or update_current_trace

    Position B handling:
    When a decorated @span runs inside an ADK's execution scope, the adapter
    detects the active ADK context and uses its native parent ID (OTel span
    context or Langfuse observation UUID) instead of our own stack. This
    prevents orphan spans when custom code runs inside ADK-managed loops.
    """

    def __init__(
        self,
        client: Any,
        *,
        identity_manager: IdentityManager,
        observation_starter: Optional[Callable[..., Any]] = None,
    ) -> None:
        self.client = client
        self.identity_manager = identity_manager
        self.observation_starter = observation_starter

    @staticmethod
    def create_client(
        *,
        public_key: str,
        secret_key: str,
        host: str,
        environment: str,
    ) -> Any:
        from langfuse import Langfuse

        return Langfuse(
            public_key=public_key,
            secret_key=secret_key,
            host=host,
            environment=environment,
        )

    def start_observation(
        self,
        *,
        name: str,
        as_type: str,
        model: Optional[str],
        input_payload: Any,
        metadata: Dict[str, Any],
        level: str,
        trace_context: Optional[Dict[str, str]] = None,
        session_id: Optional[str] = None,
        user_id: Optional[str] = None,
        tags: Optional[Sequence[str]] = None,
    ) -> Any:
        """Start an observation using Langfuse SDK v3/v4 patterns."""

        # Build payload for start_as_current_observation
        payload: Dict[str, Any] = {
            "name": name,
            "input": input_payload,
            "metadata": metadata,
            "level": level,
        }

        current_parent_id = get_current_parent_id()
        current_trace_id = self.identity_manager.get_trace_id()
        resolved_trace_context: Optional[Dict[str, str]] = None

        # Add optional fields if they exist
        if model is not None:
            payload["model"] = model
        if trace_context is not None:
            resolved_trace_context = {
                key: value
                for key, value in trace_context.items()
                if value is not None
            }
        elif current_parent_id is not None and current_trace_id is not None:
            resolved_trace_context = {
                "trace_id": current_trace_id,
                "parent_span_id": current_parent_id,
            }

        if resolved_trace_context is not None:
            payload["trace_context"] = dict(resolved_trace_context)
            if resolved_trace_context.get("trace_id") is not None:
                payload["trace_id"] = resolved_trace_context["trace_id"]
            if resolved_trace_context.get("parent_span_id") is not None:
                payload["parent_observation_id"] = resolved_trace_context["parent_span_id"]

        # Use custom starter if provided (for backward compatibility)
        if self.observation_starter is not None:
            starter_payload = dict(payload)
            # Custom starter might support session identity
            if session_id is not None:
                starter_payload["session_id"] = session_id
            if user_id is not None:
                starter_payload["user_id"] = user_id
            if tags is not None:
                starter_payload["tags"] = list(tags)
            starter_payload["client"] = self.client
            starter_payload["as_type"] = as_type
            starter_type = type(self.observation_starter)
            supported_kwargs = _supported_kwargs_from_callable(
                self.observation_starter,
                _CUSTOM_STARTER_KWARG_SUPPORT_CACHE,
                starter_type,
            )

            if supported_kwargs is not None:
                filtered_payload = {
                    key: value for key, value in starter_payload.items() if key in supported_kwargs
                }
                starter_payload = filtered_payload

            try:
                return self.observation_starter(**starter_payload)
            except Exception as exc:
                warnings.warn(
                    f"Custom observation_starter failed ({exc}); falling back to Langfuse client.",
                    stacklevel=3,
                )

        # Use the native Langfuse v3 method
        client_type = type(self.client)
        supported_kwargs = _supported_kwargs_from_callable(
            self.client.start_as_current_observation,
            _OBSERVATION_KWARG_SUPPORT_CACHE,
            client_type,
        )
        native_payload = payload
        if supported_kwargs is not None:
            native_payload = {
                key: value for key, value in payload.items() if key in supported_kwargs
            }
        return self.client.start_as_current_observation(
            as_type=as_type,
            **native_payload
        )

    @contextmanager
    def observation_context(self, prepared: Any) -> Iterator[Any]:
        """Context manager for observations.

        Detects Position B (custom code inside ADK execution) and routes to
        the appropriate parent resolution strategy:
        - LangGraph (callback-based): pass Langfuse UUID as parent_observation_id
        - OTel bridges: let OTel context propagation handle nesting
        - No ADK: use our own SpanState stack (Positions A, C, pure Python)
        """
        # --- Position B Detection ---
        from llm_observability.integrations.framework_bridge import (
            get_active_bridge,
        )

        bridge = get_active_bridge()

        if bridge is not None:
            native_parent = bridge.get_native_parent_id()
            # Only use Position B path if we actually got a parent ID
            if native_parent is not None:
                if bridge.bridge_type == "langfuse":
                    with self._observation_with_langfuse_parent(prepared, native_parent) as obs:
                        yield obs
                else:
                    with self._observation_let_otel_handle_it(prepared) as obs:
                        yield obs
                return

        # --- Positions A, C, no ADK: our stack is source of truth ---
        try:
            from langfuse import propagate_attributes
        except ImportError:
            propagate_attributes = None

        # 1. Start the observation (with trace identity kwargs)
        observation_cm = self.start_observation(
            name=prepared.name,
            as_type=prepared.as_type,
            model=prepared.model,
            input_payload=prepared.input_payload,
            metadata=prepared.metadata,
            level=prepared.level,
            trace_context=prepared.trace_context,
            session_id=getattr(prepared, "session_id", None),
            user_id=getattr(prepared, "user_id", None),
            tags=getattr(prepared, "tags", None),
        )

        # 2. Safely enter the Langfuse context manager
        with observation_cm as observation:
            # 3. Gather the trace attributes that Langfuse v4 expects to be propagated
            propagate_kwargs = {}
            if getattr(prepared, "session_id", None):
                propagate_kwargs["session_id"] = prepared.session_id
            if getattr(prepared, "user_id", None):
                propagate_kwargs["user_id"] = prepared.user_id
            if getattr(prepared, "tags", None):
                propagate_kwargs["tags"] = list(prepared.tags)

            previous_trace_id = self.identity_manager.get_trace_id()
            observation_stack_token = push_current_observation_id(
                getattr(observation, "id", None)
            )
            self.identity_manager.set_trace_id(
                getattr(observation, "trace_id", None) or previous_trace_id
            )

            try:
                native_observation_context = self._native_observation_context(observation)
                # 4. Activate native propagation if available and needed
                actual_propagate = getattr(self.client, "propagate_attributes", None) or propagate_attributes
                with native_observation_context:
                    if actual_propagate and propagate_kwargs:
                        with actual_propagate(**propagate_kwargs):
                            yield observation
                    else:
                        # Fallback: manual update if no specialized propagation exists
                        if propagate_kwargs:
                            update_trace = getattr(self.client, "update_current_trace", None)
                            if callable(update_trace):
                                try:
                                    update_trace(**propagate_kwargs)
                                except Exception:
                                    pass
                        yield observation
            finally:
                pop_current_observation_id(observation_stack_token)
                self.identity_manager.set_trace_id(previous_trace_id)

    @contextmanager
    def _push_observation_stack(self, observation: Any) -> Iterator[None]:
        """Push observation ID onto our stack so nested @span calls find their parent.

        Used by both OTel and LangGraph Position B paths.
        """
        obs_id = getattr(observation, "id", None)
        stack_token = push_current_observation_id(obs_id)
        try:
            yield
        finally:
            pop_current_observation_id(stack_token)

    def _propagate_trace_attributes(self, prepared: Any) -> None:
        """Propagate session_id, user_id, tags to Langfuse."""
        try:
            from langfuse import propagate_attributes
        except ImportError:
            return

        propagate_kwargs = {}
        if getattr(prepared, "session_id", None):
            propagate_kwargs["session_id"] = prepared.session_id
        if getattr(prepared, "user_id", None):
            propagate_kwargs["user_id"] = prepared.user_id
        if getattr(prepared, "tags", None):
            propagate_kwargs["tags"] = list(prepared.tags)

        if not propagate_kwargs:
            return

        actual_propagate = getattr(self.client, "propagate_attributes", None) or propagate_attributes
        if actual_propagate:
            try:
                actual_propagate(**propagate_kwargs)
            except Exception:
                pass
        else:
            update_trace = getattr(self.client, "update_current_trace", None)
            if callable(update_trace):
                try:
                    update_trace(**propagate_kwargs)
                except Exception:
                    pass

    @contextmanager
    def _observation_with_langfuse_parent(
        self, prepared: Any, langfuse_parent_id: str
    ) -> Iterator[Any]:
        """Position B (LangGraph): Use Langfuse observation UUID as parent.

        The parent ID is a Langfuse-format UUID from the CallbackHandler's
        internal state, resolved at @span call time.
        """
        trace_id = self.identity_manager.get_trace_id()
        session_id = (
            getattr(prepared, "session_id", None)
            or self.identity_manager.get_session_id()
        )
        user_id = (
            getattr(prepared, "user_id", None)
            or self.identity_manager.get_user_id()
        )
        tags = getattr(prepared, "tags", None)

        payload: Dict[str, Any] = {
            "name": prepared.name,
            "input": prepared.input_payload,
            "metadata": prepared.metadata,
            "level": prepared.level,
            "trace_id": trace_id,
            "parent_observation_id": langfuse_parent_id,
        }
        if prepared.model:
            payload["model"] = prepared.model

        client_type = type(self.client)
        supported_kwargs = _supported_kwargs_from_callable(
            self.client.start_as_current_observation,
            _OBSERVATION_KWARG_SUPPORT_CACHE,
            client_type,
        )
        if supported_kwargs is not None:
            payload = {
                key: value for key, value in payload.items() if key in supported_kwargs
            }

        observation_cm = self.client.start_as_current_observation(
            as_type=prepared.as_type,
            **payload
        )

        with observation_cm as observation:
            with self._push_observation_stack(observation):
                self._propagate_trace_attributes(prepared)
                yield observation

    @contextmanager
    def _observation_let_otel_handle_it(self, prepared: Any) -> Iterator[Any]:
        """Position B (OTel bridges): Let OTel context propagation handle nesting.

        We still create a Langfuse observation and push onto our stack (so
        nested @span inside this Position B function find their parent), but
        we don't set parent_observation_id — the active OTel span from the
        ADK is the real parent, and OTel handles the hierarchy.

        Note: This requires Langfuse to be configured with an OTel exporter
        for correct nesting in the Langfuse UI. In native SDK mode only, the
        observation may appear orphaned (same as before this fix, no crash).
        """
        trace_id = self.identity_manager.get_trace_id()
        session_id = (
            getattr(prepared, "session_id", None)
            or self.identity_manager.get_session_id()
        )
        user_id = (
            getattr(prepared, "user_id", None)
            or self.identity_manager.get_user_id()
        )
        tags = getattr(prepared, "tags", None)

        payload: Dict[str, Any] = {
            "name": prepared.name,
            "input": prepared.input_payload,
            "metadata": prepared.metadata,
            "level": prepared.level,
            "trace_id": trace_id,
            # NO parent_observation_id — OTel context handles nesting
        }
        if prepared.model:
            payload["model"] = prepared.model

        client_type = type(self.client)
        supported_kwargs = _supported_kwargs_from_callable(
            self.client.start_as_current_observation,
            _OBSERVATION_KWARG_SUPPORT_CACHE,
            client_type,
        )
        if supported_kwargs is not None:
            payload = {
                key: value for key, value in payload.items() if key in supported_kwargs
            }

        observation_cm = self.client.start_as_current_observation(
            as_type=prepared.as_type,
            **payload
        )

        with observation_cm as observation:
            with self._push_observation_stack(observation):
                self._propagate_trace_attributes(prepared)
                yield observation

    def _native_observation_context(self, observation: Any) -> Any:
        """Activate the created observation in the native Langfuse/OTel context when needed."""
        get_current_observation_id = getattr(self.client, "get_current_observation_id", None)
        if callable(get_current_observation_id):
            try:
                if get_current_observation_id() == getattr(observation, "id", None):
                    return nullcontext()
            except Exception:
                pass

        otel_span = getattr(observation, "_otel_span", None)
        if otel_span is None:
            return nullcontext()

        try:
            from opentelemetry import trace as otel_trace_api
        except ImportError:
            return nullcontext()

        return otel_trace_api.use_span(otel_span, end_on_exit=False)

    def update_observation(self, observation: Any, enriched_execution: Any) -> None:
        """Update observation with output and usage data.

        For Langfuse v3/v4, we use observation.update() method.
        For generations, usage_details contains token/cost info.
        """
        payload = enriched_execution.to_update_payload()

        # Extract usage info if present
        usage = payload.get("usage_details", {})

        # Build update kwargs
        update_kwargs: Dict[str, Any] = {
            "output": payload.get("output"),
        }

        if "model" in payload:
            update_kwargs["model"] = payload["model"]

        # For generations, add usage_details
        if usage:
            usage_details: Dict[str, Any] = {}
            for key in ("input", "output", "total", "unit", "input_cost", "output_cost", "total_cost"):
                if key in usage and usage.get(key) is not None:
                    usage_details[key] = usage[key]
            if usage_details:
                update_kwargs["usage_details"] = usage_details

        # Add metadata if present
        if payload.get("metadata"):
            update_kwargs["metadata"] = payload["metadata"]

        # Call the observation's update method
        try:
            observation.update(**update_kwargs)
        except Exception as exc:
            warnings.warn(
                f"Failed to update observation: {exc}",
                stacklevel=3,
            )

    def update_error(
        self,
        observation: Any,
        *,
        payload: Dict[str, Any],
    ) -> None:
        """Update observation with error information."""
        error_payload = dict(payload)

        # For errors, we still want to end the observation properly
        try:
            # Update with error status
            observation.update(
                output=error_payload.get("status_message", "Error"),
                level="ERROR",
                metadata=error_payload.get("metadata", {}),
            )
        except Exception as exc:
            warnings.warn(
                f"Failed to update observation with error: {exc}",
                stacklevel=3,
            )

    def score_trace(
        self,
        *,
        trace_id: Optional[str],
        name: str,
        value: float | int | str | bool,
        comment: Optional[str] = None,
    ) -> None:
        resolved_trace_id = trace_id or self.identity_manager.get_trace_id()
        if not resolved_trace_id:
            get_current_trace_id = getattr(self.client, "get_current_trace_id", None)
            if callable(get_current_trace_id):
                try:
                    resolved_trace_id = get_current_trace_id()
                except Exception:
                    resolved_trace_id = None

        if not resolved_trace_id:
            raise ValueError(
                "trace_id is required when no active trace context exists. "
                "Pass trace_id=... explicitly or call score() inside an observed context."
            )

        self.client.create_score(
            trace_id=resolved_trace_id,
            name=name,
            value=value,
            comment=comment,
        )
