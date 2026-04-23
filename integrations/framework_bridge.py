from __future__ import annotations
import contextvars
import functools
import importlib
import weakref
from dataclasses import dataclass, field
from typing import Any, Callable, Literal, Optional

FrameworkName = Literal["openai_agents", "langgraph", "crewai", "google_adk"]

# ---------------------------------------------------------------------------
# LangGraph-specific module-level state (concurrent-safe via contextvars)
# ---------------------------------------------------------------------------

_langgraph_run_id_stack: contextvars.ContextVar[tuple[str, ...]] = (
    contextvars.ContextVar("lf_langgraph_run_id_stack", default=())
)
_langgraph_handler_var: contextvars.ContextVar[Optional[Any]] = (
    contextvars.ContextVar("lf_langgraph_handler", default=None)
)


def _extract_obs_id_from_handler(handler: Any, run_id: Any) -> str | None:
    """Extract Langfuse observation UUID from a CallbackHandler's internal state.

    Only returns Langfuse-format UUIDs — never OTel span IDs.
    Returns None if the observation ID cannot be resolved.
    """
    runs = getattr(handler, "_runs", {})
    if not runs:
        return None

    run_data = runs.get(run_id)
    if run_data is None:
        return None

    # Try multiple possible attribute names across SDK versions
    for attr in ("id", "observation_id", "observation", "span_id"):
        val = getattr(run_data, attr, None)
        if val is not None:
            return str(val)

    return None


def _apply_langgraph_callback_patch() -> bool:
    """Monkey-patch Langfuse's CallbackHandler to track run IDs on a contextvar stack.

    This fixes the root cause of LangGraph Position B orphan spans by ensuring
    every chain start pushes its run_id onto a per-task stack that our adapter
    can read to resolve the correct parent observation ID.

    Idempotent — safe to call multiple times.
    """
    try:
        from langfuse.langchain import CallbackHandler  # noqa: F401
    except ImportError:
        return False

    if getattr(CallbackHandler, "_llm_observability_patched", False):
        return True

    original_start = CallbackHandler.on_chain_start
    original_end = CallbackHandler.on_chain_end

    @functools.wraps(original_start)
    def patched_start(
        self,
        serialized: Any,
        inputs: Any,
        *,
        run_id: Any = None,
        parent_run_id: Any = None,
        **kwargs: Any,
    ) -> None:
        original_start(
            self,
            serialized,
            inputs,
            run_id=run_id,
            parent_run_id=parent_run_id,
            **kwargs,
        )
        if run_id is None:
            return
        current = _langgraph_run_id_stack.get()
        _langgraph_run_id_stack.set((*current, run_id))

    @functools.wraps(original_end)
    def patched_end(
        self,
        outputs: Any,
        *,
        run_id: Any = None,
        **kwargs: Any,
    ) -> None:
        try:
            original_end(self, outputs, run_id=run_id, **kwargs)
        finally:
            current = _langgraph_run_id_stack.get()
            if current and current[-1] == run_id:
                _langgraph_run_id_stack.set(current[:-1])

    CallbackHandler.on_chain_start = patched_start
    CallbackHandler.on_chain_end = patched_end
    CallbackHandler._llm_observability_patched = True
    return True


# ---------------------------------------------------------------------------
# Framework Bridge
# ---------------------------------------------------------------------------

_registered_bridges: list[FrameworkBridge] = []


def _register_bridge(bridge: "FrameworkBridge") -> None:
    if bridge not in _registered_bridges:
        _registered_bridges.append(bridge)


def _is_genai_span(attrs: dict) -> bool:
    """Does this OTel span belong to a genai/ADK execution scope?"""
    return any(
        key.startswith("gen_ai.") or key.startswith("openinference.")
        for key in attrs
    )


def _get_current_otel_span() -> Any | None:
    """Return the currently active OTel span, or None if OTel isn't configured."""
    try:
        from opentelemetry import trace as otel_trace

        span = otel_trace.get_current_span()
        if span and span.is_recording():
            return span
    except Exception:
        pass
    return None


def _is_otel_configured() -> bool:
    """Check if OpenTelemetry has been configured with a real TracerProvider."""
    try:
        from opentelemetry import trace as otel_trace

        provider = otel_trace.get_tracer_provider()
        provider_type = type(provider).__name__
        return provider_type not in ("ProxyTracerProvider", "NoOpTracerProvider")
    except Exception:
        return False


def get_active_bridge() -> Optional["FrameworkBridge"]:
    """Return the bridge whose ADK context is currently active.

    Priority order:
    1. If an OTel genai span is active, return any registered OTel bridge.
       All OTel bridges use the same parent resolution (OTel span context).
    2. If LangGraph has active runs, return the LangGraph bridge.
    3. Otherwise, no ADK context is active.
    """
    # Priority 1: OTel genai span active
    otel_span = _get_current_otel_span()
    if otel_span is not None:
        attrs = dict(otel_span.attributes or {})
        if _is_genai_span(attrs):
            for bridge in _registered_bridges:
                if bridge.bridge_type == "otel":
                    return bridge

    # Priority 2: LangGraph (callback-based)
    for bridge in _registered_bridges:
        if bridge.framework == "langgraph":
            if bridge.is_inside():
                return bridge

    return None


@dataclass
class FrameworkBridge:
    """Bridge to an external AI agent framework.

    Each bridge knows how to:
    - Set up instrumentation (``setup()``)
    - Provide a runtime component (``runtime()``)
    - Detect if execution is currently inside that ADK (``is_inside()``)
    - Resolve the parent observation ID from the ADK's own context
      (``get_native_parent_id()``)
    """

    framework: FrameworkName
    bridge_type: Literal["otel", "langfuse"] = "otel"
    _setup_fn: Optional[Callable[[], None]] = None
    _runtime_fn: Optional[Callable[[], Any]] = None
    _is_active_fn: Optional[Callable[[], bool]] = None
    _get_parent_fn: Optional[Callable[[], str | None]] = None
    _is_setup: bool = field(default=False, init=False, repr=False)

    def setup(self) -> None:
        """Initialize the framework's instrumentation for this ADK."""
        if self._is_setup:
            return
        if self._setup_fn is not None:
            self._setup_fn()
        self._is_setup = True

    def runtime(self) -> Any | None:
        """Return the runtime component for this ADK (e.g., CallbackHandler)."""
        if self._runtime_fn is None:
            return None
        return self._runtime_fn()

    def is_inside(self) -> bool:
        """Are we currently executing inside this ADK's managed context?"""
        if not self._is_setup and self._is_active_fn is None:
            return False
        if self._is_active_fn is None:
            return False
        try:
            return self._is_active_fn()
        except Exception:
            return False

    def get_native_parent_id(self) -> str | None:
        """Return the parent observation ID from this ADK's own context.

        For OTel bridges: returns the OTel span context span_id.
        For LangGraph: returns the Langfuse observation UUID.
        Returns None if no parent can be resolved.
        """
        if self._get_parent_fn is None:
            return None
        try:
            return self._get_parent_fn()
        except Exception:
            return None


# ---------------------------------------------------------------------------
# Bridge builders
# ---------------------------------------------------------------------------


def _load_instrumentor(module_name: str, framework: FrameworkName, package_name: str) -> Any:
    try:
        module = importlib.import_module(module_name)
    except Exception as exc:
        raise ImportError(
            f"{framework} integration requires '{package_name}'. "
            f"Install it and retry."
        ) from exc

    candidates = [
        getattr(module, name)
        for name in dir(module)
        if name.endswith("Instrumentor") and name != "BaseInstrumentor"
    ]
    if len(candidates) != 1:
        raise ImportError(
            f"{framework} integration could not find a usable instrumentor in "
            f"'{package_name}'."
        )
    return candidates[0]()


def _build_openai_agents_bridge(**kwargs: Any) -> FrameworkBridge:
    def _setup() -> None:
        instrumentor = _load_instrumentor(
            "openinference.instrumentation.openai_agents",
            "openai_agents",
            "openinference-instrumentation-openai-agents",
        )
        instrumentor.instrument(**kwargs)

    def _is_active() -> bool:
        span = _get_current_otel_span()
        if span is None:
            return False
        attrs = dict(span.attributes or {})
        return _is_genai_span(attrs)

    def _get_parent() -> str | None:
        span = _get_current_otel_span()
        if span is None:
            return None
        ctx = span.get_span_context()
        if ctx and ctx.is_valid:
            return ctx.span_id
        return None

    bridge = FrameworkBridge(
        framework="openai_agents",
        bridge_type="otel",
        _setup_fn=_setup,
        _is_active_fn=_is_active,
        _get_parent_fn=_get_parent,
    )
    _register_bridge(bridge)
    return bridge


def _build_crewai_bridge(**kwargs: Any) -> FrameworkBridge:
    def _setup() -> None:
        instrumentor = _load_instrumentor(
            "openinference.instrumentation.crewai",
            "crewai",
            "openinference-instrumentation-crewai",
        )
        instrumentor.instrument(**kwargs)

    def _is_active() -> bool:
        span = _get_current_otel_span()
        if span is None:
            return False
        attrs = dict(span.attributes or {})
        return _is_genai_span(attrs)

    def _get_parent() -> str | None:
        span = _get_current_otel_span()
        if span is None:
            return None
        ctx = span.get_span_context()
        if ctx and ctx.is_valid:
            return ctx.span_id
        return None

    bridge = FrameworkBridge(
        framework="crewai",
        bridge_type="otel",
        _setup_fn=_setup,
        _is_active_fn=_is_active,
        _get_parent_fn=_get_parent,
    )
    _register_bridge(bridge)
    return bridge


def _build_google_adk_bridge(**kwargs: Any) -> FrameworkBridge:
    def _setup() -> None:
        instrumentor = _load_instrumentor(
            "openinference.instrumentation.google_adk",
            "google_adk",
            "openinference-instrumentation-google-adk",
        )
        instrumentor.instrument(**kwargs)

    def _is_active() -> bool:
        span = _get_current_otel_span()
        if span is None:
            return False
        attrs = dict(span.attributes or {})
        return _is_genai_span(attrs)

    def _get_parent() -> str | None:
        span = _get_current_otel_span()
        if span is None:
            return None
        ctx = span.get_span_context()
        if ctx and ctx.is_valid:
            return ctx.span_id
        return None

    bridge = FrameworkBridge(
        framework="google_adk",
        bridge_type="otel",
        _setup_fn=_setup,
        _is_active_fn=_is_active,
        _get_parent_fn=_get_parent,
    )
    _register_bridge(bridge)
    return bridge


def _build_langgraph_bridge(**kwargs: Any) -> FrameworkBridge:
    _apply_langgraph_callback_patch()

    def _runtime() -> Any:
        try:
            from langfuse.langchain import CallbackHandler
        except Exception as exc:
            raise ImportError(
                "langgraph integration requires Langfuse LangChain support. "
                "Install 'langfuse' with the langchain integration available and retry."
            ) from exc

        handler = CallbackHandler(**kwargs)
        _langgraph_handler_var.set(handler)
        return handler

    def _is_active() -> bool:
        return len(_langgraph_run_id_stack.get()) > 0

    def _get_parent() -> str | None:
        run_id_stack = _langgraph_run_id_stack.get()
        if not run_id_stack:
            return None

        current_run_id = run_id_stack[-1]
        handler = _langgraph_handler_var.get()
        if handler is None:
            return None

        return _extract_obs_id_from_handler(handler, current_run_id)

    bridge = FrameworkBridge(
        framework="langgraph",
        bridge_type="langfuse",
        _runtime_fn=_runtime,
        _is_active_fn=_is_active,
        _get_parent_fn=_get_parent,
    )
    _register_bridge(bridge)
    return bridge


def get_framework_integration(framework: FrameworkName, **kwargs: Any) -> FrameworkBridge:
    """Create and register a bridge for the given framework."""
    if framework == "openai_agents":
        return _build_openai_agents_bridge(**kwargs)
    if framework == "crewai":
        return _build_crewai_bridge(**kwargs)
    if framework == "google_adk":
        return _build_google_adk_bridge(**kwargs)
    if framework == "langgraph":
        return _build_langgraph_bridge(**kwargs)

    raise ImportError(
        f"Unknown framework '{framework}'. "
        f"Supported: openai_agents, crewai, google_adk, langgraph"
    )
