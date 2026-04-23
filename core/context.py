from __future__ import annotations
import asyncio
import contextvars
import uuid
from contextlib import contextmanager
from typing import Any, Dict, Iterator, Optional
from llm_observability.core.types import IdentitySnapshot


class IdentityManager:
    """Manage request-scoped identity values using contextvars."""

    def __init__(self) -> None:
        self._session_id: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar(
            "lf_session_id",
            default=None,
        )
        self._user_id: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar(
            "lf_user_id",
            default=None,
        )
        self._level: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar(
            "lf_level",
            default=None,
        )
        self._trace_id: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar(
            "lf_trace_id",
            default=None,
        )
        self._conversation_id: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar(
            "lf_conversation_id",
            default=None,
        )

    def set_session_id(self, value: Optional[str]) -> contextvars.Token[Optional[str]]:
        return self._session_id.set(value)

    def reset_session_id(self, token: contextvars.Token[Optional[str]]) -> None:
        self._session_id.reset(token)

    def get_session_id(self) -> Optional[str]:
        return self._session_id.get()

    def set_user_id(self, value: Optional[str]) -> contextvars.Token[Optional[str]]:
        return self._user_id.set(value)

    def reset_user_id(self, token: contextvars.Token[Optional[str]]) -> None:
        self._user_id.reset(token)

    def get_user_id(self) -> Optional[str]:
        return self._user_id.get()

    def set_level(self, value: Optional[str]) -> None:
        self._level.set(value)

    def get_level(self) -> Optional[str]:
        return self._level.get()

    def set_trace_id(self, value: Optional[str]) -> None:
        self._trace_id.set(value)

    def get_trace_id(self) -> Optional[str]:
        return self._trace_id.get()

    def set_conversation_id(self, value: Optional[str]) -> None:
        self._conversation_id.set(value)

    def get_conversation_id(self) -> Optional[str]:
        return self._conversation_id.get()

    def start_conversation(self, conversation_id: Optional[str] = None) -> str:
        resolved = conversation_id or str(uuid.uuid4())
        self._conversation_id.set(resolved)
        self._session_id.set(resolved)
        return resolved

    def clear_conversation(self) -> None:
        self._conversation_id.set(None)
        self._session_id.set(None)

    def get_context_snapshot(self) -> Dict[str, Optional[str]]:
        snapshot = self.snapshot()
        return {
            "session_id": snapshot.session_id,
            "conversation_id": snapshot.conversation_id,
            "user_id": snapshot.user_id,
            "level": snapshot.level,
            "trace_id": snapshot.trace_id,
        }

    def snapshot(self) -> IdentitySnapshot:
        return IdentitySnapshot(
            session_id=self.get_session_id(),
            user_id=self.get_user_id(),
            level=self.get_level(),
            trace_id=self.get_trace_id(),
            conversation_id=self.get_conversation_id(),
        )

    @contextmanager
    def request_context(
        self,
        *,
        session_id: Optional[str] = None,
        conversation_id: Optional[str] = None,
        user_id: Optional[str] = None,
        level: Optional[str] = None,
        trace_id: Optional[str] = None,
    ) -> Iterator[None]:
        resolved_session_id = session_id if session_id is not None else conversation_id

        session_token = (
            self._session_id.set(resolved_session_id)
            if resolved_session_id is not None
            else None
        )
        conversation_token = (
            self._conversation_id.set(conversation_id)
            if conversation_id is not None
            else None
        )
        user_token = self._user_id.set(user_id) if user_id is not None else None
        level_token = self._level.set(level) if level is not None else None
        trace_token = self._trace_id.set(trace_id) if trace_id is not None else None

        try:
            yield
        finally:
            if session_token is not None:
                self._session_id.reset(session_token)
            if conversation_token is not None:
                self._conversation_id.reset(conversation_token)
            if user_token is not None:
                self._user_id.reset(user_token)
            if level_token is not None:
                self._level.reset(level_token)
            if trace_token is not None:
                self._trace_id.reset(trace_token)


_DEFAULT_IDENTITY_MANAGER = IdentityManager()


def get_identity_manager() -> IdentityManager:
    return _DEFAULT_IDENTITY_MANAGER


def set_session_id(value: Optional[str]) -> contextvars.Token[Optional[str]]:
    return _DEFAULT_IDENTITY_MANAGER.set_session_id(value)


def reset_session_id(token: contextvars.Token[Optional[str]]) -> None:
    _DEFAULT_IDENTITY_MANAGER.reset_session_id(token)


def get_session_id() -> Optional[str]:
    return _DEFAULT_IDENTITY_MANAGER.get_session_id()


def set_user_id(value: Optional[str]) -> contextvars.Token[Optional[str]]:
    return _DEFAULT_IDENTITY_MANAGER.set_user_id(value)


def reset_user_id(token: contextvars.Token[Optional[str]]) -> None:
    _DEFAULT_IDENTITY_MANAGER.reset_user_id(token)


def get_user_id() -> Optional[str]:
    return _DEFAULT_IDENTITY_MANAGER.get_user_id()


def set_level(value: Optional[str]) -> None:
    _DEFAULT_IDENTITY_MANAGER.set_level(value)


def get_level() -> Optional[str]:
    return _DEFAULT_IDENTITY_MANAGER.get_level()


def set_trace_id(value: Optional[str]) -> None:
    _DEFAULT_IDENTITY_MANAGER.set_trace_id(value)


def get_trace_id() -> Optional[str]:
    return _DEFAULT_IDENTITY_MANAGER.get_trace_id()


def set_conversation_id(value: Optional[str]) -> None:
    _DEFAULT_IDENTITY_MANAGER.set_conversation_id(value)


def get_conversation_id() -> Optional[str]:
    return _DEFAULT_IDENTITY_MANAGER.get_conversation_id()


def start_conversation(conversation_id: Optional[str] = None) -> str:
    return _DEFAULT_IDENTITY_MANAGER.start_conversation(conversation_id)


def clear_conversation() -> None:
    _DEFAULT_IDENTITY_MANAGER.clear_conversation()


def get_context_snapshot() -> Dict[str, Optional[str]]:
    return _DEFAULT_IDENTITY_MANAGER.get_context_snapshot()


@contextmanager
def request_context(
    *,
    session_id: Optional[str] = None,
    conversation_id: Optional[str] = None,
    user_id: Optional[str] = None,
    level: Optional[str] = None,
    trace_id: Optional[str] = None,
) -> Iterator[None]:
    with _DEFAULT_IDENTITY_MANAGER.request_context(
        session_id=session_id,
        conversation_id=conversation_id,
        user_id=user_id,
        level=level,
        trace_id=trace_id,
    ):
        yield


def traced_submit(executor: Any, fn: Any, *args: Any, **kwargs: Any) -> Any:
    """Submit *fn* to a :class:`concurrent.futures.Executor` with the current
    context variables copied so that trace parentage is preserved across
    thread boundaries.

    Returns the :class:`~concurrent.futures.Future` produced by the executor.
    """
    ctx = contextvars.copy_context()

    def _run() -> Any:
        return ctx.run(fn, *args, **kwargs)

    return executor.submit(_run)


def async_create_task(coro: Any, *, name: Optional[str] = None) -> asyncio.Task:
    """Create an asyncio task with the current context variables preserved.

    Use this instead of :func:`asyncio.create_task` when you need trace
    context (session_id, user_id, trace_id, observation stack, etc.) to
    propagate to the new task.

    ``asyncio.create_task()`` takes a snapshot of contextvars at the moment
    the task is created. If the task is created before your @trace or @span
    pushes context onto the stack, the task sees a stale (empty) snapshot.
    This wrapper captures the *current* context at creation time and runs
    the entire task inside it.

    Same pattern as :func:`traced_submit` for thread pools — explicit,
    developer-controlled context propagation.

    Args:
        coro: The coroutine to run in the new task.
        name: Optional task name (passed through to asyncio.create_task).

    Returns:
        The created :class:`~asyncio.Task`.
    """
    ctx = contextvars.copy_context()
    return asyncio.create_task(coro, context=ctx, name=name)
