from __future__ import annotations

from typing import Any


def flush() -> None:
    """Force the Langfuse client to send all buffered traces immediately.

    Useful for testing and graceful shutdown scenarios beyond the automatic
    ``atexit`` handler registered by ``configure()``.
    """
    from llm_observability.core.config import FrameworkConfig

    client: Any = FrameworkConfig.get_config().client
    if hasattr(client, "flush") and callable(client.flush):
        client.flush()
