from __future__ import annotations

from typing import Optional
from llm_observability.core.config import FrameworkConfig


def score(
    *,
    trace_id: Optional[str] = None,
    name: str,
    value: float | int | str | bool,
    comment: Optional[str] = None,
) -> None:

    FrameworkConfig.get_config().langfuse_adapter.score_trace(
        trace_id=trace_id,
        name=name,
        value=value,
        comment=comment,
    )
