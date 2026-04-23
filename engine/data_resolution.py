from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

from llm_observability.core.contracts import (
    DataSource,
    merge_framework_metadata,
    normalize_cost_details,
)
from llm_observability.core.types import TokenUsage


@dataclass(frozen=True)
class UsageResolution:
    usage: Optional[TokenUsage]
    source: Optional[DataSource]


@dataclass(frozen=True)
class ResolvedObservationData:
    model: str
    output: str
    usage: Optional[TokenUsage]
    usage_source: Optional[DataSource]
    include_usage_details: bool
    cost_details: Optional[Dict[str, float]]
    metadata: Dict[str, Any]


def resolve_model(
    *,
    prepared: Any,
    span_state: Optional[Any],
) -> str:
    if span_state is not None and span_state.model is not None:
        return span_state.model
    return prepared.model


def resolve_usage(
    *,
    prepared: Any,
    span_state: Optional[Any],
    provider_usage: Optional[TokenUsage] = None,
    provider_source: DataSource = "sdk_adapter",
) -> UsageResolution:
    if span_state is not None and span_state.usage is not None:
        return UsageResolution(span_state.usage, "developer_override")

    if prepared.explicit_usage is not None:
        return UsageResolution(prepared.explicit_usage, "developer_override")

    if provider_usage is not None and provider_usage.total_tokens > 0:
        return UsageResolution(provider_usage, provider_source)

    return UsageResolution(None, None)


def resolve_cost_details(
    *,
    prepared: Any,
    span_state: Optional[Any],
) -> Optional[Dict[str, float]]:
    if span_state is not None and span_state.cost_details is not None:
        normalized = normalize_cost_details(span_state.cost_details)
        return dict(normalized) if normalized is not None else None

    if prepared.explicit_cost_details is not None:
        return dict(prepared.explicit_cost_details)

    return None


def resolve_metadata(
    *,
    prepared: Any,
    span_state: Optional[Any],
) -> Dict[str, Any]:
    metadata = dict(prepared.metadata)
    if span_state is not None:
        metadata.update(span_state.metadata_updates)
        metadata = merge_framework_metadata(
            metadata,
            semantics=getattr(span_state, "semantics", None),
        )
    return metadata


def resolve_output(
    *,
    prepared: Any,
    span_state: Optional[Any],
    default_output: str,
) -> str:
    resolved_output = default_output if prepared.capture_output else ""
    if span_state is not None and span_state.output is not None:
        resolved_output = span_state.output
    return resolved_output


def should_include_usage_details(
    *,
    prepared: Any,
    usage: Optional[TokenUsage],
    usage_source: Optional[DataSource],
) -> bool:
    if usage is None:
        return False

    if usage_source == "developer_override":
        return True

    return prepared.as_type == "generation"


def resolve_observation_data(
    *,
    prepared: Any,
    span_state: Optional[Any],
    default_output: str,
    provider_usage: Optional[TokenUsage] = None,
    provider_source: DataSource = "sdk_adapter",
) -> ResolvedObservationData:
    resolved_model = resolve_model(prepared=prepared, span_state=span_state)
    usage_resolution = resolve_usage(
        prepared=prepared,
        span_state=span_state,
        provider_usage=provider_usage,
        provider_source=provider_source,
    )
    return ResolvedObservationData(
        model=resolved_model,
        output=resolve_output(
            prepared=prepared,
            span_state=span_state,
            default_output=default_output,
        ),
        usage=usage_resolution.usage,
        usage_source=usage_resolution.source,
        include_usage_details=should_include_usage_details(
            prepared=prepared,
            usage=usage_resolution.usage,
            usage_source=usage_resolution.source,
        ),
        cost_details=resolve_cost_details(prepared=prepared, span_state=span_state),
        metadata=resolve_metadata(prepared=prepared, span_state=span_state),
    )
