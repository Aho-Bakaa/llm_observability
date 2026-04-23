from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Literal, Mapping, Optional, Sequence

from llm_observability.core.types import TokenUsage

ObservationType = Literal["trace", "span", "generation", "event"]
ObservationKind = ObservationType

FRAMEWORK_METADATA_KEY = "_llm_observability"

ObservationSource = Literal[
    "framework_decorator",
    "framework_context_manager",
    "native_sdk",
    "native_framework",
    "framework_fallback",
]

DataSource = Literal[
    "developer_override",
    "langfuse_native",
    "sdk_adapter",
    "framework_fallback",
]


@dataclass(frozen=True)
class ObservationSemantics:
    kind: Optional[str] = None
    attributes: Dict[str, Any] = field(default_factory=dict)

    def merged_with(self, other: "ObservationSemantics") -> "ObservationSemantics":
        merged_attributes = dict(self.attributes)
        merged_attributes.update(other.attributes)
        return ObservationSemantics(
            kind=other.kind if other.kind is not None else self.kind,
            attributes=merged_attributes,
        )

    @property
    def is_empty(self) -> bool:
        return self.kind is None and not self.attributes

    def to_metadata(self) -> Dict[str, Any]:
        if self.is_empty:
            return {}

        payload: Dict[str, Any] = {}
        if self.kind is not None:
            payload["semantic_kind"] = self.kind
        if self.attributes:
            payload["semantic_attributes"] = dict(self.attributes)
        return {FRAMEWORK_METADATA_KEY: payload}
@dataclass(frozen=True)
class NormalizedObservationUpdate:
    model: Optional[str] = None
    output: Any = None
    usage: Optional[TokenUsage] = None
    cost_details: Optional[Dict[str, float]] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    semantics: ObservationSemantics = field(default_factory=ObservationSemantics)
    source: DataSource = "developer_override"

    def merged_with(self, other: "NormalizedObservationUpdate") -> "NormalizedObservationUpdate":
        merged_costs: Optional[Dict[str, float]]
        if other.cost_details is not None:
            merged_costs = dict(other.cost_details)
        elif self.cost_details is not None:
            merged_costs = dict(self.cost_details)
        else:
            merged_costs = None

        merged_metadata = dict(self.metadata)
        merged_metadata.update(other.metadata)

        return NormalizedObservationUpdate(
            model=other.model if other.model is not None else self.model,
            output=other.output if other.output is not None else self.output,
            usage=other.usage if other.usage is not None else self.usage,
            cost_details=merged_costs,
            metadata=merged_metadata,
            semantics=self.semantics.merged_with(other.semantics),
            source=other.source,
        )

    @property
    def is_empty(self) -> bool:
        return (
            self.model is None
            and self.output is None
            and self.usage is None
            and self.cost_details is None
            and not self.metadata
            and self.semantics.is_empty
        )


@dataclass(frozen=True)
class NormalizedTraceUpdate:
    session_id: Optional[str] = None
    user_id: Optional[str] = None
    tags: tuple[str, ...] = ()
    metadata: Dict[str, Any] = field(default_factory=dict)
    name: Optional[str] = None
    public: Optional[bool] = None
    input_payload: Any = None
    output: Any = None
    source: DataSource = "developer_override"

    def merged_with(self, other: "NormalizedTraceUpdate") -> "NormalizedTraceUpdate":
        merged_metadata = dict(self.metadata)
        merged_metadata.update(other.metadata)

        merged_tags = list(self.tags)
        for tag in other.tags:
            if tag not in merged_tags:
                merged_tags.append(tag)

        return NormalizedTraceUpdate(
            session_id=other.session_id if other.session_id is not None else self.session_id,
            user_id=other.user_id if other.user_id is not None else self.user_id,
            tags=tuple(merged_tags),
            metadata=merged_metadata,
            name=other.name if other.name is not None else self.name,
            public=other.public if other.public is not None else self.public,
            input_payload=other.input_payload if other.input_payload is not None else self.input_payload,
            output=other.output if other.output is not None else self.output,
            source=other.source,
        )

    @property
    def is_empty(self) -> bool:
        return (
            self.session_id is None
            and self.user_id is None
            and not self.tags
            and not self.metadata
            and self.name is None
            and self.public is None
            and self.input_payload is None
            and self.output is None
        )


def normalize_cost_details(raw_cost_details: Optional[Mapping[str, Any]]) -> Optional[Dict[str, float]]:
    if not isinstance(raw_cost_details, Mapping):
        return None

    normalized: Dict[str, float] = {}
    for key, value in raw_cost_details.items():
        if isinstance(key, str) and isinstance(value, (int, float)) and not isinstance(value, bool):
            normalized[key] = float(value)

    return normalized or None


def normalize_tags(tags: Optional[Sequence[str]]) -> tuple[str, ...]:
    if not tags:
        return ()
    return tuple(dict.fromkeys(tag for tag in tags if isinstance(tag, str) and tag))


def normalize_semantics(
    *,
    kind: Optional[str] = None,
    attributes: Optional[Mapping[str, Any]] = None,
) -> ObservationSemantics:
    normalized_kind = kind.strip() if isinstance(kind, str) and kind.strip() else None
    normalized_attributes: Dict[str, Any] = {}
    if attributes:
        for key, value in attributes.items():
            if isinstance(key, str) and key:
                normalized_attributes[key] = value
    return ObservationSemantics(kind=normalized_kind, attributes=normalized_attributes)


def merge_framework_metadata(
    metadata: Optional[Mapping[str, Any]],
    *,
    semantics: Optional[ObservationSemantics] = None,
) -> Dict[str, Any]:
    merged = dict(metadata or {})
    if semantics is None or semantics.is_empty:
        return merged

    internal = {}
    existing_internal = merged.get(FRAMEWORK_METADATA_KEY)
    if isinstance(existing_internal, Mapping):
        internal.update(existing_internal)

    if semantics.kind is not None:
        internal["semantic_kind"] = semantics.kind

    if semantics.attributes:
        semantic_attributes = {}
        existing_attributes = internal.get("semantic_attributes")
        if isinstance(existing_attributes, Mapping):
            semantic_attributes.update(existing_attributes)
        semantic_attributes.update(semantics.attributes)
        internal["semantic_attributes"] = semantic_attributes

    if internal:
        merged[FRAMEWORK_METADATA_KEY] = internal
    return merged
