from __future__ import annotations

import warnings
from typing import Any, Dict, Mapping, Optional

from llm_observability.core.types import MetadataMode


class MetadataValidator:
    """Validate metadata fields before they are sent to Langfuse."""

    def __init__(self, schema: Optional[Mapping[str, type]] = None) -> None:
        self._schema = dict(schema or {})

    @property
    def schema(self) -> Dict[str, type]:
        return dict(self._schema)

    def validate(
        self,
        metadata: Optional[Mapping[str, Any]],
        mode: MetadataMode = "warn",
    ) -> Dict[str, Any]:
        if not metadata:
            return {}

        if mode == "passthrough":
            return dict(metadata)

        validated: Dict[str, Any] = {}
        for key, value in metadata.items():
            if key not in self._schema:
                message = f"Unexpected metadata key '{key}'. Allowed keys: {sorted(self._schema.keys())}"
                if mode == "error":
                    raise ValueError(message)
                warnings.warn(message, stacklevel=2)
                continue

            expected_type = self._schema[key]
            if value is not None and not isinstance(value, expected_type):
                message = (
                    f"Invalid metadata type for '{key}': expected {expected_type.__name__}, "
                    f"got {type(value).__name__}"
                )
                if mode == "error":
                    raise TypeError(message)
                warnings.warn(message, stacklevel=2)
                continue

            validated[key] = value

        return validated


def validate_metadata(
    metadata: Optional[Mapping[str, Any]],
    schema: Mapping[str, type],
    mode: MetadataMode,
) -> Dict[str, Any]:
    return MetadataValidator(schema).validate(metadata, mode)
