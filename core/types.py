from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional

MetadataMode = Literal["error", "warn", "passthrough"]


@dataclass(frozen=True)
class TokenUsage:
    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


@dataclass(frozen=True)
class PricingRate:
    input_per_million: float
    output_per_million: float


@dataclass(frozen=True)
class CostBreakdown:
    input_cost: float = 0.0
    output_cost: float = 0.0

    @property
    def total_cost(self) -> float:
        return self.input_cost + self.output_cost


@dataclass(frozen=True)
class IdentitySnapshot:
    session_id: Optional[str] = None
    user_id: Optional[str] = None
    level: Optional[str] = None
    trace_id: Optional[str] = None
    conversation_id: Optional[str] = None
