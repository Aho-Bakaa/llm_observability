from __future__ import annotations
import warnings
from typing import Any, Dict, List, Optional, Sequence


class InMemoryRecorder:
    """A fake Langfuse client that records all interactions in memory.

    Used when ``configure(mode="testing")`` is passed to allow test suites
    to assert on trace data without a real Langfuse backend.
    """

    def __init__(self) -> None:
        self.observations: List[Dict[str, Any]] = []
        self.trace_updates: List[Dict[str, Any]] = []
        self.scores: List[Dict[str, Any]] = []
        self._observation_counter = 0

    def start_as_current_observation(self, **kwargs: Any) -> "_FakeObservationContext":
        self._observation_counter += 1
        observation = _FakeObservation(
            trace_id=f"test-trace-{self._observation_counter}",
            observation_id=f"test-obs-{self._observation_counter}",
            recorder=self,
        )
        self.observations.append({
            "start_kwargs": dict(kwargs),
            "updates": observation._updates,
            "trace_id": observation.trace_id,
            "observation_id": observation.id,
        })
        return _FakeObservationContext(observation)

    def update_current_trace(self, **kwargs: Any) -> None:
        self.trace_updates.append(dict(kwargs))

    def create_score(self, **kwargs: Any) -> None:
        self.scores.append(dict(kwargs))

    def flush(self) -> None:
        pass  # no-op for testing


class _FakeObservation:
    def __init__(self, trace_id: str, observation_id: str, recorder: InMemoryRecorder) -> None:
        self.trace_id = trace_id
        self.id = observation_id
        self._recorder = recorder
        self._updates: List[Dict[str, Any]] = []

    def update(self, **payload: Any) -> None:
        self._updates.append(dict(payload))


class _FakeObservationContext:
    def __init__(self, observation: _FakeObservation) -> None:
        self.observation = observation

    def __enter__(self) -> _FakeObservation:
        return self.observation

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool:
        return False


def get_recorded_traces() -> List[Dict[str, Any]]:
    """Return the list of recorded trace data when the library is configured
    in testing mode.

    Raises ``RuntimeError`` if the library is not in testing mode.
    """
    from llm_observability.core.config import FrameworkConfig

    config = FrameworkConfig.get_config()
    client = config.client

    if not isinstance(client, InMemoryRecorder):
        raise RuntimeError(
            "get_recorded_traces() is only available when configured with "
            "mode='testing'. Current client is not an InMemoryRecorder."
        )

    return list(client.observations)
