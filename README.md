# LLM Observability Framework

A comprehensive Python observability and tracing framework built as an abstraction layer over [Langfuse](https://langfuse.com/). This framework provides decorators, context managers, and utilities to automatically trace, monitor, and score LLM (Large Language Model) calls and application flows.

## Table of Contents

- [Features](#features)
- [Quick Start](#quick-start)
- [Architecture](#architecture)
- [Core Concepts](#core-concepts)
- [API Reference](#api-reference)
- [Integrations](#integrations)
- [Testing](#testing)
- [Configuration](#configuration)
- [Advanced Usage](#advanced-usage)

---

## Features

- **Automatic LLM Tracing**: Decorate any function with `@observe` to automatically trace LLM calls
- **Multi-Provider Support**: Works with OpenAI, Anthropic, Gemini, and other LLM providers
- **Cost Tracking**: Automatic token usage extraction and cost calculation
- **Metadata Management**: Schema-based metadata validation and enrichment
- **Streaming Support**: First-class support for streaming and async streaming LLM responses
- **Request Context Management**: Bind HTTP headers to tracing context via ASGI middleware
- **Testing Utilities**: In-memory recorder for unit testing without external dependencies
- **OpenTelemetry Integration**: Native span attribute propagation and OTel compatibility
- **Framework Bridge**: First-class integration with AI agent frameworks (OpenAI Agents, CrewAI, Google ADK, LangGraph) via OpenInference instrumentors

---

## Quick Start

### Installation

Ensure you have the required dependencies:

```bash
pip install langfuse
```

### Basic Setup

```python
from llm_observability import configure, observe

# Initialize the framework
configure(
    public_key="pk-lf-...",
    secret_key="sk-lf-...",
    host="https://cloud.langfuse.com",  # or your self-hosted instance
    environment="production",
    default_model="gpt-4",
)

# Decorate any LLM call
@observe(as_type="generation")
def generate_response(prompt: str):
    # Your LLM call here
    response = openai.chat.completions.create(
        model="gpt-4",
        messages=[{"role": "user", "content": prompt}]
    )
    return response.choices[0].message.content

# Use it
result = generate_response("Hello, world!")
```

### Using as a Span

```python
from llm_observability import trace

@trace
def my_business_logic(user_input: str):
    # This is automatically traced
    result = process_input(user_input)
    return result
```

### Inline Span Context

```python
from llm_observability import span

def my_function():
    with span(name="expensive_operation"):
        # Code here is traced
        do_something()
```

### Framework Bridge (AI Agent Framework Integration)

```python
from llm_observability import get_framework_integration

# Integrate with OpenAI Agents SDK
bridge = get_framework_integration("openai_agents")
bridge.setup()

# Or with LangGraph
bridge = get_framework_integration("langgraph")
callback_handler = bridge.runtime()

# Or with CrewAI
get_framework_integration("crewai").setup()

# Or with Google ADK
get_framework_integration("google_adk").setup()
```

---

## Architecture

The framework is organized into four main layers:

```
┌─────────────────────────────────────────────────────────┐
│                      API Layer                          │
│  @observe, @trace, span(), score(), update_*, flush()  │
└─────────────────────────────────────────────────────────┘
                           │
┌─────────────────────────────────────────────────────────┐
│                   Engine Layer                          │
│  LangfuseAdapter, TraceEnricher, Data Resolution       │
└─────────────────────────────────────────────────────────┘
                           │
┌─────────────────────────────────────────────────────────┐
│                   Core Layer                            │
│  Config, Context, Contracts, Metadata, SpanState       │
└─────────────────────────────────────────────────────────┘
                           │
┌─────────────────────────────────────────────────────────┐
│                Integration Layer                        │
│  ASGI Middleware, Langfuse Patches, Framework Bridge,  │
│  ResponseProcessor                                      │
└─────────────────────────────────────────────────────────┘
```

### Layer Responsibilities

| Layer | Components | Purpose |
|-------|-----------|---------|
| **API** | `decorators.py`, `scores.py`, `updates.py`, `flush.py` | Public-facing interface |
| **Engine** | `adapter.py`, `enricher.py`, `data_resolution.py` | Core processing logic |
| **Core** | `config.py`, `context.py`, `contracts.py`, `metadata.py`, `span_state.py`, `types.py` | Data types and configuration |
| **Integration** | `asgi.py`, `langfuse_patches.py`, `framework_bridge.py`, `tokens.py`, `mock_client.py` | External system bindings |

---

## Core Concepts

### Observations vs Traces

- **Trace**: Represents a complete operation (e.g., a user request, a workflow)
- **Observation**: Represents a sub-operation within a trace (e.g., an LLM call, a database query)

Traces can contain nested observations, forming a hierarchical execution tree.

### Data Flow

1. **Configuration**: `configure()` creates the framework singleton
2. **Decoration**: `@observe` or `@trace` wraps a function
3. **Preparation**: `TraceEnricher.prepare_observation()` resolves metadata
4. **Context Entry**: `LangfuseAdapter.observation_context()` starts observation
5. **Execution**: Function runs with `SpanState` tracking
6. **Enrichment**: Response processed for tokens, cost, output
7. **Update**: Observation updated with enriched payload
8. **Exit**: Context manager finalizes the trace
9. **Flush**: Data sent to Langfuse (automatic or manual)

### Context Variables

The framework uses Python's `contextvars` for request-scoped identity:

- `session_id`: User session identifier
- `user_id`: User identifier
- `level`: Log/tracing level
- `trace_id`: Current trace ID
- `conversation_id`: Conversation/thread ID

---

## Configuration

### Basic Configuration

```python
from llm_observability import configure

configure(
    public_key="pk-lf-...",           
    secret_key="sk-lf-...",           
    host="https://cloud.langfuse.com,
    environment="production",
    default_model="gpt-4",            
)
```

### Environment Variables

The framework supports these environment variables as fallbacks:

- `LANGFUSE_PUBLIC_KEY`
- `LANGFUSE_SECRET_KEY`
- `LANGFUSE_BASE_URL` or `LANGFUSE_HOST`
- `ENVIRONMENT`

### Testing Mode

```python
configure(mode="testing")
```

This swaps the real Langfuse client for an `InMemoryRecorder`, perfect for unit tests.

### Metadata Validation

```python
configure(
    # ... other config
    metadata_schema={
        "project_id": str,
        "version": str,
        "priority": int,
    },
    metadata_validation_mode="warn",  # "error", "warn", or "passthrough"
)
```

---

## API Reference

### Decorators

#### `@observe`

Primary decorator for LLM generation calls.

```python
from llm_observability import observe

@observe(
    as_type="generation",  # or "span"
    name="custom_name",    # override auto-generated name
    model="gpt-4",         # explicit model name
    metadata={"key": "value"},
    tags=["tag1", "tag2"],
    session_id="sess_123",
    user_id="user_456",
)
def my_llm_call(prompt: str):
    return llm.generate(prompt)
```

#### `@trace`

Decorator for general function tracing.

```python
from llm_observability import trace

@trace(
    name="workflow_step",
    metadata={"step": 1},
    tags=["workflow"],
)
def business_logic(input_data):
    return process(input_data)
```

#### `span()`

Context manager for inline code block tracing.

```python
from llm_observability import span

def my_function():
    with span(
        name="database_query",
        metadata={"table": "users"},
    ) as span_ctx:
        result = query_database()
        # Optional: update span metadata
        span_ctx.set_metadata({"rows": len(result)})
    return result
```

### Scoring

Score traces by name and value.

```python
from llm_observability import score

# Score the current trace
score(name="accuracy", value=0.95, comment="High accuracy response")
score(name="relevance", value=0.8)
```

### Updates

Update observations and traces from within decorated code.

```python
from llm_observability import (
    update_current_observation,
    update_current_trace,
    set_current_usage,
    set_current_model,
    set_current_cost_details,
    set_current_semantics,
)

@observe
def my_function():
    # Update observation metadata
    update_current_observation(
        metadata={"custom_key": "custom_value"},
    )

    # Update trace metadata
    update_current_trace(
        tags=["important", "high_priority"],
        name="custom_trace_name",
    )

    # Set usage manually
    set_current_usage(input_tokens=100, output_tokens=50)

    # Set model manually
    set_current_model("gpt-4-turbo")

    return result
```

### Flush

Force-send buffered traces to Langfuse.

```python
from llm_observability import flush

# Ensure all traces are sent
flush()
```

---

## Integrations

### ASGI Middleware

Bind HTTP headers to request context for web applications.

```python
from llm_observability.integrations.asgi import ASGIMiddleware

# Wrap your ASGI app (e.g., FastAPI, Starlette)
app = FastAPI()
app = ASGIMiddleware(app)

# Now requests automatically extract:
# - x-session-id -> session_id
# - x-user-id -> user_id
# - x-log-level -> level
```

### Framework Bridge (AI Agent Frameworks)

Integrate with popular AI agent frameworks using OpenInference instrumentors.

```python
from llm_observability import get_framework_integration

# OpenAI Agents SDK
bridge = get_framework_integration("openai_agents")
bridge.setup()

# LangGraph
bridge = get_framework_integration("langgraph")
callback_handler = bridge.runtime()

# CrewAI
get_framework_integration("crewai").setup()

# Google ADK
get_framework_integration("google_adk").setup()
```

**Supported Frameworks:**

| Framework | Setup Method | Runtime | Description |
|-----------|-------------|---------|-------------|
| `openai_agents` | `bridge.setup()` | N/A | Uses `openinference-instrumentation-openai-agents` |
| `crewai` | `bridge.setup()` | N/A | Uses `openinference-instrumentation-crewai` |
| `google_adk` | `bridge.setup()` | N/A | Uses `openinference-instrumentation-google-adk` |
| `langgraph` | N/A | `bridge.runtime()` | Returns `langfuse.langchain.CallbackHandler` |

### Langfuse Patches

Apply runtime patches for improved compatibility.

```python
from llm_observability.integrations.langfuse_patches import (
    apply_langfuse_openai_model_naming_patch,
)

# Patch Langfuse's OpenAI wrapper for better model naming
apply_langfuse_openai_model_naming_patch()
```

**Note:** The OpenAI Agents SDK patch is no longer applied automatically during `configure()`. Use the Framework Bridge instead for proper OpenAI Agents integration.

---

## Testing

Use the in-memory recorder for unit tests.

```python
import pytest
from llm_observability import configure, observe
from llm_observability.testing.mock_client import InMemoryRecorder

@pytest.fixture(autouse=True)
def setup_testing():
    configure(mode="testing")
    yield
    # Cleanup if needed

def test_llm_call():
    @observe
    def my_func():
        return "test result"

    result = my_func()

    # Access the recorder
    from llm_observability.core.config import FrameworkConfig
    recorder = FrameworkConfig.get_instance().langfuse_client

    traces = recorder.get_recorded_traces()
    assert len(traces) == 1
    assert traces[0].output == "test result"
```

---

## Advanced Usage

### Streaming Support

The framework handles streaming generators automatically.

```python
@observe(as_type="generation")
def streaming_llm(prompt: str):
    response = openai.chat.completions.create(
        model="gpt-4",
        messages=[{"role": "user", "content": prompt}],
        stream=True,
    )
    for chunk in response:
        if chunk.choices[0].delta.content:
            yield chunk.choices[0].delta.content
```

### Async Support

```python
@observe(as_type="generation")
async def async_llm(prompt: str):
    response = await openai_async.chat.completions.create(
        model="gpt-4",
        messages=[{"role": "user", "content": prompt}]
    )
    return response.choices[0].message.content
```

### Request Context Management

```python
from llm_observability.core.context import IdentityManager

identity_manager = IdentityManager()

with identity_manager.request_context(
    session_id="sess_123",
    user_id="user_456",
    level="info",
):
    # All observations in this context use these values
    result = my_decorated_function()
```

### Conversation Management

```python
from llm_observability import trace

@trace
def chat_turn(user_message: str):
    conversation_id = start_conversation(user_message)
    # ... process message
    return response

# Or manually
from llm_observability.core.context import get_identity_manager

identity = get_identity_manager()
identity.start_conversation("user_input")
# ... later
identity.clear_conversation()
```

---

## Data Types

### TokenUsage

```python
from llm_observability.core.types import TokenUsage

usage = TokenUsage(
    input_tokens=100,
    output_tokens=50,
)
print(usage.total_tokens)  # 150
```

### CostBreakdown

```python
from llm_observability.core.types import CostBreakdown, PricingRate

rate = PricingRate(input_per_million=10.0, output_per_million=30.0)
cost = CostBreakdown.from_usage(
    usage=TokenUsage(input_tokens=1000, output_tokens=500),
    rate=rate,
)
print(cost.input_cost)   # 0.01
print(cost.output_cost)  # 0.015
print(cost.total_cost)   # 0.025
```

---

## Module Structure

```
llm_observability/
├── __init__.py                 # Main package exports
├── api/
│   ├── __init__.py             # API re-exports
│   ├── decorators.py           # @observe, @trace, span()
│   ├── flush.py                # flush()
│   ├── scores.py               # score()
│   └── updates.py              # update_current_* functions
├── core/
│   ├── config.py               # FrameworkConfig singleton
│   ├── context.py              # IdentityManager
│   ├── contracts.py            # Data contracts
│   ├── metadata.py             # MetadataValidator
│   ├── span_state.py           # SpanState
│   └── types.py                # Primitive dataclasses
├── engine/
│   ├── adapter.py              # LangfuseAdapter
│   ├── data_resolution.py      # Resolution chain
│   └── enricher.py             # TraceEnricher
├── integrations/
│   ├── __init__.py             # Integration re-exports
│   ├── asgi.py                 # ASGI middleware
│   ├── langfuse_patches.py     # Runtime patches
│   ├── framework_bridge.py     # ADK integrations
│   └── providers/              # (reserved for future use)
├── pricing/
│   └── tokens.py               # ResponseProcessor
└── testing/
    └── mock_client.py          # InMemoryRecorder
```

---

