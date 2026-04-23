from __future__ import annotations

import atexit
import os
from types import MappingProxyType
from typing import Any, Callable, ClassVar, Mapping, Optional, Sequence

from llm_observability.engine.adapter import LangfuseAdapter
from llm_observability.core.context import get_identity_manager
from llm_observability.engine.enricher import TraceEnricher
from llm_observability.core.metadata import MetadataValidator
from llm_observability.integrations.langfuse_patches import (
    apply_langfuse_openai_model_naming_patch,
)
from llm_observability.pricing.tokens import ResponseProcessor

_VALID_METADATA_MODES = {"error", "warn", "passthrough"}
_VALID_CLIENT_PROTOCOLS = {"openai_compatible"}


class FrameworkConfig:
    """Singleton configuration and component registry for the framework."""

    _instance: ClassVar[Optional["FrameworkConfig"]] = None

    def __init__(
        self,
        *,
        public_key: str,
        secret_key: str,
        environment: str,
        host: str,
        client_protocol: Optional[str],
        default_model: Optional[str],
        default_tags: Sequence[str],
        metadata_schema: Mapping[str, type],
        metadata_mode: str,
        session_id_keys: Sequence[str],
        user_id_keys: Sequence[str],
        input_token_keys: Sequence[str],
        output_token_keys: Sequence[str],
        observation_starter: Optional[Callable[..., Any]],
        io_processor: Optional[Callable[[Any], Any]],
        extra: Mapping[str, Any],
        client: Any,
        response_processor: ResponseProcessor,
        metadata_validator: MetadataValidator,
        identity_manager: Any,
        trace_enricher: TraceEnricher,
        langfuse_adapter: LangfuseAdapter,
        unified_decorator: Any,
    ) -> None:
        self.public_key = public_key
        self.secret_key = secret_key
        self.environment = environment
        self.host = host
        self.client_protocol = client_protocol
        self.default_model = default_model
        self.default_tags = tuple(default_tags)
        self.metadata_schema = MappingProxyType(dict(metadata_schema))
        self.metadata_mode = metadata_mode
        self.session_id_keys = tuple(session_id_keys)
        self.user_id_keys = tuple(user_id_keys)
        self.input_token_keys = tuple(input_token_keys)
        self.output_token_keys = tuple(output_token_keys)
        self.observation_starter = observation_starter
        self.io_processor = io_processor
        self.extra = MappingProxyType(dict(extra))
        self.client = client
        self.response_processor = response_processor
        self.metadata_validator = metadata_validator
        self.identity_manager = identity_manager
        self.trace_enricher = trace_enricher
        self.langfuse_adapter = langfuse_adapter
        self.unified_decorator = unified_decorator

    @classmethod
    def configure(
        cls,
        *,
        public_key: Optional[str] = None,
        secret_key: Optional[str] = None,
        environment: Optional[str] = None,
        host: Optional[str] = None,
        client_protocol: Optional[str] = None,
        default_model: Optional[str] = None,
        default_tags: Optional[Sequence[str]] = None,
        metadata_schema: Optional[Mapping[str, type]] = None,
        metadata_mode: str = "warn",
        langfuse_client: Any = None,
        session_id_keys: Optional[Sequence[str]] = None,
        user_id_keys: Optional[Sequence[str]] = None,
        input_token_keys: Optional[Sequence[str]] = None,
        output_token_keys: Optional[Sequence[str]] = None,
        observation_starter: Optional[Callable[..., Any]] = None,
        io_processor: Optional[Callable[[Any], Any]] = None,
        extra: Optional[Mapping[str, Any]] = None,
        mode: Optional[str] = None,
    ) -> "FrameworkConfig":
        if metadata_mode not in _VALID_METADATA_MODES:
            raise ValueError(
                "Invalid metadata_mode. Expected one of: error, warn, passthrough."
            )
        if client_protocol is not None and client_protocol not in _VALID_CLIENT_PROTOCOLS:
            raise ValueError(
                f"Invalid client_protocol. Expected one of: {sorted(_VALID_CLIENT_PROTOCOLS)}."
            )

        resolved_public_key = public_key or os.getenv("LANGFUSE_PUBLIC_KEY")
        resolved_secret_key = secret_key or os.getenv("LANGFUSE_SECRET_KEY")
        resolved_host = (
            host
            or os.getenv("LANGFUSE_BASE_URL")
            or os.getenv("LANGFUSE_HOST")
            or "https://cloud.langfuse.com"
        )
        resolved_environment = environment or os.getenv("ENVIRONMENT", "development")

        is_testing = mode == "testing"

        if not is_testing and langfuse_client is None and (not resolved_public_key or not resolved_secret_key):
            raise ValueError(
                "Missing Langfuse credentials. Provide public_key/secret_key to configure(...) "
                "or set LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY."
            )

        resolved_extra = dict(extra or {})
        response_processor = ResponseProcessor()
        validator = MetadataValidator(metadata_schema)
        identity_manager = get_identity_manager()

        client = langfuse_client
        if client is None:
            if is_testing:
                from llm_observability.testing.mock_client import InMemoryRecorder
                client = InMemoryRecorder()
            else:
                client = LangfuseAdapter.create_client(
                    public_key=resolved_public_key or "",
                    secret_key=resolved_secret_key or "",
                    host=resolved_host,
                    environment=resolved_environment,
                )

        if client_protocol == "openai_compatible":
            apply_langfuse_openai_model_naming_patch()

        if not is_testing:
            flush_fn = getattr(client, "flush", None)
            if callable(flush_fn):
                atexit.register(flush_fn)

        adapter = LangfuseAdapter(
            client,
            identity_manager=identity_manager,
            observation_starter=observation_starter,
        )
        trace_enricher = TraceEnricher(
            response_processor=response_processor,
            metadata_validator=validator,
            identity_manager=identity_manager,
        )

        from llm_observability.api.decorators import UnifiedDecorator

        unified_decorator = UnifiedDecorator(
            trace_enricher=trace_enricher,
            langfuse_adapter=adapter,
        )

        cls._instance = cls(
            public_key=resolved_public_key or "",
            secret_key=resolved_secret_key or "",
            environment=resolved_environment,
            host=resolved_host,
            client_protocol=client_protocol,
            default_model=default_model,
            default_tags=tuple(default_tags or ()),
            metadata_schema=dict(metadata_schema or {}),
            metadata_mode=metadata_mode,
            io_processor=io_processor,
            session_id_keys=tuple(session_id_keys or ("session_id", "sessionId")),
            user_id_keys=tuple(user_id_keys or ("user_id", "userId", "uid")),
            input_token_keys=tuple(input_token_keys or ("input_tokens", "prompt_tokens")),
            output_token_keys=tuple(output_token_keys or ("output_tokens", "completion_tokens")),
            observation_starter=observation_starter,
            extra=resolved_extra,
            client=client,
            response_processor=response_processor,
            metadata_validator=validator,
            identity_manager=identity_manager,
            trace_enricher=trace_enricher,
            langfuse_adapter=adapter,
            unified_decorator=unified_decorator,
        )
        return cls._instance

    @classmethod
    def get_config(cls) -> "FrameworkConfig":
        if cls._instance is None:
            raise RuntimeError("Framework not configured. Call configure(...) at startup.")
        return cls._instance

    @classmethod
    def get_client(cls) -> Any:
        return cls.get_config().client


def configure(**kwargs: Any) -> FrameworkConfig:
    return FrameworkConfig.configure(**kwargs)


def get_config() -> FrameworkConfig:
    return FrameworkConfig.get_config()


def get_langfuse_client() -> Any:
    return FrameworkConfig.get_client()
