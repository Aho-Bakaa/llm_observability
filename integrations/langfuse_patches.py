from __future__ import annotations

from typing import Any


def _derive_observation_name_from_model(model: str, resource_type: str) -> str:
    suffix = "embedding" if resource_type == "embedding" else "generation"
    cleaned_model = model.strip()
    if not cleaned_model:
        return f"provider-{suffix}"
    return f"{cleaned_model}-{suffix}"


def apply_langfuse_openai_model_naming_patch() -> bool:
    """Patch Langfuse's OpenAI wrapper to derive default names from the model.

    This keeps OpenAI-compatible backends such as Gemini from surfacing the
    misleading hardcoded ``OpenAI-generation`` / ``OpenAI-embedding`` labels
    when the request model is already known.
    """

    try:
        import langfuse.openai as langfuse_openai
    except Exception:
        return False

    if getattr(langfuse_openai, "_llm_observability_model_naming_patch", False):
        return True

    original = getattr(langfuse_openai, "_get_langfuse_data_from_kwargs", None)
    if not callable(original):
        return False

    def _patched_get_langfuse_data_from_kwargs(resource: Any, kwargs: Any) -> Any:
        data = original(resource, kwargs)
        explicit_name = kwargs.get("name")
        model = data.get("model") or kwargs.get("model")
        resource_type = getattr(resource, "type", "generation")

        if explicit_name is None and isinstance(model, str) and model.strip():
            data["name"] = _derive_observation_name_from_model(model, resource_type)

        return data

    setattr(
        langfuse_openai,
        "_get_langfuse_data_from_kwargs",
        _patched_get_langfuse_data_from_kwargs,
    )
    setattr(langfuse_openai, "_llm_observability_model_naming_patch", True)
    return True
