"""Gemini LLM initialization and structured-output helper with retry and fallback."""

from __future__ import annotations

from typing import Any, TypeVar
from langchain_core.language_models import BaseChatModel
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel

from scout.config import get_settings

T = TypeVar("T", bound=BaseModel)


def get_chat_model(model_name: str | None = None, temperature: float = 0.0) -> ChatGoogleGenerativeAI:
    """Initialize a ChatGoogleGenerativeAI instance from settings."""
    settings = get_settings()
    if not settings.google_api_key:
        raise ValueError("GOOGLE_API_KEY is not set in environment or .env.")
    resolved_model = model_name or settings.gemini_model
    return ChatGoogleGenerativeAI(
        model=resolved_model,
        google_api_key=settings.google_api_key,
        temperature=temperature,
    )


def invoke_structured(
    schema: type[T],
    prompt: Any,
    *,
    primary_model: BaseChatModel | None = None,
    fallback_model: BaseChatModel | None = None,
    max_retries: int = 1,
) -> T:
    """Invoke structured output on primary model with retry, then fallback model.

    Retries up to `max_retries` times on the primary model before switching to the
    fallback model if parsing/validation or invocation fails.
    """
    settings = get_settings()
    primary = primary_model or get_chat_model(settings.gemini_model)
    fallback = fallback_model or get_chat_model(settings.gemini_fallback_model)

    last_error: Exception | None = None
    primary_structured = primary.with_structured_output(schema)

    for _ in range(max_retries + 1):
        try:
            result = primary_structured.invoke(prompt)
            if isinstance(result, schema):
                return result
            return schema.model_validate(result)
        except Exception as exc:
            last_error = exc

    fallback_structured = fallback.with_structured_output(schema)
    try:
        result = fallback_structured.invoke(prompt)
        if isinstance(result, schema):
            return result
        return schema.model_validate(result)
    except Exception as exc:
        raise RuntimeError(
            f"Structured output failed on primary ({last_error}) and fallback ({exc})."
        ) from exc
