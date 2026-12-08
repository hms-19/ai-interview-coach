"""Isolated Anthropic Claude SDK access with structured output and retry handling."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Generic, TypeVar

from pydantic import BaseModel, ValidationError

from dataset.generation.config import GenerationConfig
from dataset.generation.schemas.interview_example import GeneratedBatch, ReviewResult

T = TypeVar("T", bound=BaseModel)

TRANSIENT_MARKERS = (
    "timeout",
    "timed out",
    "temporar",
    "unavailable",
    "rate",
    "quota",
    "throttl",
    "connection",
    "reset",
    "529",
    "429",
    "500",
    "502",
    "503",
    "504",
    "overloaded",
)


def is_transient_error(exc: Exception) -> bool:
    details = f"{type(exc).__name__} {exc}".lower()
    return any(marker in details for marker in TRANSIENT_MARKERS)


@dataclass(frozen=True)
class TokenUsage:
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None

    @classmethod
    def from_response(cls, response: Any) -> TokenUsage:
        usage = getattr(response, "usage", None)
        if usage is None:
            return cls()
        prompt_tokens = getattr(usage, "input_tokens", None)
        completion_tokens = getattr(usage, "output_tokens", None)
        total_tokens = None
        if prompt_tokens is not None and completion_tokens is not None:
            total_tokens = prompt_tokens + completion_tokens
        return cls(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
        )


@dataclass(frozen=True)
class ProviderResult(Generic[T]):
    output: T
    usage: TokenUsage
    model: str


class AnthropicProvider:
    """Thin wrapper around `anthropic` that returns parsed Pydantic objects."""

    def __init__(self, config: GenerationConfig) -> None:
        if not config.anthropic_api_key:
            raise RuntimeError("ANTHROPIC_API_KEY is not set. Add it to .env before generation.")
        if not config.anthropic_model:
            raise RuntimeError(
                "ANTHROPIC_MODEL is not set. Add it to .env or generation_config.yaml."
            )
        try:
            from anthropic import Anthropic
        except ImportError as exc:
            raise RuntimeError("Install anthropic to use the Claude provider.") from exc
        self._client = Anthropic(api_key=config.anthropic_api_key)
        self._model = config.anthropic_model
        self._max_retries = config.generation.max_retries
        self._max_tokens = config.generation.max_tokens

    @property
    def model(self) -> str:
        return self._model

    def generate_examples(self, prompt: str, temperature: float) -> ProviderResult[GeneratedBatch]:
        return self.generate_structured(prompt, GeneratedBatch, temperature=temperature)

    def review_example(self, prompt: str, temperature: float) -> ProviderResult[ReviewResult]:
        return self.generate_structured(prompt, ReviewResult, temperature=temperature)

    def generate_structured(
        self,
        prompt: str,
        schema: type[T],
        *,
        temperature: float,
    ) -> ProviderResult[T]:
        """Call Claude with a native output schema and retry transient failures.

        `temperature` is accepted for interface compatibility; current Claude
        models and SDK versions no longer expose a sampling temperature.
        """

        response: Any | None = None
        for attempt in range(self._max_retries + 1):
            try:
                with self._client.messages.stream(
                    model=self._model,
                    max_tokens=self._max_tokens,
                    messages=[{"role": "user", "content": prompt}],
                    output_format=schema,
                ) as stream:
                    response = stream.get_final_message()
                break
            except Exception as exc:
                if isinstance(exc, ValidationError):
                    raise RuntimeError(
                        "Claude returned malformed structured output; the response may have "
                        f"been truncated (generation.max_tokens={self._max_tokens}): {exc}"
                    ) from exc
                if not is_transient_error(exc):
                    raise RuntimeError(f"Claude request failed: {exc}") from exc
                if attempt >= self._max_retries:
                    raise RuntimeError(
                        f"Claude request failed after {self._max_retries + 1} attempt(s)"
                    ) from exc
                time.sleep(2**attempt)
        if response is None:
            raise RuntimeError("Claude returned no response")
        parsed = getattr(response, "parsed_output", None)
        if parsed is None:
            text = "".join(
                getattr(block, "text", "")
                for block in response.content
                if getattr(block, "type", None) == "text"
            )
            if not text:
                raise RuntimeError("Claude returned an empty response")
            parsed = schema.model_validate_json(text)
        if not isinstance(parsed, schema):
            parsed = schema.model_validate(parsed)
        return ProviderResult(
            output=parsed,
            usage=TokenUsage.from_response(response),
            model=self._model,
        )
