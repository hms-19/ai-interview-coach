"""Claude-backed reviewer agent for generated examples."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from dataset.generation.config import GenerationConfig
from dataset.generation.providers.anthropic_provider import AnthropicProvider, ProviderResult
from dataset.generation.schemas.interview_example import InterviewExample, ReviewResult

PROMPT_PATH = Path(__file__).resolve().parents[1] / "prompts" / "reviewer.md"


class ReviewAgent:
    """Scores generated examples and applies the configured approval threshold."""

    def __init__(
        self,
        provider: AnthropicProvider,
        config: GenerationConfig,
        prompt_template: str | None = None,
    ) -> None:
        self.provider = provider
        self.config = config
        self.prompt_template = prompt_template or PROMPT_PATH.read_text(encoding="utf-8")

    def review(
        self,
        example: InterviewExample,
        revision_context: Mapping[str, Any] | None = None,
        peer_examples: Sequence[dict[str, Any]] = (),
    ) -> ProviderResult[ReviewResult]:
        payload = example.model_dump(
            include={
                "id",
                "topic",
                "level",
                "question_type",
                "difficulty",
                "candidate_quality",
                "turns",
                "final_summary",
                "messages",
            }
        )
        prompt = self.prompt_template
        replacements = {
            "{{ROLE}}": self.config.scope.role,
            "{{REVIEW_THRESHOLD}}": str(self.config.review.minimum_score),
            "{{EXAMPLE}}": json.dumps(payload, ensure_ascii=False, indent=2),
            "{{PEER_EXAMPLES}}": json.dumps(list(peer_examples), ensure_ascii=False, indent=2),
            "{{REVISION_CONTEXT}}": (
                json.dumps(revision_context, ensure_ascii=False, indent=2)
                if revision_context
                else "None."
            ),
        }
        for placeholder, value in replacements.items():
            prompt = prompt.replace(placeholder, value)
        result = self.provider.review_example(prompt, temperature=self.config.review.temperature)
        review = result.output
        approved = bool(review.approved and review.overall_score >= self.config.review.minimum_score)
        return ProviderResult(
            output=review.model_copy(update={"approved": approved}),
            usage=result.usage,
            model=result.model,
        )
