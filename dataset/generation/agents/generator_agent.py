"""Claude-backed generator agent for interview example batches."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from dataset.generation.config import GenerationConfig
from dataset.generation.providers.anthropic_provider import AnthropicProvider, TokenUsage
from dataset.generation.schemas.interview_example import GeneratedExample, InterviewExample

PROMPT_PATH = Path(__file__).resolve().parents[1] / "prompts" / "generator.md"


@dataclass(frozen=True)
class GenerationOutcome:
    examples: list[GeneratedExample]
    usage: TokenUsage
    model: str


class GeneratorAgent:
    """Turns a chunk specification into structured generated examples."""

    def __init__(
        self,
        provider: AnthropicProvider,
        config: GenerationConfig,
        prompt_template: str | None = None,
    ) -> None:
        self.provider = provider
        self.config = config
        self.prompt_template = prompt_template or PROMPT_PATH.read_text(encoding="utf-8")

    def generate_batch(
        self,
        chunk_id: str,
        slots: Sequence[dict[str, Any]],
        reference_examples: Sequence[dict[str, Any]],
        excluded_questions: Sequence[str] = (),
    ) -> GenerationOutcome:
        batch_spec = {
            "chunk_id": chunk_id,
            "role": self.config.scope.role,
            "count": len(slots),
            "slots": list(slots),
        }
        result = self.provider.generate_examples(
            self._render(
                chunk_id=chunk_id,
                batch_spec=batch_spec,
                reference_examples=reference_examples,
                excluded_questions=excluded_questions,
                revision_context=None,
            ),
            temperature=self.config.generation.temperature,
        )
        return GenerationOutcome(
            examples=result.output.examples[: len(slots)],
            usage=result.usage,
            model=result.model,
        )

    def generate_replacement(
        self,
        example: InterviewExample,
        reason: str,
        reviewer_issues: Sequence[str],
        reference_examples: Sequence[dict[str, Any]] = (),
    ) -> GenerationOutcome:
        slot = {
            "index": 1,
            "topic": example.topic,
            "level": example.level,
            "question_type": example.question_type,
            "difficulty": example.difficulty,
            "candidate_quality": example.candidate_quality,
            "include_final_summary": bool(example.final_summary),
        }
        revision_context = {
            "reason": reason,
            "reviewer_issues": list(reviewer_issues),
            "previous_example": example.model_dump(
                include={
                    "topic",
                    "level",
                    "question_type",
                    "difficulty",
                    "candidate_quality",
                    "turns",
                    "final_summary",
                }
            ),
            "instruction": "Generate one replacement that fixes every identified issue.",
        }
        result = self.provider.generate_examples(
            self._render(
                chunk_id=f"regenerate_{example.id}",
                batch_spec={
                    "chunk_id": f"regenerate_{example.id}",
                    "role": self.config.scope.role,
                    "count": 1,
                    "slots": [slot],
                },
                reference_examples=reference_examples,
                excluded_questions=[turn.question for turn in example.turns],
                revision_context=revision_context,
            ),
            temperature=self.config.generation.temperature,
        )
        return GenerationOutcome(
            examples=result.output.examples[:1],
            usage=result.usage,
            model=result.model,
        )

    @staticmethod
    def _dump(value: Any) -> str:
        return json.dumps(value, ensure_ascii=False, indent=2)

    def _render(
        self,
        *,
        chunk_id: str,
        batch_spec: dict[str, Any],
        reference_examples: Sequence[dict[str, Any]],
        excluded_questions: Sequence[str],
        revision_context: dict[str, Any] | None,
    ) -> str:
        replacements = {
            "{{ROLE}}": self.config.scope.role,
            "{{CHUNK_ID}}": chunk_id,
            "{{BATCH_SPEC}}": self._dump(batch_spec),
            "{{REFERENCE_EXAMPLES}}": self._dump(list(reference_examples)),
            "{{EXCLUDED_QUESTIONS}}": self._dump(list(excluded_questions)),
            "{{REVISION_CONTEXT}}": self._dump(revision_context) if revision_context else "None.",
        }
        prompt = self.prompt_template
        for placeholder, value in replacements.items():
            prompt = prompt.replace(placeholder, value)
        return prompt
