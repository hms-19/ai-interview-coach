"""Pydantic models for generated examples, batches, and reviewer results."""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field

Level = Literal["junior", "mid", "senior"]
QuestionType = Literal[
    "opening",
    "behavioral",
    "conceptual",
    "practical",
    "troubleshooting",
    "system_design",
    "multi_turn",
]
CandidateQuality = Literal["weak", "partial", "good", "strong", "excellent"]
MessageRole = Literal["system", "user", "assistant"]

SYSTEM_PROMPT = (
    "You are a professional AI Engineer interviewer. Ask one question at a time, "
    "adapt difficulty to the candidate level, evaluate each answer against a 1-10 "
    "rubric, explain the score, name concrete strengths and weaknesses, and ask a "
    "follow-up that depends on what the candidate actually said."
)


def normalize_text(text: str) -> str:
    """Normalize text for deterministic equality checks."""

    return re.sub(r"\s+", " ", text.strip().lower())


class InterviewMessage(BaseModel):
    role: MessageRole
    content: str = Field(min_length=1)


class Evaluation(BaseModel):
    assessment: str = Field(min_length=20)
    score: int = Field(ge=1, le=10)
    strengths: list[str] = Field(min_length=1)
    weaknesses: list[str] = Field(min_length=1)
    followup: str = Field(min_length=10)
    followup_reason: str = Field(min_length=10)


class InterviewTurn(BaseModel):
    question: str = Field(min_length=10)
    candidate_answer: str = Field(min_length=10)
    evaluation: Evaluation


class GeneratedExample(BaseModel):
    category: str = "interview_conversation"
    topic: str = Field(min_length=1)
    level: Level
    question_type: QuestionType
    difficulty: int = Field(ge=1, le=10)
    candidate_quality: CandidateQuality
    turns: list[InterviewTurn] = Field(min_length=1)
    final_summary: str | None = None


class GeneratedBatch(BaseModel):
    examples: list[GeneratedExample] = Field(min_length=1)


class InterviewExample(GeneratedExample):
    id: str = Field(min_length=1, pattern=r"^[A-Za-z0-9_-]+$")
    messages: list[InterviewMessage] = Field(min_length=1)


class ReviewResult(BaseModel):
    approved: bool
    technical_score: int = Field(ge=1, le=10)
    interviewer_behavior_score: int = Field(ge=1, le=10)
    scoring_consistency_score: int = Field(ge=1, le=10)
    followup_score: int = Field(ge=1, le=10)
    overall_score: int = Field(ge=1, le=10)
    issues: list[str] = Field(default_factory=list)
    suggested_changes: list[str] = Field(default_factory=list)


def render_messages(example: GeneratedExample) -> list[InterviewMessage]:
    """Build chat messages from structured turns so feedback text and score cannot diverge."""

    messages = [InterviewMessage(role="system", content=SYSTEM_PROMPT)]
    previous_followup: str | None = None
    for turn in example.turns:
        if (
            previous_followup is None
            or normalize_text(turn.question) != normalize_text(previous_followup)
        ):
            messages.append(InterviewMessage(role="assistant", content=turn.question))
        messages.append(InterviewMessage(role="user", content=turn.candidate_answer))
        evaluation = turn.evaluation
        strengths = "\n".join(f"- {item}" for item in evaluation.strengths)
        weaknesses = "\n".join(f"- {item}" for item in evaluation.weaknesses)
        feedback = (
            f"Score: {evaluation.score}/10\n\n"
            f"{evaluation.assessment}\n\n"
            f"Strengths:\n{strengths}\n\n"
            f"Areas to improve:\n{weaknesses}\n\n"
            f"Follow-up: {evaluation.followup}"
        )
        messages.append(InterviewMessage(role="assistant", content=feedback))
        previous_followup = evaluation.followup
    if example.final_summary:
        messages.append(InterviewMessage(role="assistant", content=example.final_summary))
    return messages


def to_interview_example(example: GeneratedExample, example_id: str) -> InterviewExample:
    """Convert a model-generated example into the stored training record."""

    return InterviewExample(
        id=example_id,
        **example.model_dump(),
        messages=render_messages(example),
    )
