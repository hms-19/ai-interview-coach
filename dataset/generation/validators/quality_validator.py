"""Content-quality and rubric validation for generated examples."""

from __future__ import annotations

from typing import Any, Mapping

from dataset.generation.schemas.interview_example import InterviewExample, normalize_text

SCORE_BANDS: dict[str, tuple[int, int]] = {
    "weak": (1, 4),
    "partial": (4, 6),
    "good": (6, 8),
    "strong": (8, 9),
    "excellent": (9, 10),
}

AI_KEYWORDS = (
    "model", "training", "inference", "data", "dataset", "embedding", "vector",
    "retrieval", "prompt", "pipeline", "evaluation", "metric", "latency", "cost",
    "deploy", "production", "api", "service", "system", "python", "sql", "cache",
    "accuracy", "hallucination", "fine-tun", "rag", "agent", "transformer", "gpu",
    "monitor", "security", "privacy", "test", "architecture", "train", "server",
)


def validate_quality(example: InterviewExample, slot: Mapping[str, Any] | None = None) -> list[str]:
    """Return semantic problems with scoring, feedback, follow-ups, and relevance."""

    issues: list[str] = []
    minimum_messages = 7 if example.question_type == "multi_turn" else 4
    if len(example.messages) < minimum_messages:
        issues.append(f"conversation too short: {len(example.messages)} messages")

    if example.question_type == "multi_turn" and len(example.turns) < 2:
        issues.append("multi_turn example needs at least 2 turns")

    for index, turn in enumerate(example.turns, start=1):
        if not turn.candidate_answer.strip():
            issues.append(f"turn {index}: missing candidate answer")
        evaluation = turn.evaluation
        if not evaluation.assessment.strip():
            issues.append(f"turn {index}: missing evaluation")
        if not evaluation.strengths or any(not item.strip() for item in evaluation.strengths):
            issues.append(f"turn {index}: missing strengths")
        if not evaluation.weaknesses or any(not item.strip() for item in evaluation.weaknesses):
            issues.append(f"turn {index}: missing weaknesses")
        if not evaluation.followup.strip():
            issues.append(f"turn {index}: missing follow-up")
        if normalize_text(evaluation.followup) == normalize_text(turn.question):
            issues.append(f"turn {index}: follow-up repeats the original question")

        if index < len(example.turns):
            next_question = normalize_text(example.turns[index].question)
            if next_question != normalize_text(evaluation.followup):
                issues.append(f"turn {index}: next question does not continue the follow-up")

    low, high = SCORE_BANDS[example.candidate_quality]
    scores = [turn.evaluation.score for turn in example.turns]
    if any(score < low or score > high for score in scores):
        issues.append(f"scores {scores} outside {example.candidate_quality} band {low}-{high}")

    first_question = normalize_text(example.turns[0].question)
    last_followup = normalize_text(example.turns[-1].evaluation.followup)
    if first_question == last_followup:
        issues.append("final follow-up repeats the opening question")

    if slot and slot.get("include_final_summary") and not (example.final_summary or "").strip():
        issues.append("final interview summary was requested but is missing")
    if example.final_summary and len(example.final_summary.strip()) < 40:
        issues.append("final interview summary is too short")

    if example.topic not in {"Behavioral", "opening"}:
        conversation_text = " ".join(
            [example.topic, example.topic, example.topic]
            + [message.content for message in example.messages]
        ).lower()
        if not any(keyword in conversation_text for keyword in AI_KEYWORDS):
            issues.append("content is not relevant to AI Engineering")

    return issues
