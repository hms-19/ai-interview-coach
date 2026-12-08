"""Deterministic duplicate and near-duplicate detection for generated questions."""

from __future__ import annotations

from difflib import SequenceMatcher
from typing import Any, Iterable, Mapping

from dataset.generation.schemas.interview_example import GeneratedExample, InterviewExample, normalize_text


class DuplicateDetector:
    """Tracks normalized questions and conversation structures without a vector store."""

    def __init__(self, threshold: float = 0.85) -> None:
        self.threshold = threshold
        self.questions: list[str] = []
        self.structures: list[dict[str, Any]] = []

    @classmethod
    def from_records(cls, records: Iterable[dict[str, Any]], threshold: float) -> DuplicateDetector:
        detector = cls(threshold=threshold)
        for record in records:
            candidate = record.get("example", record)
            try:
                if "messages" in candidate:
                    example: InterviewExample | GeneratedExample = InterviewExample.model_validate(candidate)
                else:
                    example = GeneratedExample.model_validate(candidate)
            except Exception:
                continue
            detector.add(example)
        return detector

    def add(self, example: InterviewExample | GeneratedExample) -> None:
        for turn in example.turns:
            self.questions.append(normalize_text(turn.question))
        self.structures.append(
            {
                "topic": example.topic,
                "level": example.level,
                "question_type": example.question_type,
                "candidate_quality": example.candidate_quality,
                "turn_count": len(example.turns),
            }
        )

    def check(self, example: InterviewExample | GeneratedExample) -> list[str]:
        issues: list[str] = []
        for turn in example.turns:
            question = normalize_text(turn.question)
            if question in self.questions:
                issues.append("exact/normalized duplicate question")
                break
            for existing in self.questions:
                if not existing or abs(len(existing) - len(question)) > max(len(existing), len(question)) // 2:
                    continue
                if SequenceMatcher(None, existing, question).ratio() >= self.threshold:
                    issues.append("highly similar question")
                    break
            if issues:
                break

        structure = {
            "topic": example.topic,
            "level": example.level,
            "question_type": example.question_type,
            "candidate_quality": example.candidate_quality,
            "turn_count": len(example.turns),
        }
        for existing in self.structures:
            if self._structure_matches(existing, structure) and self._questions_overlap(example):
                issues.append("duplicate conversation structure")
                break
        return issues

    @staticmethod
    def _structure_matches(left: Mapping[str, Any], right: Mapping[str, Any]) -> bool:
        return all(left.get(key) == right.get(key) for key in right)

    def _questions_overlap(self, example: InterviewExample | GeneratedExample) -> bool:
        overlap_threshold = max(0.5, self.threshold - 0.15)
        for turn in example.turns:
            question = normalize_text(turn.question)
            for existing in self.questions:
                if existing and SequenceMatcher(None, existing, question).ratio() >= overlap_threshold:
                    return True
        return False
