"""Balanced generation plan and chunk construction."""

from __future__ import annotations

import json
import os
import random
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

from pydantic import BaseModel, Field

from dataset.generation.config import GenerationConfig

DIFFICULTY_RANGES: dict[str, tuple[int, int]] = {
    "junior": (2, 5),
    "mid": (4, 7),
    "senior": (6, 9),
}


class ChunkSlot(BaseModel):
    index: int
    topic: str
    level: str
    question_type: str
    difficulty: int = Field(ge=1, le=10)
    candidate_quality: str
    include_final_summary: bool = False


class ChunkSpec(BaseModel):
    chunk_id: str
    index: int
    slots: list[ChunkSlot]


class GenerationPlan(BaseModel):
    config_fingerprint: str
    role: str
    target_examples: int
    chunk_size: int
    random_seed: int
    chunks: list[ChunkSpec]


def _expand(counts: dict[str, int]) -> list[str]:
    return [name for name, count in counts.items() for _ in range(count)]


def build_plan(config: GenerationConfig) -> GenerationPlan:
    """Create a deterministic plan honoring level/topic/question-type distributions."""

    rng = random.Random(config.generation.random_seed)
    levels = _expand(config.levels)
    topics = _expand(config.topics)
    question_types = _expand(config.question_types)
    qualities = _expand(config.candidate_quality)
    for values in (levels, topics, question_types, qualities):
        rng.shuffle(values)

    slots: list[ChunkSlot] = []
    for index, (topic, level, question_type, quality) in enumerate(
        zip(topics, levels, question_types, qualities), start=1
    ):
        low, high = DIFFICULTY_RANGES[level]
        slots.append(
            ChunkSlot(
                index=index,
                topic=topic,
                level=level,
                question_type=question_type,
                difficulty=rng.randint(low, high),
                candidate_quality=quality,
                include_final_summary=question_type == "multi_turn" or rng.random() < 0.15,
            )
        )

    chunk_size = config.generation.chunk_size
    chunks = [
        ChunkSpec(
            chunk_id=f"chunk_{position // chunk_size + 1:04d}",
            index=position // chunk_size + 1,
            slots=slots[position : position + chunk_size],
        )
        for position in range(0, len(slots), chunk_size)
    ]
    return GenerationPlan(
        config_fingerprint=config.plan_fingerprint,
        role=config.scope.role,
        target_examples=config.project.target_examples,
        chunk_size=chunk_size,
        random_seed=config.generation.random_seed,
        chunks=chunks,
    )


def load_plan(config: GenerationConfig) -> GenerationPlan:
    if not config.plan_path.exists():
        raise FileNotFoundError(f"Generation plan not found: {config.plan_path}. Run 'plan' first.")
    return GenerationPlan.model_validate_json(config.plan_path.read_text(encoding="utf-8"))


def save_plan(config: GenerationConfig, plan: GenerationPlan) -> None:
    config.plan_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=config.plan_path.parent, delete=False, suffix=".tmp"
    ) as handle:
        handle.write(plan.model_dump_json(indent=2))
        temp_path = Path(handle.name)
    os.chmod(temp_path, 0o644)
    os.replace(temp_path, config.plan_path)


def plan_summary(plan: GenerationPlan) -> dict[str, Any]:
    topic_counts: dict[str, int] = defaultdict(int)
    for chunk in plan.chunks:
        for slot in chunk.slots:
            topic_counts[slot.topic] += 1
    return {
        "target_examples": plan.target_examples,
        "chunk_size": plan.chunk_size,
        "chunks": len(plan.chunks),
        "topics": dict(sorted(topic_counts.items())),
    }


def select_reference_examples(
    records: Iterable[dict[str, Any]], count: int, seed: int = 0
) -> list[dict[str, Any]]:
    """Pick diverse seed examples so each request carries only a small reference set."""

    if count <= 0:
        return []
    rng = random.Random(seed)
    pool = list(records)
    rng.shuffle(pool)
    selected: list[dict[str, Any]] = []
    seen: set[str] = set()
    fields = ("candidate_quality", "topic", "level", "question_type")
    for field in fields:
        groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for record in pool:
            example = record.get("example", record)
            groups[str(example.get(field, ""))].append(record)
        for key in sorted(groups):
            if len(selected) >= count:
                break
            for record in groups[key]:
                identifier = json.dumps(record.get("example", record), sort_keys=True, default=str)
                if identifier not in seen:
                    selected.append(record)
                    seen.add(identifier)
                    break
        if len(selected) >= count:
            break
    for record in pool:
        if len(selected) >= count:
            break
        identifier = json.dumps(record.get("example", record), sort_keys=True, default=str)
        if identifier not in seen:
            selected.append(record)
            seen.add(identifier)
    return selected


def reference_payload(records: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Reduce seed records to generation-relevant fields."""

    payload: list[dict[str, Any]] = []
    for record in records:
        example = record.get("example", record)
        payload.append(
            {
                "topic": example.get("topic"),
                "level": example.get("level"),
                "question_type": example.get("question_type"),
                "difficulty": example.get("difficulty"),
                "candidate_quality": example.get("candidate_quality"),
                "turns": example.get("turns", []),
                "final_summary": example.get("final_summary"),
            }
        )
    return payload
