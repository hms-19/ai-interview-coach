"""JSONL storage helpers and record models for generated examples."""

from __future__ import annotations

import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Literal

from pydantic import BaseModel, Field

from dataset.generation.config import GenerationConfig
from dataset.generation.schemas.interview_example import InterviewExample, ReviewResult

Stage = Literal["raw", "validated", "reviewed", "approved"]


class GenerationMetadata(BaseModel):
    chunk_id: str
    slot: dict[str, Any] = Field(default_factory=dict)
    model: str = ""
    generated_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    attempt: int = 1
    usage: dict[str, int | None] = Field(default_factory=dict)
    parent_id: str | None = None
    revision_reason: str | None = None


class ValidationMetadata(BaseModel):
    valid: bool = False
    issues: list[str] = Field(default_factory=list)
    checked_at: str | None = None


class ApprovalMetadata(BaseModel):
    status: Literal["pending", "approved", "rejected", "regenerate"] = "pending"
    reason: str = ""
    decided_at: str | None = None


class RegenerationEntry(BaseModel):
    requested_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    reason: str
    source_id: str
    target_id: str | None = None
    status: Literal["queued", "completed", "failed"] = "queued"


class ExampleMetadata(BaseModel):
    source: Literal["generated", "regenerated"] = "generated"
    generation: GenerationMetadata
    validation: ValidationMetadata = Field(default_factory=ValidationMetadata)
    review: ReviewResult | None = None
    review_usage: dict[str, int | None] | None = None
    approval: ApprovalMetadata = Field(default_factory=ApprovalMetadata)
    regeneration_history: list[RegenerationEntry] = Field(default_factory=list)


class StoredExample(BaseModel):
    example: InterviewExample
    metadata: ExampleMetadata


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def ensure_dirs(config: GenerationConfig) -> None:
    for path in (config.raw_dir, config.validated_dir, config.reviewed_dir, config.approved_dir):
        path.mkdir(parents=True, exist_ok=True)
    config.seeds_path.parent.mkdir(parents=True, exist_ok=True)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_number}") from exc
            if not isinstance(record, dict):
                raise ValueError(f"Expected a JSON object at {path}:{line_number}")
            records.append(record)
    return records


def write_jsonl(path: Path, records: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False, suffix=".tmp"
    ) as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        temp_path = Path(handle.name)
    os.replace(temp_path, path)


def record_id(record: dict[str, Any]) -> str:
    return str(record["example"]["id"])


def upsert_jsonl(path: Path, records: Iterable[dict[str, Any]]) -> None:
    existing = read_jsonl(path)
    by_id = {record_id(record): record for record in existing}
    order = [record_id(record) for record in existing]
    for record in records:
        key = record_id(record)
        if key not in by_id:
            order.append(key)
        by_id[key] = record
    write_jsonl(path, [by_id[key] for key in order])


def stage_dir(config: GenerationConfig, stage: Stage) -> Path:
    return {
        "raw": config.raw_dir,
        "validated": config.validated_dir,
        "reviewed": config.reviewed_dir,
        "approved": config.approved_dir,
    }[stage]


def load_chunk(config: GenerationConfig, stage: Stage, chunk_id: str) -> list[dict[str, Any]]:
    return read_jsonl(stage_dir(config, stage) / f"{chunk_id}.jsonl")


def load_stage(config: GenerationConfig, stage: Stage) -> list[dict[str, Any]]:
    directory = stage_dir(config, stage)
    records: list[dict[str, Any]] = []
    for path in sorted(directory.glob("chunk_*.jsonl")):
        records.extend(read_jsonl(path))
    return records


def upsert_chunk(config: GenerationConfig, stage: Stage, chunk_id: str, records: Iterable[dict[str, Any]]) -> None:
    upsert_jsonl(stage_dir(config, stage) / f"{chunk_id}.jsonl", records)


def parse_stored(records: Iterable[dict[str, Any]]) -> list[StoredExample]:
    return [StoredExample.model_validate(record) for record in records]
