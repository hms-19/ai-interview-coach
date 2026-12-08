"""Resumable progress state for generation, review, and regeneration."""

from __future__ import annotations

import os
import tempfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from dataset.generation.config import GenerationConfig
from dataset.generation.pipeline.chunk_manager import GenerationPlan
from dataset.generation.storage import StoredExample, load_stage, parse_stored, utc_now

ChunkStatus = Literal["pending", "generated", "validated", "reviewed", "approved", "completed", "failed"]


class ChunkProgress(BaseModel):
    status: ChunkStatus = "pending"
    attempts: int = 0
    valid_count: int = 0
    last_error: str = ""


class RegenerationRequest(BaseModel):
    example_id: str
    chunk_id: str
    reason: str
    requested_at: str = Field(default_factory=utc_now)
    target_id: str | None = None
    status: Literal["queued", "completed", "failed"] = "queued"


class Progress(BaseModel):
    target: int
    chunk_size: int
    plan_fingerprint: str
    completed_chunks: list[str] = Field(default_factory=list)
    current_chunk: str | None = None
    approved_count: int = 0
    generated_count: int = 0
    failed_count: int = 0
    id_counter: int = 0
    chunks: dict[str, ChunkProgress] = Field(default_factory=dict)
    regeneration_queue: list[RegenerationRequest] = Field(default_factory=list)


class ProgressManager:
    """Reads and writes the single resumable progress file."""

    def __init__(self, config: GenerationConfig) -> None:
        self.config = config

    def load(self) -> Progress:
        path = self.config.progress_path
        if not path.exists():
            raise FileNotFoundError(
                f"Progress file not found: {path}. Run 'plan' before other commands."
            )
        return Progress.model_validate_json(path.read_text(encoding="utf-8"))

    def save(self, progress: Progress) -> None:
        self.config.progress_path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=self.config.progress_path.parent, delete=False, suffix=".tmp"
        ) as handle:
            handle.write(progress.model_dump_json(indent=2))
            temp_path = Path(handle.name)
        os.replace(temp_path, self.config.progress_path)

    def initialize(self, config: GenerationConfig, plan: GenerationPlan, force: bool = False) -> bool:
        """Create or validate progress against the current plan."""

        path = self.config.progress_path
        previous_counter = 0
        if path.exists():
            previous = self.load()
            previous_counter = previous.id_counter
            if not force:
                if previous.plan_fingerprint != plan.config_fingerprint:
                    raise ValueError(
                        "Existing progress belongs to a different generation plan. "
                        "Review it, then run 'plan --force' to replace it."
                    )
                return False
        progress = Progress(
            target=plan.target_examples,
            chunk_size=plan.chunk_size,
            plan_fingerprint=plan.config_fingerprint,
            id_counter=previous_counter,
            chunks={
                chunk.chunk_id: ChunkProgress()
                for chunk in plan.chunks
            },
        )
        self.save(progress)
        return True

    def recompute_counts(self, progress: Progress) -> None:
        raw_items = parse_stored(load_stage(self.config, "raw"))
        valid_ids = {item.example.id for item in raw_items if item.metadata.validation.valid}
        invalid_by_chunk: dict[str, int] = defaultdict(int)
        for item in raw_items:
            if not item.metadata.validation.valid:
                invalid_by_chunk[item.metadata.generation.chunk_id] += 1
        active_failures = sum(
            count
            for chunk_id, count in invalid_by_chunk.items()
            if chunk_id not in progress.chunks
            or progress.chunks[chunk_id].status in {"pending", "failed"}
        )
        reviewed = parse_stored(load_stage(self.config, "reviewed"))
        progress.generated_count = len(valid_ids)
        progress.failed_count = active_failures + sum(
            1 for request in progress.regeneration_queue if request.status == "failed"
        )
        progress.approved_count = sum(
            1 for item in reviewed if item.metadata.approval.status == "approved"
        )

    def mark_chunk(
        self,
        progress: Progress,
        chunk_id: str,
        status: ChunkStatus,
        *,
        attempt: int | None = None,
        valid_count: int | None = None,
        error: str = "",
    ) -> None:
        chunk = progress.chunks.setdefault(chunk_id, ChunkProgress())
        if status == "reviewed" and chunk.status in {"approved", "completed"}:
            status = chunk.status
        chunk.status = status
        if attempt is not None:
            chunk.attempts = max(chunk.attempts, attempt)
        if valid_count is not None:
            chunk.valid_count = valid_count
        chunk.last_error = error
        if status in {"validated", "reviewed", "approved", "completed"} and chunk_id not in progress.completed_chunks:
            progress.completed_chunks.append(chunk_id)
        self.recompute_counts(progress)
        self.save(progress)

    def pending_chunks(self, progress: Progress, plan: GenerationPlan, limit: int) -> list[str]:
        return [
            chunk.chunk_id
            for chunk in plan.chunks
            if progress.chunks.get(chunk.chunk_id, ChunkProgress()).status == "pending"
        ][:limit]

    def pending_review(self, progress: Progress, limit: int) -> list[StoredExample]:
        reviewed_ids = {
            item.example.id for item in parse_stored(load_stage(self.config, "reviewed"))
        }
        pending = [
            item
            for item in parse_stored(load_stage(self.config, "validated"))
            if item.example.id not in reviewed_ids and item.metadata.review is None
        ]
        return pending[:limit]

    def queue_regeneration(self, progress: Progress, request: RegenerationRequest) -> None:
        existing = next(
            (item for item in progress.regeneration_queue if item.example_id == request.example_id), None
        )
        if existing is None:
            progress.regeneration_queue.append(request)
        else:
            existing.reason = request.reason
            existing.requested_at = request.requested_at
            existing.status = "queued"
        self.save(progress)

    def refresh_counts(self, progress: Progress) -> None:
        self.recompute_counts(progress)
        self.save(progress)

