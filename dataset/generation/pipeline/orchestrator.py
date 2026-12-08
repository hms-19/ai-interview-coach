"""Plain-Python orchestration of plan, generate, validate, review, and retry stages."""

from __future__ import annotations

import logging
from datetime import date
from typing import Any

from dataset.generation.agents.generator_agent import GeneratorAgent
from dataset.generation.agents.reviewer_agent import ReviewAgent
from dataset.generation.config import GenerationConfig
from dataset.generation.pipeline.chunk_manager import (
    GenerationPlan,
    ChunkSpec,
    load_plan,
    plan_summary,
    reference_payload,
    save_plan,
    select_reference_examples,
    build_plan,
)
from dataset.generation.pipeline.progress_manager import Progress, ProgressManager, RegenerationRequest
from dataset.generation.providers.anthropic_provider import AnthropicProvider
from dataset.generation.schemas.interview_example import (
    GeneratedExample,
    InterviewExample,
    normalize_text,
    to_interview_example,
)
from dataset.generation.storage import (
    RegenerationEntry,
    StoredExample,
    ensure_dirs,
    load_chunk,
    load_stage,
    read_jsonl,
    upsert_chunk,
    utc_now,
    write_jsonl,
)
from dataset.generation.validators.duplicate_detector import DuplicateDetector
from dataset.generation.validators.quality_validator import validate_quality
from dataset.generation.validators.schema_validator import validate_schema

logger = logging.getLogger(__name__)


class Orchestrator:
    """Coordinates the dataset generation pipeline without an agent framework."""

    def __init__(self, config: GenerationConfig, provider: AnthropicProvider | None = None) -> None:
        self.config = config
        self._provider = provider
        self.progress_manager = ProgressManager(config)
        self._known_ids: set[str] = set()
        ensure_dirs(config)

    @property
    def provider(self) -> AnthropicProvider:
        if self._provider is None:
            self._provider = AnthropicProvider(self.config)
        return self._provider

    @property
    def generator(self) -> GeneratorAgent:
        return GeneratorAgent(self.provider, self.config)

    @property
    def reviewer(self) -> ReviewAgent:
        return ReviewAgent(self.provider, self.config)

    def plan(self, force: bool = False) -> dict[str, Any]:
        plan = build_plan(self.config)
        save_plan(self.config, plan)
        created = self.progress_manager.initialize(self.config, plan, force=force)
        summary = plan_summary(plan)
        summary["progress_created"] = created
        logger.info("Plan written with %s chunks for %s examples", len(plan.chunks), plan.target_examples)
        return summary

    def estimate(self, chunks: int | None = None) -> dict[str, Any]:
        plan = load_plan(self.config)
        limits = self.config.limits
        requested = min(chunks or limits.max_chunks_per_run, limits.max_chunks_per_run)
        chunk_size = self.config.generation.chunk_size
        if chunk_size > limits.max_examples_per_run:
            raise ValueError("chunk_size exceeds limits.max_examples_per_run")
        affordable = limits.max_examples_per_run // chunk_size
        selected = max(0, min(requested, affordable))
        examples = selected * chunk_size
        return {
            "chunks": selected,
            "examples": examples,
            "generation_api_calls": selected,
            "review_api_calls": examples,
            "max_generation_api_calls": selected
            * (self.config.generation.max_retries + 1) ** 2,
        }

    def generate(self, chunks: int | None = None) -> dict[str, Any]:
        plan = load_plan(self.config)
        progress = self.progress_manager.load()
        self._verify_plan(plan, progress)
        estimate = self.estimate(chunks)
        chunk_ids = self.progress_manager.pending_chunks(progress, plan, estimate["chunks"])
        if not chunk_ids:
            logger.info("No pending chunks to generate")
            return {"processed_chunks": 0, "valid": 0, "invalid": 0, "duplicate": 0}

        seed_records = read_jsonl(self.config.seeds_path)
        references = reference_payload(
            select_reference_examples(
                seed_records,
                self.config.generation.reference_examples_per_chunk,
                seed=self.config.generation.random_seed,
            )
        )
        detector = DuplicateDetector.from_records(
            load_stage(self.config, "validated") + seed_records,
            threshold=self.config.duplicate.similarity_threshold,
        )
        stats = {"processed_chunks": 0, "valid": 0, "invalid": 0, "duplicate": 0}
        for chunk_id in chunk_ids:
            spec = next(chunk for chunk in plan.chunks if chunk.chunk_id == chunk_id)
            result = self._generate_chunk(spec, progress, detector, references)
            for key in stats:
                stats[key] += result[key]
            self.progress_manager.recompute_counts(progress)
            self.progress_manager.save(progress)
        return stats

    def _generate_chunk(
        self,
        spec: ChunkSpec,
        progress: Progress,
        detector: DuplicateDetector,
        references: list[dict[str, Any]],
    ) -> dict[str, Any]:
        chunk_id = spec.chunk_id
        logger.info("Processing %s", chunk_id)
        progress.current_chunk = chunk_id
        raw_records = load_chunk(self.config, "raw", chunk_id)
        accepted = self._salvage_valid_records(load_chunk(self.config, "validated", chunk_id), spec)
        stats = {"processed_chunks": 1, "valid": len(accepted), "invalid": 0, "duplicate": 0}
        if not accepted:
            accepted = self._salvage_valid_records(raw_records, spec)
            stats["valid"] = len(accepted)
            for item in accepted:
                detector.add(item.example)
        last_attempt = 0

        for attempt in range(1, self.config.generation.max_retries + 2):
            remaining = spec.slots[len(accepted) :]
            if not remaining:
                break
            excluded = self._questions_for_chunk(raw_records)
            chunk_references = reference_payload(
                select_reference_examples(
                    read_jsonl(self.config.seeds_path),
                    self.config.generation.reference_examples_per_chunk,
                    seed=self.config.generation.random_seed + spec.index,
                )
            ) or references
            outcome = self.generator.generate_batch(
                chunk_id=chunk_id,
                slots=[slot.model_dump() for slot in remaining],
                reference_examples=chunk_references,
                excluded_questions=excluded,
            )
            last_attempt = attempt
            logger.info(
                "%s attempt %s: received %s examples, tokens=%s",
                chunk_id,
                attempt,
                len(outcome.examples),
                outcome.usage.total_tokens,
            )
            for generated, slot in zip(outcome.examples, remaining):
                stored = self._build_stored(
                    generated, slot.model_dump(), chunk_id, attempt, progress, detector=detector
                )
                raw_records.append(stored.model_dump(mode="json"))
                is_duplicate = any("duplicate" in issue for issue in stored.metadata.validation.issues)
                if stored.metadata.validation.valid:
                    accepted.append(stored)
                    detector.add(stored.example)
                    stats["valid"] += 1
                else:
                    stats["invalid"] += 1
                    if is_duplicate:
                        stats["duplicate"] += 1
            self.progress_manager.save(progress)

        accepted = accepted[: len(spec.slots)]
        write_jsonl(self.config.raw_dir / f"{chunk_id}.jsonl", raw_records)
        upsert_chunk(
            self.config,
            "validated",
            chunk_id,
            [item.model_dump(mode="json") for item in accepted],
        )
        status = "validated" if accepted else "failed"
        self.progress_manager.mark_chunk(
            progress,
            chunk_id,
            status,
            attempt=last_attempt,
            valid_count=len(accepted),
            error="" if accepted else "no valid examples after retries",
        )
        logger.info(
            "%s finished: valid=%s invalid=%s duplicate=%s",
            chunk_id,
            stats["valid"],
            stats["invalid"],
            stats["duplicate"],
        )
        return stats

    def review(self, max_examples: int | None = None) -> dict[str, Any]:
        progress = self.progress_manager.load()
        limit = min(max_examples or self.config.limits.max_reviews_per_run, self.config.limits.max_reviews_per_run)
        pending = self.progress_manager.pending_review(progress, limit)
        reviewed_chunks: set[str] = set()
        claude_approved = 0
        for stored in pending:
            result = self.reviewer.review(
                stored.example,
                peer_examples=self._peer_examples(stored.example.id),
            )
            review = result.output
            stored.metadata.review = review
            stored.metadata.review_usage = result.usage.__dict__
            record = stored.model_dump(mode="json")
            chunk_id = stored.metadata.generation.chunk_id
            upsert_chunk(self.config, "reviewed", chunk_id, [record])
            reviewed_chunks.add(chunk_id)
            claude_approved += int(review.approved)
            logger.info("Reviewed %s: overall=%s approved=%s", stored.example.id, review.overall_score, review.approved)

        for chunk_id in reviewed_chunks:
            self._refresh_review_status(progress, chunk_id)
        self.progress_manager.recompute_counts(progress)
        self.progress_manager.save(progress)
        return {"reviewed": len(pending), "claude_approved": claude_approved, "chunks": len(reviewed_chunks)}

    def retry(self, max_examples: int | None = None) -> dict[str, Any]:
        progress = self.progress_manager.load()
        limit = min(
            max_examples or self.config.limits.max_examples_per_run,
            self.config.limits.max_examples_per_run,
        )
        reset_chunks = [
            chunk_id
            for chunk_id, state in progress.chunks.items()
            if state.status == "failed"
        ]
        for chunk_id in reset_chunks:
            progress.chunks[chunk_id].status = "pending"
            progress.chunks[chunk_id].last_error = ""
        self.progress_manager.save(progress)

        generated_stats: dict[str, Any] = {}
        if reset_chunks:
            generated_stats = self.generate(chunks=len(reset_chunks))
            progress = self.progress_manager.load()

        queued = [item for item in progress.regeneration_queue if item.status == "queued"][:limit]
        seed_records = read_jsonl(self.config.seeds_path)
        detector = DuplicateDetector.from_records(
            load_stage(self.config, "validated") + seed_records,
            threshold=self.config.duplicate.similarity_threshold,
        )
        completed = 0
        failed = 0
        for request in queued:
            source = self._find_example(request.example_id)
            if source is None:
                request.status = "failed"
                failed += 1
                continue
            issues = list(source.metadata.review.issues if source.metadata.review else [])
            references = reference_payload(
                select_reference_examples(seed_records, self.config.generation.reference_examples_per_chunk)
            )
            slot = {
                "topic": source.example.topic,
                "level": source.example.level,
                "question_type": source.example.question_type,
                "difficulty": source.example.difficulty,
                "candidate_quality": source.example.candidate_quality,
                "include_final_summary": bool(source.example.final_summary),
            }
            previous_questions = {normalize_text(turn.question) for turn in source.example.turns}
            stored: StoredExample | None = None
            chunk_id = source.metadata.generation.chunk_id
            for attempt in range(1, self.config.generation.max_retries + 2):
                outcome = self.generator.generate_replacement(
                    source.example,
                    reason=request.reason,
                    reviewer_issues=issues,
                    reference_examples=references,
                )
                if not outcome.examples:
                    continue
                stored = self._build_stored(
                    outcome.examples[0],
                    slot,
                    chunk_id,
                    attempt=attempt,
                    detector=detector,
                    progress=progress,
                    parent_id=source.example.id,
                    revision_reason=request.reason,
                    source="regenerated",
                )
                if any(
                    normalize_text(turn.question) in previous_questions
                    for turn in stored.example.turns
                ):
                    stored.metadata.validation.issues.append("replacement repeats the previous question")
                    stored.metadata.validation.valid = False
                raw_records = load_chunk(self.config, "raw", chunk_id)
                raw_records.append(stored.model_dump(mode="json"))
                write_jsonl(self.config.raw_dir / f"{chunk_id}.jsonl", raw_records)
                if stored.metadata.validation.valid:
                    break

            if stored is None or not stored.metadata.validation.valid:
                request.status = "failed"
                failed += 1
                continue

            stored.metadata.regeneration_history = source.metadata.regeneration_history + [
                RegenerationEntry(
                    reason=request.reason,
                    source_id=source.example.id,
                    status="completed",
                    target_id=stored.example.id,
                )
            ]
            detector.add(stored.example)
            upsert_chunk(self.config, "validated", chunk_id, [stored.model_dump(mode="json")])
            review_result = self.reviewer.review(
                stored.example,
                revision_context={"reason": request.reason, "reviewer_issues": issues},
                peer_examples=self._peer_examples(stored.example.id),
            )
            stored.metadata.review = review_result.output
            stored.metadata.review_usage = review_result.usage.__dict__
            upsert_chunk(self.config, "reviewed", chunk_id, [stored.model_dump(mode="json")])
            request.status = "completed"
            request.target_id = stored.example.id
            completed += 1
            self._refresh_review_status(progress, chunk_id)

            fresh_source = self._find_example(source.example.id)
            if fresh_source is not None:
                fresh_source.metadata.regeneration_history = fresh_source.metadata.regeneration_history + [
                    RegenerationEntry(
                        reason=request.reason,
                        source_id=source.example.id,
                        status="completed",
                        target_id=stored.example.id,
                    )
                ]
                upsert_chunk(
                    self.config,
                    "reviewed",
                    chunk_id,
                    [fresh_source.model_dump(mode="json")],
                )
            logger.info("Regeneration for %s: %s", request.example_id, request.status)

        self.progress_manager.recompute_counts(progress)
        self.progress_manager.save(progress)
        return {
            "reset_chunks": len(reset_chunks),
            "generated_chunks": generated_stats.get("processed_chunks", 0),
            "generated_valid": generated_stats.get("valid", 0),
            "regenerated": completed,
            "failed": failed,
        }

    def status(self) -> dict[str, Any]:
        progress = self.progress_manager.load()
        self.progress_manager.recompute_counts(progress)
        self.progress_manager.save(progress)
        return {
            "target": progress.target,
            "chunk_size": progress.chunk_size,
            "generated": progress.generated_count,
            "claude_approved": sum(
                1
                for item in self._stored_stage("reviewed")
                if item.metadata.review and item.metadata.review.approved
            ),
            "pending_human_review": sum(
                1 for item in self._stored_stage("reviewed") if item.metadata.approval.status == "pending"
            ),
            "human_approved": progress.approved_count,
            "rejected": sum(
                1 for item in self._stored_stage("reviewed") if item.metadata.approval.status == "rejected"
            ),
            "regeneration_queue": sum(
                1 for item in progress.regeneration_queue if item.status == "queued"
            ),
            "failed": progress.failed_count,
            "chunk_statuses": {
                chunk_id: state.status for chunk_id, state in sorted(progress.chunks.items())
            },
        }

    def _build_stored(
        self,
        generated: GeneratedExample,
        slot: dict[str, Any],
        chunk_id: str,
        attempt: int,
        progress: Progress,
        *,
        parent_id: str | None = None,
        revision_reason: str | None = None,
        source: str = "generated",
        detector: DuplicateDetector | None = None,
    ) -> StoredExample:
        example_id = self._next_id(progress)
        example: InterviewExample = to_interview_example(generated, example_id)
        issues = validate_schema(example)
        for field in ("topic", "level", "question_type", "difficulty", "candidate_quality"):
            if field in slot and getattr(example, field) != slot[field]:
                issues.append(f"generated {field} does not match requested slot")
        issues.extend(validate_quality(example, slot))
        if detector is not None:
            duplicate_issues = detector.check(example)
            if parent_id is not None:
                duplicate_issues = []
            issues.extend(duplicate_issues)
        return StoredExample(
            example=example,
            metadata={
                "source": source,
                "generation": {
                    "chunk_id": chunk_id,
                    "slot": slot,
                    "model": self.provider.model,
                    "attempt": attempt,
                    "generated_at": utc_now(),
                    "parent_id": parent_id,
                    "revision_reason": revision_reason,
                },
                "validation": {
                    "valid": not issues,
                    "issues": issues,
                    "checked_at": utc_now(),
                },
            },
        )

    def _next_id(self, progress: Progress) -> str:
        if not self._known_ids:
            for stage in ("raw", "validated", "reviewed", "approved"):
                for record in load_stage(self.config, stage):
                    try:
                        self._known_ids.add(StoredExample.model_validate(record).example.id)
                    except Exception:
                        continue
        while True:
            progress.id_counter += 1
            candidate = f"gen_{date.today().strftime('%Y%m%d')}_{progress.id_counter:06d}"
            if candidate not in self._known_ids:
                self._known_ids.add(candidate)
                return candidate

    def _peer_examples(self, exclude_id: str) -> list[dict[str, Any]]:
        peers: list[dict[str, Any]] = []
        for item in self._stored_stage("reviewed") + self._stored_stage("validated"):
            if item.example.id == exclude_id:
                continue
            peers.append(
                {
                    "topic": item.example.topic,
                    "level": item.example.level,
                    "question_type": item.example.question_type,
                    "question": item.example.turns[0].question,
                }
            )
            if len(peers) >= 5:
                break
        return peers

    @staticmethod
    def _salvage_valid_records(records: list[dict[str, Any]], spec: ChunkSpec) -> list[StoredExample]:
        salvaged: list[StoredExample] = []
        for record in records:
            try:
                item = StoredExample.model_validate(record)
            except Exception:
                continue
            if item.metadata.validation.valid and item.metadata.generation.chunk_id == spec.chunk_id:
                salvaged.append(item)
        return salvaged[: len(spec.slots)]

    @staticmethod
    def _questions_for_chunk(records: list[dict[str, Any]]) -> list[str]:
        questions: list[str] = []
        for record in records:
            for turn in record.get("example", {}).get("turns", []):
                question = turn.get("question", "")
                if question and question not in questions:
                    questions.append(question)
        return questions

    def _stored_stage(self, stage: str) -> list[StoredExample]:
        return [StoredExample.model_validate(record) for record in load_stage(self.config, stage)]

    def _find_example(self, example_id: str) -> StoredExample | None:
        for stage in ("reviewed", "validated"):
            for item in self._stored_stage(stage):
                if item.example.id == example_id:
                    return item
        return None

    def _refresh_review_status(self, progress: Progress, chunk_id: str) -> None:
        reviewed_ids = {item.example.id for item in self._stored_stage("reviewed")}
        validated = [
            item for item in self._stored_stage("validated")
            if item.metadata.generation.chunk_id == chunk_id
        ]
        if validated and all(item.example.id in reviewed_ids for item in validated):
            self.progress_manager.mark_chunk(progress, chunk_id, "reviewed", valid_count=len(validated))

    @staticmethod
    def _verify_plan(plan: GenerationPlan, progress: Progress) -> None:
        if plan.config_fingerprint != progress.plan_fingerprint:
            raise ValueError("Generation plan does not match progress. Run 'plan --force' intentionally.")
