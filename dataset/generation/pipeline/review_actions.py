"""Human review decisions applied to reviewed and approved JSONL records."""

from __future__ import annotations

from dataset.generation.config import GenerationConfig
from dataset.generation.pipeline.progress_manager import Progress, ProgressManager, RegenerationRequest
from dataset.generation.storage import (
    ApprovalMetadata,
    StoredExample,
    load_chunk,
    load_stage,
    upsert_chunk,
    utc_now,
    write_jsonl,
)

Decision = str


def apply_human_decision(
    config: GenerationConfig,
    progress: Progress,
    example_id: str,
    decision: Decision,
    reason: str = "",
) -> StoredExample:
    """Record Approve/Reject/Regenerate for one example and sync stage files."""

    if decision not in {"approved", "rejected", "regenerate"}:
        raise ValueError(f"Unsupported decision: {decision}")
    if decision in {"rejected", "regenerate"} and not reason.strip():
        raise ValueError("A reason is required for reject and regenerate")

    target: StoredExample | None = None
    chunk_id = ""
    for record in load_stage(config, "reviewed"):
        item = StoredExample.model_validate(record)
        if item.example.id == example_id:
            target = item
            chunk_id = item.metadata.generation.chunk_id
            break
    if target is None:
        raise ValueError(f"Example not found in reviewed stage: {example_id}")

    target.metadata.approval = ApprovalMetadata(
        status=decision,
        reason=reason.strip(),
        decided_at=utc_now(),
    )
    if decision == "regenerate":
        progress_manager = ProgressManager(config)
        progress_manager.queue_regeneration(
            progress,
            RegenerationRequest(
                example_id=example_id,
                chunk_id=chunk_id,
                reason=reason.strip(),
            ),
        )

    upsert_chunk(config, "reviewed", chunk_id, [target.model_dump(mode="json")])
    approved_path = config.approved_dir / f"{chunk_id}.jsonl"
    approved_records = [
        record
        for record in load_chunk(config, "approved", chunk_id)
        if record.get("example", {}).get("id") != example_id
    ]
    if decision == "approved":
        approved_records.append(target.model_dump(mode="json"))
    if approved_records or approved_path.exists():
        write_jsonl(approved_path, approved_records)

    reviewed_chunk = [StoredExample.model_validate(record) for record in load_chunk(config, "reviewed", chunk_id)]
    if reviewed_chunk and all(item.metadata.approval.status != "pending" for item in reviewed_chunk):
        chunk_status = "approved" if all(item.metadata.approval.status == "approved" for item in reviewed_chunk) else "completed"
        ProgressManager(config).mark_chunk(progress, chunk_id, chunk_status)
    ProgressManager(config).refresh_counts(progress)
    return target


def bulk_approve(
    config: GenerationConfig,
    progress: Progress,
    *,
    reason: str = "system auto-approved",
    only_claude_approved: bool = False,
    min_score: int | None = None,
) -> dict[str, int]:
    """Approve every pending reviewed example in one pass and sync approved files."""

    threshold = config.review.minimum_score if min_score is None else min_score
    reviewed = [StoredExample.model_validate(record) for record in load_stage(config, "reviewed")]
    approved_count = 0
    skipped = 0
    touched_chunks: set[str] = set()
    for item in reviewed:
        if item.metadata.approval.status != "pending":
            continue
        review = item.metadata.review
        if only_claude_approved and not (
            review is not None and review.approved and review.overall_score >= threshold
        ):
            skipped += 1
            continue
        item.metadata.approval = ApprovalMetadata(
            status="approved",
            reason=reason.strip(),
            decided_at=utc_now(),
        )
        chunk_id = item.metadata.generation.chunk_id
        upsert_chunk(config, "reviewed", chunk_id, [item.model_dump(mode="json")])
        touched_chunks.add(chunk_id)
        approved_count += 1

    manager = ProgressManager(config)
    for chunk_id in touched_chunks:
        chunk_reviewed = [
            StoredExample.model_validate(record)
            for record in load_chunk(config, "reviewed", chunk_id)
        ]
        approved_records = [
            item.model_dump(mode="json")
            for item in chunk_reviewed
            if item.metadata.approval.status == "approved"
        ]
        write_jsonl(config.approved_dir / f"{chunk_id}.jsonl", approved_records)
        chunk_status = (
            "approved"
            if chunk_reviewed
            and all(item.metadata.approval.status == "approved" for item in chunk_reviewed)
            else "completed"
        )
        manager.mark_chunk(progress, chunk_id, chunk_status)
    manager.refresh_counts(progress)
    return {"approved": approved_count, "skipped": skipped, "chunks": len(touched_chunks)}
