"""Prepare human-approved examples into normalized, training-ready JSONL.

Milestone 2: read ``dataset/generated/approved`` records, keep only explicit
human approvals, validate conversation integrity, drop duplicates, and emit a
normalized ``training/data/prepared.jsonl`` plus a preparation report.

This module never downloads a model and never starts training.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from dataset.generation.schemas.interview_example import InterviewExample, normalize_text, render_messages
from dataset.generation.storage import StoredExample, read_jsonl, write_jsonl, utc_now

from training.config import TrainingConfig, load_training_config


@dataclass
class PreparationResult:
    report: dict[str, Any]
    prepared_records: list[dict[str, Any]] = field(default_factory=list)


def _parse_error_id(raw: dict[str, Any]) -> str | None:
    example = raw.get("example")
    if isinstance(example, dict):
        value = example.get("id")
        return str(value) if value is not None else None
    return None


def load_approved_records(directory: Path) -> tuple[list[StoredExample], list[dict[str, Any]]]:
    """Load and schema-validate every approved JSONL record in a directory."""

    records: list[StoredExample] = []
    parse_errors: list[dict[str, Any]] = []
    if not directory.exists():
        return records, parse_errors
    for path in sorted(directory.glob("*.jsonl")):
        try:
            raw_records = read_jsonl(path)
        except Exception as exc:
            parse_errors.append({"file": str(path), "error": str(exc)})
            continue
        for line_number, raw in enumerate(raw_records, start=1):
            try:
                records.append(StoredExample.model_validate(raw))
            except Exception as exc:
                parse_errors.append(
                    {
                        "file": str(path),
                        "line": line_number,
                        "id": _parse_error_id(raw),
                        "error": str(exc),
                    }
                )
    return records, parse_errors


def _messages_hash(example: InterviewExample) -> str:
    payload = "\n".join(normalize_text(message.content) for message in example.messages)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _messages_match_turns(example: InterviewExample) -> bool:
    try:
        expected = render_messages(example)
    except Exception:
        return False
    if len(expected) != len(example.messages):
        return False
    return all(
        left.role == right.role and left.content == right.content
        for left, right in zip(expected, example.messages)
    )


def validate_record(
    stored: StoredExample,
    config: TrainingConfig,
) -> tuple[list[str], bool]:
    """Return blocking issues and whether stored messages match the turns."""

    issues: list[str] = []
    example = stored.example
    if not example.messages:
        issues.append("missing conversation messages")
        return issues, False

    roles = [message.role for message in example.messages]
    if "system" not in roles:
        issues.append("missing system message")
    if "user" not in roles:
        issues.append("no candidate (user) message")
    assistents = [message for message in example.messages if message.role == "assistant"]
    if not assistents:
        issues.append("no interviewer (assistant) target")
    if any(message.role == "assistant" and not message.content.strip() for message in example.messages):
        issues.append("empty assistant target")

    for index, turn in enumerate(example.turns, start=1):
        score = turn.evaluation.score
        if not (config.dataset.min_score <= score <= config.dataset.max_score):
            issues.append(f"turn {index} score {score} outside {config.dataset.min_score}-{config.dataset.max_score}")

    consistent = _messages_match_turns(example)
    if not consistent:
        issues.append("messages differ from turns (using stored messages)")
    return issues, consistent


def _distribution(values: Iterable[str]) -> dict[str, int]:
    return dict(sorted(Counter(values).items()))


def prepare_dataset(config: TrainingConfig) -> PreparationResult:
    stored_records, parse_errors = load_approved_records(config.dataset.approved_dir)

    status_counts: Counter[str] = Counter(stored.metadata.approval.status for stored in stored_records)
    total_found = len(stored_records) + len(parse_errors)

    approved: list[StoredExample] = []
    for stored in stored_records:
        if config.dataset.require_human_approval and stored.metadata.approval.status != "approved":
            continue
        approved.append(stored)

    invalid: list[dict[str, Any]] = []
    eligible_stored: list[StoredExample] = []
    consistency_matches = 0
    for stored in approved:
        issues, consistent = validate_record(stored, config)
        if consistent:
            consistency_matches += 1
        blocking = [issue for issue in issues if "messages differ from turns" not in issue]
        if blocking:
            invalid.append({"id": stored.example.id, "issues": blocking})
            continue
        eligible_stored.append(stored)

    duplicates: list[dict[str, str]] = []
    seen: dict[str, str] = {}
    unique_stored: list[StoredExample] = []
    for stored in eligible_stored:
        digest = _messages_hash(stored.example)
        if digest in seen:
            duplicates.append({"id": stored.example.id, "duplicate_of": seen[digest]})
            continue
        seen[digest] = stored.example.id
        unique_stored.append(stored)

    prepared_records = [
        {
            "id": stored.example.id,
            "messages": [
                {"role": message.role, "content": message.content}
                for message in stored.example.messages
            ],
        }
        for stored in unique_stored
    ]

    report: dict[str, Any] = {
        "generated_at": utc_now(),
        "approved_dir": str(config.dataset.approved_dir),
        "counts": {
            "total_found": total_found,
            "approved": len(approved),
            "rejected": status_counts.get("rejected", 0),
            "pending": status_counts.get("pending", 0),
            "regenerate": status_counts.get("regenerate", 0),
            "invalid": len(invalid),
            "duplicates": len(duplicates),
            "parse_errors": len(parse_errors),
            "excluded": total_found - len(unique_stored),
            "eligible": len(unique_stored),
        },
        "consistency": {
            "messages_match_turns": consistency_matches,
            "messages_differ_from_turns": len(approved) - consistency_matches,
        },
        "distributions": {
            "topic": _distribution(stored.example.topic for stored in unique_stored),
            "level": _distribution(stored.example.level for stored in unique_stored),
            "question_type": _distribution(stored.example.question_type for stored in unique_stored),
            "candidate_quality": _distribution(stored.example.candidate_quality for stored in unique_stored),
            "turns": _distribution(str(len(stored.example.turns)) for stored in unique_stored),
        },
        "invalid_examples": invalid,
        "duplicates": duplicates,
        "parse_errors": parse_errors,
    }
    return PreparationResult(report=report, prepared_records=prepared_records)


def write_preparation(config: TrainingConfig, result: PreparationResult) -> tuple[Path, Path]:
    config.dataset.output_dir.mkdir(parents=True, exist_ok=True)
    config.reports_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(config.prepared_path, result.prepared_records)
    report_path = config.reports_dir / "preparation_report.json"
    report_path.write_text(json.dumps(result.report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return config.prepared_path, report_path


def _print_summary(report: dict[str, Any], prepared_path: Path, report_path: Path) -> None:
    counts = report["counts"]
    print("Dataset preparation summary")
    print(f"  total found      : {counts['total_found']}")
    print(f"  approved         : {counts['approved']}")
    print(f"  rejected         : {counts['rejected']}")
    print(f"  pending          : {counts['pending']}")
    print(f"  invalid          : {counts['invalid']}")
    print(f"  duplicates       : {counts['duplicates']}")
    print(f"  parse errors     : {counts['parse_errors']}")
    print(f"  excluded         : {counts['excluded']}")
    print(f"  TRAINING ELIGIBLE: {counts['eligible']}")
    consistency = report["consistency"]
    print(
        f"  messages/turns   : {consistency['messages_match_turns']} match, "
        f"{consistency['messages_differ_from_turns']} differ"
    )
    print(f"  prepared jsonl   : {prepared_path}")
    print(f"  report           : {report_path}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prepare human-approved examples for training")
    parser.add_argument("--config", type=Path, default=None, help="Path to training config YAML")
    args = parser.parse_args(argv)

    config = load_training_config(args.config)
    result = prepare_dataset(config)
    prepared_path, report_path = write_preparation(config, result)
    _print_summary(result.report, prepared_path, report_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
