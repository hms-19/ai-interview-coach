"""Create reproducible, group-aware train/validation/test splits.

Milestone 2: consume ``prepared.jsonl`` from ``training.prepare_dataset`` and
split it with a fixed seed. Related examples (regenerations, shared parent IDs,
or the same opening question) always land in the same split to prevent leakage.

This module never downloads a model and never starts training.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

from dataset.generation.schemas.interview_example import normalize_text
from dataset.generation.storage import StoredExample, read_jsonl, write_jsonl, utc_now

from training.config import TrainingConfig, load_training_config
from training.prepare_dataset import load_approved_records

SPLIT_FILES = {"train": "train", "validation": "valid", "test": "test"}
SPLIT_ORDER = ("train", "validation", "test")


class UnionFind:
    """Minimal union-find for grouping related examples."""

    def __init__(self) -> None:
        self._parent: dict[str, str] = {}

    def add(self, item: str) -> None:
        self._parent.setdefault(item, item)

    def find(self, item: str) -> str:
        self.add(item)
        root = item
        while self._parent[root] != root:
            root = self._parent[root]
        while self._parent[item] != root:
            self._parent[item], item = root, self._parent[item]
        return root

    def union(self, left: str, right: str) -> None:
        root_left, root_right = self.find(left), self.find(right)
        if root_left != root_right:
            self._parent[root_right] = root_left

    def __contains__(self, item: str) -> bool:
        return item in self._parent


def _scenario_key(stored: StoredExample) -> str:
    if stored.example.turns:
        return normalize_text(stored.example.turns[0].question)
    for message in stored.example.messages:
        if message.role == "assistant":
            return normalize_text(message.content[:200])
    return stored.example.id


def group_records(
    ids: Iterable[str],
    stored_by_id: dict[str, StoredExample],
) -> list[list[str]]:
    """Group related example IDs so they cannot span multiple splits."""

    ids = list(ids)
    union = UnionFind()
    for example_id in ids:
        union.add(example_id)

    for example_id in ids:
        stored = stored_by_id.get(example_id)
        if stored is None:
            continue
        parent_id = stored.metadata.generation.parent_id
        if parent_id and parent_id in union:
            union.union(example_id, parent_id)
        for entry in stored.metadata.regeneration_history:
            if entry.source_id in union:
                union.union(example_id, entry.source_id)

    by_question: dict[str, list[str]] = defaultdict(list)
    for example_id in ids:
        stored = stored_by_id.get(example_id)
        if stored is not None:
            by_question[_scenario_key(stored)].append(example_id)
    for group in by_question.values():
        anchor = group[0]
        for other in group[1:]:
            union.union(anchor, other)

    groups: dict[str, list[str]] = defaultdict(list)
    for example_id in ids:
        groups[union.find(example_id)].append(example_id)
    grouped = list(groups.values())
    grouped.sort(key=lambda group: group[0])
    return grouped


def assign_splits(
    groups: list[list[str]],
    ratios: dict[str, float],
    seed: int,
) -> dict[str, str]:
    """Assign whole groups to splits using seeded shuffle and quotas."""

    total = sum(len(group) for group in groups)
    quotas = {name: int(total * ratios[name]) for name in ("train", "validation")}
    quotas["test"] = total - quotas["train"] - quotas["validation"]

    shuffled = list(groups)
    random.Random(seed).shuffle(shuffled)

    remaining = dict(quotas)
    assignment: dict[str, str] = {}
    for group in shuffled:
        target = max(SPLIT_ORDER, key=lambda name: (remaining[name], -SPLIT_ORDER.index(name)))
        for example_id in group:
            assignment[example_id] = target
        remaining[target] -= len(group)
    return assignment


def _distribution(values: Iterable[str]) -> dict[str, int]:
    return dict(sorted(Counter(values).items()))


def _content_hash(record: dict[str, Any]) -> str:
    payload = "\n".join(normalize_text(message["content"]) for message in record["messages"])
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def split_dataset(config: TrainingConfig) -> dict[str, Any]:
    if not config.prepared_path.exists():
        raise FileNotFoundError(
            f"Prepared dataset not found: {config.prepared_path}. "
            "Run `python -m training.prepare_dataset` first."
        )
    prepared = read_jsonl(config.prepared_path)
    messages_by_id = {record["id"]: record["messages"] for record in prepared}
    ids = [record["id"] for record in prepared]

    stored_by_id = {
        stored.example.id: stored for stored in load_approved_records(config.dataset.approved_dir)[0]
    }
    groups = group_records(ids, stored_by_id)

    ratios = {
        "train": config.split.train_ratio,
        "validation": config.split.validation_ratio,
        "test": config.split.test_ratio,
    }
    assignment = assign_splits(groups, ratios, config.split.random_seed)

    data_dir = config.dataset.output_dir
    data_dir.mkdir(parents=True, exist_ok=True)
    split_records: dict[str, list[dict[str, Any]]] = {name: [] for name in SPLIT_ORDER}
    for example_id in ids:
        split_name = assignment[example_id]
        split_records[split_name].append({"id": example_id, "messages": messages_by_id[example_id]})

    for split_name, filename in SPLIT_FILES.items():
        write_jsonl(data_dir / f"{filename}.jsonl", split_records[split_name])
    write_jsonl(data_dir / "validation.jsonl", split_records["validation"])

    hash_to_split: dict[str, str] = {}
    leaks: list[dict[str, str]] = []
    for split_name, records in split_records.items():
        for record in records:
            digest = _content_hash(record)
            previous = hash_to_split.get(digest)
            if previous is not None and previous != split_name:
                leaks.append({"id": record["id"], "split": split_name, "also_in": previous})
            else:
                hash_to_split[digest] = split_name

    groups_by_split: dict[str, int] = Counter(assignment.values())
    manifest = {
        "generated_at": utc_now(),
        "source": str(config.prepared_path),
        "seed": config.split.random_seed,
        "ratios": ratios,
        "totals": {name: len(split_records[name]) for name in SPLIT_ORDER},
        "groups": {name: groups_by_split.get(name, 0) for name in SPLIT_ORDER},
        "splits": {
            name: {
                "count": len(split_records[name]),
                "ids": [record["id"] for record in split_records[name]],
            }
            for name in SPLIT_ORDER
        },
    }
    config.manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    report: dict[str, Any] = {
        "generated_at": utc_now(),
        "seed": config.split.random_seed,
        "totals": {name: len(split_records[name]) for name in SPLIT_ORDER},
        "leaks": leaks,
        "distributions": {},
    }
    for split_name in SPLIT_ORDER:
        examples = [stored_by_id[record["id"]] for record in split_records[split_name] if record["id"] in stored_by_id]
        report["distributions"][split_name] = {
            "topic": _distribution(stored.example.topic for stored in examples),
            "level": _distribution(stored.example.level for stored in examples),
            "question_type": _distribution(stored.example.question_type for stored in examples),
            "candidate_quality": _distribution(stored.example.candidate_quality for stored in examples),
        }
    config.reports_dir.mkdir(parents=True, exist_ok=True)
    report_path = config.reports_dir / "split_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {"manifest": manifest, "report": report, "report_path": report_path}


def _print_summary(result: dict[str, Any], config: TrainingConfig) -> None:
    manifest = result["manifest"]
    print("Split summary")
    for name in SPLIT_ORDER:
        print(f"  {name:<10}: {manifest['totals'][name]:>3} examples ({manifest['groups'][name]} groups)")
    print(f"  leaks       : {len(result['report']['leaks'])}")
    print(f"  data dir    : {config.dataset.output_dir}")
    print(f"  manifest    : {config.manifest_path}")
    print(f"  report      : {result['report_path']}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Create reproducible train/validation/test splits")
    parser.add_argument("--config", type=Path, default=None, help="Path to training config YAML")
    args = parser.parse_args(argv)

    config = load_training_config(args.config)
    result = split_dataset(config)
    _print_summary(result, config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
