"""Command-line interface for the dataset generation pipeline."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from dataset.generation.config import DEFAULT_CONFIG_PATH, load_config
from dataset.generation.pipeline.orchestrator import Orchestrator
from dataset.generation.pipeline.review_actions import bulk_approve

logger = logging.getLogger("dataset.generation")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate and review AI interview training data")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH, help="Path to generation_config.yaml")
    commands = parser.add_subparsers(dest="command", required=True)

    plan = commands.add_parser("plan", help="Create the balanced generation plan")
    plan.add_argument("--force", action="store_true", help="Replace existing progress after review")

    generate = commands.add_parser("generate", help="Generate the next pending chunks")
    generate.add_argument("--chunks", type=int, help="Number of chunks to generate")
    generate.add_argument("--yes", action="store_true", help="Skip the API spending confirmation")

    review = commands.add_parser("review", help="Run Claude review on pending examples")
    review.add_argument("--max-examples", type=int, help="Maximum examples to review in this run")

    commands.add_parser("status", help="Show generation progress")

    retry = commands.add_parser("retry", help="Regenerate queued and previously failed examples")
    retry.add_argument("--max-examples", type=int, help="Maximum examples to retry in this run")

    approve = commands.add_parser("approve", help="Bulk approve every reviewed example")
    approve.add_argument("--reason", default="system auto-approved", help="Approval reason recorded in metadata")
    approve.add_argument(
        "--claude-approved-only",
        action="store_true",
        help="Only approve examples whose Claude review passed the threshold",
    )
    approve.add_argument("--min-score", type=int, help="Minimum Claude score for --claude-approved-only")
    return parser


def confirm_generation(estimate: dict[str, object], skip: bool) -> bool:
    logger.info("Generation request:")
    logger.info("Target examples: %s", estimate["examples"])
    logger.info("Chunks: %s", estimate["chunks"])
    logger.info("Estimated API calls: %s generation + %s review", estimate["generation_api_calls"], estimate["review_api_calls"])
    logger.info("Maximum generation API calls with retries: %s", estimate["max_generation_api_calls"])
    if skip:
        return True
    try:
        return input("Proceed? [y/N] ").strip().lower() in {"y", "yes"}
    except EOFError:
        return False


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
    args = build_parser().parse_args(argv)
    config = load_config(args.config)
    orchestrator = Orchestrator(config)

    if args.command == "plan":
        summary = orchestrator.plan(force=args.force)
        logger.info("Plan: %s examples in %s chunks", summary["target_examples"], summary["chunks"])
        logger.info("Topics: %s", summary["topics"])
        return 0

    if args.command == "generate":
        estimate = orchestrator.estimate(args.chunks)
        if estimate["chunks"] <= 0:
            logger.info("Nothing to generate within configured run limits")
            return 0
        if not confirm_generation(estimate, args.yes):
            logger.info("Cancelled")
            return 0
        stats = orchestrator.generate(args.chunks)
        logger.info(
            "Chunks: %s | Valid: %s | Invalid: %s | Duplicate: %s",
            stats["processed_chunks"],
            stats["valid"],
            stats["invalid"],
            stats["duplicate"],
        )
        return 0

    if args.command == "review":
        stats = orchestrator.review(args.max_examples)
        logger.info(
            "Reviewed: %s | Claude approved: %s | Chunks: %s",
            stats["reviewed"],
            stats["claude_approved"],
            stats["chunks"],
        )
        return 0

    if args.command == "retry":
        stats = orchestrator.retry(args.max_examples)
        logger.info(
            "Reset chunks: %s | Regenerated: %s | Failed: %s",
            stats["reset_chunks"],
            stats["regenerated"],
            stats["failed"],
        )
        return 0

    if args.command == "approve":
        stats = bulk_approve(
            config,
            orchestrator.progress_manager.load(),
            reason=args.reason,
            only_claude_approved=args.claude_approved_only,
            min_score=args.min_score,
        )
        logger.info(
            "Approved: %s | Skipped: %s | Chunks: %s",
            stats["approved"],
            stats["skipped"],
            stats["chunks"],
        )
        return 0

    if args.command == "status":
        status = orchestrator.status()
        for key, value in status.items():
            logger.info("%s: %s", key, value)
        return 0

    raise AssertionError(f"Unhandled command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
