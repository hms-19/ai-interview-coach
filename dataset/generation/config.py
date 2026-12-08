"""Configuration loading, validation, and path resolution for the generation agent."""

from __future__ import annotations

import hashlib
import json
import os
from functools import cached_property
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field, model_validator

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_ROOT = PROJECT_ROOT / "dataset"
DEFAULT_CONFIG_PATH = DATASET_ROOT / "generation_config.yaml"

LEVELS = ("junior", "mid", "senior")
QUESTION_TYPES = (
    "opening",
    "behavioral",
    "conceptual",
    "practical",
    "troubleshooting",
    "system_design",
    "multi_turn",
)
CANDIDATE_QUALITIES = ("weak", "partial", "good", "strong", "excellent")


class ProjectSettings(BaseModel):
    target_examples: int = Field(gt=0)


class ScopeSettings(BaseModel):
    role: str = "AI Engineer"


class GenerationSettings(BaseModel):
    chunk_size: int = Field(default=10, gt=0)
    max_retries: int = Field(default=3, ge=0)
    reference_examples_per_chunk: int = Field(default=5, ge=0)
    random_seed: int = 42
    temperature: float = Field(default=0.8, ge=0.0, le=2.0)
    max_tokens: int = Field(default=32000, gt=0)


class AnthropicSettings(BaseModel):
    model: str = ""


class ReviewSettings(BaseModel):
    minimum_score: int = Field(default=8, ge=1, le=10)
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)


class LimitSettings(BaseModel):
    max_examples_per_run: int = Field(default=30, gt=0)
    max_chunks_per_run: int = Field(default=3, gt=0)
    max_reviews_per_run: int = Field(default=30, gt=0)


class DuplicateSettings(BaseModel):
    similarity_threshold: float = Field(default=0.85, ge=0.0, le=1.0)


class GenerationConfig(BaseModel):
    project: ProjectSettings
    scope: ScopeSettings = Field(default_factory=ScopeSettings)
    generation: GenerationSettings = Field(default_factory=GenerationSettings)
    anthropic: AnthropicSettings = Field(default_factory=AnthropicSettings)
    levels: dict[str, int]
    topics: dict[str, int]
    question_types: dict[str, int]
    candidate_quality: dict[str, int]
    review: ReviewSettings = Field(default_factory=ReviewSettings)
    limits: LimitSettings = Field(default_factory=LimitSettings)
    duplicate: DuplicateSettings = Field(default_factory=DuplicateSettings)
    anthropic_api_key: str = ""
    anthropic_model: str = ""

    @model_validator(mode="after")
    def validate_distributions(self) -> GenerationConfig:
        target = self.project.target_examples
        for name, distribution in (
            ("levels", self.levels),
            ("topics", self.topics),
            ("question_types", self.question_types),
            ("candidate_quality", self.candidate_quality),
        ):
            total = sum(distribution.values())
            if total != target:
                raise ValueError(
                    f"{name} totals {total}, but project.target_examples is {target}"
                )
            if any(count < 0 for count in distribution.values()):
                raise ValueError(f"{name} contains negative counts")
        if set(self.levels) != set(LEVELS):
            raise ValueError(f"levels must contain exactly {list(LEVELS)}")
        if set(self.question_types) != set(QUESTION_TYPES):
            raise ValueError(f"question_types must contain exactly {list(QUESTION_TYPES)}")
        if set(self.candidate_quality) != set(CANDIDATE_QUALITIES):
            raise ValueError(
                f"candidate_quality must contain exactly {list(CANDIDATE_QUALITIES)}"
            )
        if not self.topics or any(not topic.strip() for topic in self.topics):
            raise ValueError("topics must contain non-empty topic names")
        return self

    @property
    def plan_path(self) -> Path:
        return DATASET_ROOT / "generation_plan.json"

    @property
    def progress_path(self) -> Path:
        return DATASET_ROOT / "generation_progress.json"

    @property
    def seeds_path(self) -> Path:
        return DATASET_ROOT / "seeds" / "seed_examples.jsonl"

    @property
    def raw_dir(self) -> Path:
        return DATASET_ROOT / "generated" / "raw"

    @property
    def validated_dir(self) -> Path:
        return DATASET_ROOT / "generated" / "validated"

    @property
    def reviewed_dir(self) -> Path:
        return DATASET_ROOT / "generated" / "reviewed"

    @property
    def approved_dir(self) -> Path:
        return DATASET_ROOT / "generated" / "approved"

    @cached_property
    def plan_fingerprint(self) -> str:
        payload: dict[str, Any] = {
            "target_examples": self.project.target_examples,
            "chunk_size": self.generation.chunk_size,
            "random_seed": self.generation.random_seed,
            "role": self.scope.role,
            "levels": self.levels,
            "topics": self.topics,
            "question_types": self.question_types,
            "candidate_quality": self.candidate_quality,
        }
        serialized = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(serialized.encode("utf-8")).hexdigest()[:16]


def load_config(path: Path | None = None) -> GenerationConfig:
    """Load YAML configuration and resolve Claude credentials from the environment."""

    config_path = path or DEFAULT_CONFIG_PATH
    if not config_path.exists():
        raise FileNotFoundError(f"Generation config not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Generation config must be a YAML mapping: {config_path}")
    load_dotenv(PROJECT_ROOT / ".env", override=False)
    anthropic_section = raw.get("anthropic") or {}
    if not isinstance(anthropic_section, dict):
        raise ValueError("anthropic must be a YAML mapping")
    raw["anthropic_api_key"] = os.getenv("ANTHROPIC_API_KEY", "")
    raw["anthropic_model"] = os.getenv("ANTHROPIC_MODEL", "") or anthropic_section.get("model", "")
    return GenerationConfig.model_validate(raw)
