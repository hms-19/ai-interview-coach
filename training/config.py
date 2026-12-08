"""Typed training configuration loading and path resolution."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, model_validator

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent / "config.yaml"


class ModelSettings(BaseModel):
    name: str = "Qwen/Qwen2.5-3B-Instruct"
    revision: str | None = None
    # MLX-LM has no runtime `load_in_4bit` switch. Quantization comes from the
    # model repository itself, so 4-bit training requires an explicit
    # pre-quantized repo (or a model converted with `mlx_lm.convert`).
    quantized_name: str | None = None
    max_sequence_length: int = Field(default=2048, gt=0)
    load_in_4bit: bool = False


class TrainingSettings(BaseModel):
    backend: str = "auto"
    method: str = "lora"
    optimizer: Literal["adam", "adamw", "muon", "sgd", "adafactor"] = "adamw"
    epochs: int = Field(default=2, gt=0)
    batch_size: int = Field(default=1, gt=0)
    gradient_accumulation_steps: int = Field(default=4, gt=0)
    learning_rate: float = Field(default=2e-4, gt=0.0)
    warmup_ratio: float = Field(default=0.05, ge=0.0, le=1.0)
    weight_decay: float = Field(default=0.01, ge=0.0)
    random_seed: int = 42
    max_iters: int | None = Field(default=None, gt=0)
    steps_per_report: int = Field(default=10, gt=0)
    steps_per_eval: int = Field(default=50, gt=0)
    save_every: int = Field(default=50, gt=0)
    grad_checkpoint: bool = True


class LoraSettings(BaseModel):
    rank: int = Field(default=16, gt=0)
    alpha: int = Field(default=16, gt=0)
    dropout: float = Field(default=0.05, ge=0.0, le=1.0)
    num_layers: int = Field(default=16, gt=0)


class DatasetSettings(BaseModel):
    approved_dir: Path = PROJECT_ROOT / "dataset" / "generated" / "approved"
    require_human_approval: bool = True
    min_score: int = Field(default=1, ge=1)
    max_score: int = Field(default=10, le=10)
    output_dir: Path = PROJECT_ROOT / "training" / "data"


class SplitSettings(BaseModel):
    train_ratio: float = Field(default=0.8, gt=0.0, lt=1.0)
    validation_ratio: float = Field(default=0.1, gt=0.0, lt=1.0)
    test_ratio: float = Field(default=0.1, gt=0.0, lt=1.0)
    random_seed: int = 42

    @model_validator(mode="after")
    def validate_ratios(self) -> SplitSettings:
        total = self.train_ratio + self.validation_ratio + self.test_ratio
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"split ratios must sum to 1.0, got {total}")
        return self


class EvaluationSettings(BaseModel):
    enabled: bool = True
    compare_with_base_model: bool = True


class OutputSettings(BaseModel):
    directory: Path = PROJECT_ROOT / "training" / "outputs"
    save_adapter: bool = True
    save_checkpoints: bool = True


class TrainingConfig(BaseModel):
    model: ModelSettings = Field(default_factory=ModelSettings)
    training: TrainingSettings = Field(default_factory=TrainingSettings)
    lora: LoraSettings = Field(default_factory=LoraSettings)
    dataset: DatasetSettings = Field(default_factory=DatasetSettings)
    split: SplitSettings = Field(default_factory=SplitSettings)
    evaluation: EvaluationSettings = Field(default_factory=EvaluationSettings)
    output: OutputSettings = Field(default_factory=OutputSettings)

    @property
    def prepared_path(self) -> Path:
        return self.dataset.output_dir / "prepared.jsonl"

    @property
    def manifest_path(self) -> Path:
        return self.dataset.output_dir / "split_manifest.json"

    @property
    def reports_dir(self) -> Path:
        return self.output.directory / "reports"


def _resolve(path: Path) -> Path:
    return path if path.is_absolute() else (PROJECT_ROOT / path)


def load_training_config(path: Path | None = None) -> TrainingConfig:
    """Load and validate the training YAML, resolving relative paths."""

    config_path = path or DEFAULT_CONFIG_PATH
    if not config_path.exists():
        raise FileNotFoundError(f"Training config not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Training config must be a YAML mapping: {config_path}")
    config = TrainingConfig.model_validate(raw)
    config.dataset.approved_dir = _resolve(config.dataset.approved_dir)
    config.dataset.output_dir = _resolve(config.dataset.output_dir)
    config.output.directory = _resolve(config.output.directory)
    return config
