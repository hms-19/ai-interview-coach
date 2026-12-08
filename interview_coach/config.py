"""Configuration, adapter discovery, and model selection for the interview UI."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ADAPTERS_ROOT = PROJECT_ROOT / "training" / "outputs" / "adapters"
REPORTS_ROOT = PROJECT_ROOT / "training" / "outputs" / "reports"

load_dotenv(PROJECT_ROOT / ".env", override=False)

DEFAULT_MODEL = os.getenv("AI_INTERVIEW_MODEL", "Qwen/Qwen2.5-3B-Instruct")
PREFERRED_ADAPTER_RUN = "20261208_040537"
PREFERRED_ADAPTER_RUN_OLD = "20261207_081758"

LEVELS = ["Junior", "Mid-level", "Senior"]
DIFFICULTIES = ["Easy", "Medium", "Hard"]
LANGUAGES = ["English", "Burmese"]
INTERVIEW_CATEGORIES = [
    "Full-stack Development",
    "AI Engineering",
    "Generative AI",
    "RAG",
    "AI Agents",
    "Machine Learning",
    "Python",
    "System Design",
    "DevOps / MLOps",
    "Behavioral Interview",
    "Custom",
]

_CHECKPOINT_RE = re.compile(r"^(\d+)_adapters\.safetensors$")


class AdapterValidationError(ValueError):
    """Raised when an adapter directory or checkpoint cannot be used."""


@dataclass(frozen=True)
class AdapterRef:
    label: str
    adapter_dir: Path | None
    checkpoint: str | None = None
    run_id: str | None = None
    iteration: int | None = None
    is_base: bool = False


@dataclass(frozen=True)
class ModelSelection:
    model_name: str
    adapter_dir: Path | None
    checkpoint: str | None
    label: str
    run_id: str | None = None
    iteration: int | None = None

    @property
    def is_base(self) -> bool:
        return self.adapter_dir is None

    def cache_key(self) -> tuple[str, str | None, str | None]:
        directory = str(self.adapter_dir) if self.adapter_dir is not None else None
        return (self.model_name, directory, self.checkpoint)


@dataclass(frozen=True)
class GenerationSettings:
    temperature: float = 0.7
    top_p: float = 0.9
    max_tokens: int = 512


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        return default


DEFAULT_GENERATION = GenerationSettings(
    temperature=_env_float("AI_INTERVIEW_TEMPERATURE", 0.7),
    top_p=_env_float("AI_INTERVIEW_TOP_P", 0.9),
    max_tokens=_env_int("AI_INTERVIEW_MAX_TOKENS", 512),
)
EVALUATION_GENERATION = GenerationSettings(
    temperature=_env_float("AI_INTERVIEW_EVAL_TEMPERATURE", 0.2),
    top_p=_env_float("AI_INTERVIEW_EVAL_TOP_P", 0.9),
    max_tokens=_env_int("AI_INTERVIEW_EVAL_MAX_TOKENS", 1200),
)


def resolve_project_path(path: str | Path) -> Path:
    resolved = Path(path).expanduser()
    if not resolved.is_absolute():
        resolved = PROJECT_ROOT / resolved
    return resolved


def base_ref() -> AdapterRef:
    return AdapterRef(label="Base model (no adapter)", adapter_dir=None, is_base=True)


def scan_adapters(root: Path = ADAPTERS_ROOT) -> list[AdapterRef]:
    """Return base plus every final adapter and intermediate checkpoint."""

    refs: list[AdapterRef] = []
    if not root.exists():
        return refs

    for run_dir in sorted((p for p in root.iterdir() if p.is_dir()), key=lambda p: p.name, reverse=True):
        config_path = run_dir / "adapter_config.json"
        if not config_path.is_file():
            continue

        final_path = run_dir / "adapters.safetensors"
        if final_path.is_file():
            refs.append(
                AdapterRef(
                    label=f"{run_dir.name} · final",
                    adapter_dir=run_dir,
                    checkpoint=None,
                    run_id=run_dir.name,
                )
            )

        checkpoints = sorted(
            run_dir.glob("*_adapters.safetensors"),
            key=lambda p: p.name,
            reverse=True,
        )
        for checkpoint in checkpoints:
            match = _CHECKPOINT_RE.match(checkpoint.name)
            iteration = int(match.group(1)) if match else None
            suffix = f"checkpoint {iteration}" if iteration is not None else checkpoint.stem
            refs.append(
                AdapterRef(
                    label=f"{run_dir.name} · {suffix}",
                    adapter_dir=run_dir,
                    checkpoint=checkpoint.name,
                    run_id=run_dir.name,
                    iteration=iteration,
                )
            )
    return refs


def adapter_ref_from_path(path: str | Path, label: str | None = None) -> AdapterRef:
    resolved = resolve_project_path(path)
    if resolved.is_file():
        match = _CHECKPOINT_RE.match(resolved.name)
        iteration = int(match.group(1)) if match else None
        adapter_dir = resolved.parent
        checkpoint: str | None = resolved.name
    else:
        adapter_dir = resolved
        checkpoint = None
        iteration = None

    display = label or f"custom: {resolved}"
    run_id = adapter_dir.name if adapter_dir.parent == ADAPTERS_ROOT else None
    return AdapterRef(
        label=display,
        adapter_dir=adapter_dir,
        checkpoint=checkpoint,
        run_id=run_id,
        iteration=iteration,
    )


def selection_from_ref(ref: AdapterRef, model_name: str = DEFAULT_MODEL) -> ModelSelection:
    return ModelSelection(
        model_name=model_name,
        adapter_dir=ref.adapter_dir,
        checkpoint=ref.checkpoint,
        label=ref.label,
        run_id=ref.run_id,
        iteration=ref.iteration,
    )


def base_selection(model_name: str = DEFAULT_MODEL) -> ModelSelection:
    return selection_from_ref(base_ref(), model_name=model_name)


def initial_model_selection(model_name: str = DEFAULT_MODEL) -> ModelSelection:
    env_adapter = os.getenv("AI_INTERVIEW_ADAPTER")
    if env_adapter:
        return selection_from_ref(adapter_ref_from_path(env_adapter), model_name=model_name)

    refs = scan_adapters()
    preferred = next(
        (ref for ref in refs if ref.run_id == PREFERRED_ADAPTER_RUN and ref.checkpoint is None),
        None,
    )
    if preferred is not None:
        return selection_from_ref(preferred, model_name=model_name)
    if refs:
        return selection_from_ref(refs[0], model_name=model_name)
    return base_selection(model_name=model_name)


def validate_adapter(ref: AdapterRef | ModelSelection) -> tuple[Path, Path]:
    """Validate adapter files without modifying them and return (config, weights)."""

    if ref.adapter_dir is None:
        raise AdapterValidationError("Base model selection has no adapter to validate.")

    adapter_dir = Path(ref.adapter_dir)
    if not adapter_dir.is_dir():
        raise AdapterValidationError(f"Adapter directory not found: {adapter_dir}")

    config_path = adapter_dir / "adapter_config.json"
    if not config_path.is_file():
        raise AdapterValidationError(f"Missing adapter_config.json in {adapter_dir}")

    weights_name = ref.checkpoint or "adapters.safetensors"
    weights_path = adapter_dir / weights_name
    if not weights_path.is_file():
        raise AdapterValidationError(f"Missing adapter weights: {weights_path}")
    if weights_path.suffix != ".safetensors":
        raise AdapterValidationError(f"Adapter weights must be a .safetensors file: {weights_path}")

    return config_path, weights_path


def load_validation_losses(run_id: str | None) -> list[tuple[int, float]]:
    if not run_id:
        return []
    report_path = REPORTS_ROOT / f"training_run_{run_id}.json"
    if not report_path.is_file():
        return []
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return []

    entries = report.get("metrics", {}).get("validation_loss", [])
    losses: list[tuple[int, float]] = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        loss = entry.get("loss")
        iteration = entry.get("iteration")
        if isinstance(loss, (int, float)) and isinstance(iteration, int):
            losses.append((iteration, float(loss)))
    return losses
