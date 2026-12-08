"""Train (or dry-run) the interview-coach LoRA adapter.

MLX-LM backend for Apple Silicon. This module never starts a training job
unless executed without ``--dry-run``.

MLX-LM semantics verified against the installed version (0.32.2):

* ``--iters`` is the number of training iterations (batches), not optimizer
  updates. The data iterator loops forever, so ``iters`` is decoupled from
  epochs. Use ``steps_per_epoch * epochs`` to approximate epoch coverage.
* ``--grad-accumulation-steps`` only changes optimizer update frequency
  (an update happens every N iterations). It must never divide ``--iters``.
* LoRA ``rank``/``dropout``/``scale`` have no dedicated CLI flags; they are
  read from a YAML config passed with ``-c``/``--config`` under
  ``lora_parameters`` (``scale`` is MLX's name for LoRA alpha).
* There is no runtime ``load_in_4bit`` flag. Precision is a property of the
  model repository (pre-quantized repo or ``mlx_lm.convert``).
"""

from __future__ import annotations

import argparse
import json
import platform
import re
import shlex
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from training.config import PROJECT_ROOT, TrainingConfig, load_training_config

REQUIRED_SPLIT_FILES = ("train.jsonl", "valid.jsonl", "test.jsonl")
MANIFEST_FILE = "split_manifest.json"
_SPLIT_TO_MANIFEST_KEY = {
    "train.jsonl": "train",
    "valid.jsonl": "validation",
    "test.jsonl": "test",
}
_QUANTIZED_HINTS = ("4bit", "4-bit", "q4", "8bit", "8-bit", "q8", "quantized")

_TRAIN_LOSS_RE = re.compile(r"Train loss\s+([0-9]+(?:\.[0-9]+)?)")
_VAL_LOSS_RE = re.compile(r"Val loss\s+([0-9]+(?:\.[0-9]+)?)")
# MLX-LM >= 0.3x prints a table:
#    iter   train_loss     tok/s     tokens
#      10    2.500 ▼      1234    12.3k
#      10    val 2.250    1.00s
_TABLE_TRAIN_RE = re.compile(r"^\s*([0-9]+)\s+([0-9]+(?:\.[0-9]+)?)\s+[▼▲]")
_TABLE_VAL_RE = re.compile(r"^\s*([0-9]+)\s+val\s+([0-9]+(?:\.[0-9]+)?)")
_RANK_RE = re.compile(r"rank\s+([0-9]+)")
_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_ITER_RE = re.compile(r"\b([0-9]+)\b")


class TrainingConfigError(ValueError):
    """Raised when the training config cannot be mapped onto MLX-LM."""


def detect_hardware() -> dict[str, Any]:
    info: dict[str, Any] = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": sys.version.split()[0],
    }
    try:
        import torch

        info["torch"] = getattr(torch, "__version__", "unknown")
        info["mps_available"] = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
        info["cuda_available"] = bool(torch.cuda.is_available())
    except Exception as exc:
        info["torch"] = f"unavailable ({exc})"
        info["mps_available"] = False
        info["cuda_available"] = False
    try:
        import mlx.core as mx

        info["mlx"] = getattr(mx, "__version__", "unknown")
    except Exception as exc:
        info["mlx"] = f"unavailable ({exc})"
    try:
        import mlx_lm

        info["mlx_lm"] = getattr(mlx_lm, "__version__", "unknown")
    except Exception as exc:
        info["mlx_lm"] = f"unavailable ({exc})"
    return info


def select_backend(config: TrainingConfig, hardware: dict[str, Any]) -> str:
    requested = config.training.backend.lower()
    if requested == "mlx":
        return "mlx"
    if requested in {"transformers", "unsloth", "pytorch"}:
        if not hardware.get("cuda_available"):
            raise RuntimeError(
                f"backend '{requested}' requested but CUDA is not available on this machine. "
                "Use backend 'mlx' on Apple Silicon."
            )
        return requested
    if requested != "auto":
        raise TrainingConfigError(f"Unsupported backend: {config.training.backend}")
    if hardware.get("cuda_available"):
        return "transformers"
    if hardware.get("machine") == "arm64" and not str(hardware.get("mlx", "")).startswith("unavailable"):
        return "mlx"
    raise RuntimeError("No supported training backend detected (need CUDA+torch or Apple Silicon+mlx_lm).")


def resolve_model(config: TrainingConfig) -> dict[str, Any]:
    """Resolve the model repo actually loaded by MLX and report its precision.

    MLX-LM loads whatever precision the repository provides. ``load_in_4bit``
    is a Transformers-style flag with no MLX-LM equivalent, so requesting it
    without a pre-quantized repo is a configuration error, never a silent
    no-op.
    """

    model = config.model
    source = model.quantized_name or model.name
    info: dict[str, Any] = {
        "name": model.name,
        "quantized_name": model.quantized_name,
        "source": source,
        "revision": model.revision,
        "max_sequence_length": model.max_sequence_length,
        "load_in_4bit": model.load_in_4bit,
        "load_in_4bit_applied": False,
        "precision": "unquantized",
        "quantization": None,
    }

    if model.quantized_name:
        info.update(
            load_in_4bit_applied=True,
            precision="quantized",
            quantization="pre-quantized MLX model",
        )
        return info

    if model.load_in_4bit:
        if any(hint in model.name.lower() for hint in _QUANTIZED_HINTS):
            info.update(
                load_in_4bit_applied=True,
                precision="quantized",
                quantization="pre-quantized MLX model",
            )
            return info
        raise TrainingConfigError(
            "model.load_in_4bit=true, but MLX-LM has no runtime 4-bit flag and "
            f"'{model.name}' is not a quantized repository. Set model.quantized_name "
            "to a pre-quantized MLX repo (e.g. "
            "'mlx-community/Qwen2.5-3B-Instruct-4bit') or set "
            "model.load_in_4bit=false to train LoRA in the model's native precision."
        )

    return info


def _split_keys(path: Path) -> list[str]:
    keys: list[str] = []
    with path.open("r", encoding="utf-8") as handle:
        for lineno, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path.name}:{lineno} is not valid JSON: {exc}") from exc
            if isinstance(record, dict) and record.get("id") is not None:
                keys.append(str(record["id"]))
            else:
                keys.append("content:" + json.dumps(record, sort_keys=True, ensure_ascii=False))
    return keys


def validate_data_files(config: TrainingConfig) -> dict[str, int]:
    data_dir = config.dataset.output_dir
    missing = [name for name in REQUIRED_SPLIT_FILES if not (data_dir / name).exists()]
    if missing:
        raise FileNotFoundError(
            "Missing prepared split files: "
            + ", ".join(missing)
            + f". Run `python -m training.prepare_dataset` and `python -m training.split_dataset` first. (data dir: {data_dir})"
        )

    counts: dict[str, int] = {}
    keys_by_split: dict[str, list[str]] = {}
    for name in REQUIRED_SPLIT_FILES:
        keys = _split_keys(data_dir / name)
        counts[name] = len(keys)
        keys_by_split[name] = keys

    if counts["train.jsonl"] == 0:
        raise ValueError("train.jsonl is empty; cannot train.")
    if counts["valid.jsonl"] == 0:
        raise ValueError("valid.jsonl is empty; cannot train.")

    seen: dict[str, str] = {}
    for name in REQUIRED_SPLIT_FILES:
        for key in keys_by_split[name]:
            if key in seen:
                raise ValueError(
                    f"Dataset leak: example {key!r} appears in both {seen[key]} and {name}. "
                    "Train/validation/test splits must remain disjoint."
                )
            seen[key] = name

    manifest_path = data_dir / MANIFEST_FILE
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid {MANIFEST_FILE}: {exc}") from exc
        totals = manifest.get("totals", {})
        for name, key in _SPLIT_TO_MANIFEST_KEY.items():
            expected = totals.get(key)
            if expected is not None and int(expected) != counts[name]:
                raise ValueError(
                    f"{MANIFEST_FILE} records {key}={expected} but {name} has {counts[name]} examples. "
                    "The split manifest no longer matches the split files."
                )

    return counts


def steps_per_epoch(config: TrainingConfig, train_count: int) -> int:
    """Training iterations (batches) in one epoch, per MLX-LM's data loader."""

    batch_size = config.training.batch_size
    return max(1, (train_count + batch_size - 1) // batch_size)


def estimate_iters(config: TrainingConfig, train_count: int) -> int:
    """Total MLX-LM ``--iters`` value.

    ``--iters`` counts training iterations, not optimizer updates, so gradient
    accumulation must not appear in this calculation.
    """

    if config.training.max_iters is not None:
        return config.training.max_iters
    return steps_per_epoch(config, train_count) * config.training.epochs


def update_stats(iterations: int, gradient_accumulation_steps: int) -> dict[str, Any]:
    """Optimizer updates implied by MLX-LM's accumulation loop.

    MLX-LM applies an update when ``iteration % gradient_accumulation_steps == 0``
    and discards any trailing partial group when the loop ends.
    """

    accum = gradient_accumulation_steps
    updates = iterations // accum
    remainder = iterations % accum
    return {
        "optimizer_updates": updates,
        "partial_accumulation_iterations": remainder,
        "effective_batch_size": None if accum <= 1 else accum,
    }


def build_lora_config(config: TrainingConfig, path: Path) -> dict[str, Any]:
    """Write the MLX-LM YAML config that carries LoRA optimizer settings.

    MLX-LM only reads LoRA rank/dropout/scale (alpha) from its YAML config; the
    CLI has no ``--rank``/``--alpha``/``--lora-dropout`` flags.
    """

    lora_parameters = {
        "rank": config.lora.rank,
        "dropout": config.lora.dropout,
        "scale": float(config.lora.alpha),
    }
    payload: dict[str, Any] = {"lora_parameters": lora_parameters}

    optimizer = config.training.optimizer
    if optimizer != "adam":
        payload["optimizer_config"] = {optimizer: {"weight_decay": config.training.weight_decay}}

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(payload, handle, sort_keys=False)
    return payload


def build_mlx_command(
    config: TrainingConfig,
    adapter_path: Path,
    iters: int,
    lora_config_path: Path,
) -> list[str]:
    training = config.training
    cmd = [
        sys.executable,
        "-m",
        "mlx_lm",
        "lora",
        "--model",
        config.model.quantized_name or config.model.name,
        "--train",
        "--data",
        str(config.dataset.output_dir),
        "--fine-tune-type",
        "lora" if training.method == "lora" else training.method,
        "--config",
        str(lora_config_path),
        "--optimizer",
        training.optimizer,
        "--mask-prompt",
        "--num-layers",
        str(config.lora.num_layers),
        "--batch-size",
        str(training.batch_size),
        "--iters",
        str(iters),
        "--learning-rate",
        str(training.learning_rate),
        "--grad-accumulation-steps",
        str(training.gradient_accumulation_steps),
        "--max-seq-length",
        str(config.model.max_sequence_length),
        "--adapter-path",
        str(adapter_path),
        "--steps-per-report",
        str(training.steps_per_report),
        "--steps-per-eval",
        str(training.steps_per_eval),
        "--save-every",
        str(training.save_every),
        "--seed",
        str(training.random_seed),
    ]
    if training.grad_checkpoint:
        cmd.append("--grad-checkpoint")
    return cmd


def _parse_iteration(line: str) -> int | None:
    match = _ITER_RE.search(line)
    return int(match.group(1)) if match else None


def parse_training_output(text: str) -> dict[str, Any]:
    """Extract only metrics MLX-LM actually printed.

    Supports both the legacy ``Iter N: Train loss ...`` lines and the table
    format emitted by recent MLX-LM releases.
    """

    training_loss: list[dict[str, Any]] = []
    validation_loss: list[dict[str, Any]] = []
    for raw_line in text.splitlines():
        line = _ANSI_RE.sub("", raw_line)

        table_val = _TABLE_VAL_RE.match(line)
        if table_val:
            validation_loss.append({"iteration": int(table_val.group(1)), "loss": float(table_val.group(2))})
            continue

        table_train = _TABLE_TRAIN_RE.match(line)
        if table_train:
            training_loss.append({"iteration": int(table_train.group(1)), "loss": float(table_train.group(2))})
            continue

        train_match = _TRAIN_LOSS_RE.search(line)
        if train_match:
            training_loss.append({"iteration": _parse_iteration(line), "loss": float(train_match.group(1))})
            continue
        val_match = _VAL_LOSS_RE.search(line)
        if val_match:
            validation_loss.append({"iteration": _parse_iteration(line), "loss": float(val_match.group(1))})

    iterations = [
        entry["iteration"]
        for entry in (*training_loss, *validation_loss)
        if entry["iteration"] is not None
    ]
    rank_match = _RANK_RE.search(_ANSI_RE.sub("", text))
    return {
        "training_loss": training_loss,
        "validation_loss": validation_loss,
        "final_training_loss": training_loss[-1]["loss"] if training_loss else None,
        "final_validation_loss": validation_loss[-1]["loss"] if validation_loss else None,
        "last_reported_iteration": max(iterations) if iterations else None,
        "reported_lora_rank": int(rank_match.group(1)) if rank_match else None,
    }


def _run_and_capture(cmd: list[str]) -> tuple[int, str]:
    """Stream subprocess output to the terminal while capturing it."""

    process = subprocess.Popen(
        cmd,
        cwd=PROJECT_ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    collected: list[str] = []
    assert process.stdout is not None
    for line in process.stdout:
        collected.append(line)
        sys.stdout.write(line)
        sys.stdout.flush()
    return process.wait(), "".join(collected)


def _checkpoints(adapter_path: Path) -> list[str]:
    if not adapter_path.exists():
        return []
    return sorted(path.name for path in adapter_path.glob("*.safetensors"))


def _read_adapter_config(adapter_path: Path) -> dict[str, Any]:
    path = adapter_path / "adapter_config.json"
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}


def build_report(
    config: TrainingConfig,
    *,
    run_id: str,
    dry_run: bool,
    backend: str,
    hardware: dict[str, Any],
    model_info: dict[str, Any],
    counts: dict[str, int],
    iters: int,
    optimizer_stats: dict[str, Any],
    adapter_path: Path,
    report_path: Path,
    lora_config_path: Path,
    command: list[str],
) -> dict[str, Any]:
    train_examples = counts["train.jsonl"]
    per_epoch = steps_per_epoch(config, train_examples)

    return {
        "run_id": run_id,
        "status": "planned" if dry_run else "running",
        "dry_run": dry_run,
        "backend": backend,
        "hardware": hardware,
        "model": model_info,
        "dataset": {
            "data_dir": str(config.dataset.output_dir),
            "train_examples": train_examples,
            "validation_examples": counts["valid.jsonl"],
            "test_examples": counts["test.jsonl"],
        },
        # Kept for backward compatibility with the first experiment report.
        "data_counts": counts,
        "training": {
            "requested_epochs": config.training.epochs,
            "batch_size": config.training.batch_size,
            "gradient_accumulation_steps": config.training.gradient_accumulation_steps,
            "estimated_steps_per_epoch": per_epoch,
            "requested_iterations": iters,
            "actual_iterations": None,
            "optimizer_updates": None,
            "optimizer_updates_estimated": optimizer_stats["optimizer_updates"],
            "partial_accumulation_iterations": optimizer_stats["partial_accumulation_iterations"],
            "effective_batch_size": optimizer_stats["effective_batch_size"],
            "learning_rate": config.training.learning_rate,
            "warmup_ratio": config.training.warmup_ratio,
            "weight_decay": config.training.weight_decay,
            "optimizer": config.training.optimizer,
            "random_seed": config.training.random_seed,
            "max_iters": config.training.max_iters,
            "steps_per_report": config.training.steps_per_report,
            "steps_per_eval": config.training.steps_per_eval,
            "save_every": config.training.save_every,
            "grad_checkpoint": config.training.grad_checkpoint,
            "actual_from_adapter_config": None,
        },
        "lora": {
            "rank": config.lora.rank,
            "alpha": config.lora.alpha,
            "dropout": config.lora.dropout,
            "num_layers": config.lora.num_layers,
            "mlx_scale": float(config.lora.alpha),
            "config_path": str(lora_config_path),
            "reported_rank": None,
            "actual_from_adapter_config": None,
        },
        "metrics": {
            "training_loss": [],
            "validation_loss": [],
            "final_training_loss": None,
            "final_validation_loss": None,
        },
        "artifacts": {
            "adapter_path": str(adapter_path),
            "checkpoints": [],
            "lora_config_path": str(lora_config_path),
            "report_path": str(report_path),
        },
        # Kept for backward compatibility with the first experiment report.
        "estimated_iters": iters,
        "command": command,
        "notes": [],
    }


def _compatibility_notes(config: TrainingConfig) -> list[str]:
    notes = [
        "Assistant-only loss masking enabled via --mask-prompt.",
        "MLX backend selected for Apple Silicon; Unsloth/CUDA is not used.",
        "--iters counts training iterations (batches), not optimizer updates.",
    ]
    if config.training.gradient_accumulation_steps > 1:
        notes.append(
            "Gradient accumulation only changes optimizer update frequency; "
            "MLX-LM discards any trailing partial accumulation group."
        )
    notes.append(
        "MLX-LM always writes the final adapters.safetensors after the loop, "
        "even when --iters is not divisible by --save-every."
    )
    if config.model.revision:
        notes.append(
            "model.revision is recorded but not passed: the MLX-LM lora CLI has no revision flag."
        )
    if config.training.warmup_ratio > 0:
        notes.append(
            "warmup_ratio is recorded but not applied: the MLX-LM CLI path used here "
            "has no warmup flag and no lr_schedule is generated."
        )
    if config.lora.alpha != config.lora.rank:
        notes.append("MLX-LM's lora_parameters.scale maps directly to LoRA alpha (no rank division).")
    return notes


def run_training(config: TrainingConfig, *, dry_run: bool) -> int:
    hardware = detect_hardware()
    backend = select_backend(config, hardware)
    counts = validate_data_files(config)
    model_info = resolve_model(config)

    if backend != "mlx":
        raise RuntimeError(
            f"Backend '{backend}' is detected but only the MLX training path is implemented in this repo right now. "
            "Run on Apple Silicon with mlx_lm installed, or implement the transformers backend."
        )

    run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    adapter_path = config.output.directory / "adapters" / run_id
    report_path = config.output.directory / "reports" / f"training_run_{run_id}.json"
    lora_config_path = config.output.directory / "configs" / f"{run_id}_mlx_lora.yaml"

    iters = estimate_iters(config, counts["train.jsonl"])
    stats = update_stats(iters, config.training.gradient_accumulation_steps)

    config.output.directory.mkdir(parents=True, exist_ok=True)
    (config.output.directory / "reports").mkdir(parents=True, exist_ok=True)
    build_lora_config(config, lora_config_path)
    cmd = build_mlx_command(config, adapter_path, iters, lora_config_path)

    report = build_report(
        config,
        run_id=run_id,
        dry_run=dry_run,
        backend=backend,
        hardware=hardware,
        model_info=model_info,
        counts=counts,
        iters=iters,
        optimizer_stats=stats,
        adapter_path=adapter_path,
        report_path=report_path,
        lora_config_path=lora_config_path,
        command=cmd,
    )
    report["notes"] = _compatibility_notes(config)
    if dry_run:
        report["notes"].append("No training job started during --dry-run.")
    else:
        report["notes"].append("Training started by explicit user command.")

    print("Training plan")
    print(f"  backend          : {backend}")
    print(f"  model source     : {model_info['source']}")
    print(f"  precision        : {model_info['precision']} (quantization={model_info['quantization']})")
    print(f"  machine          : {hardware.get('machine')} / mps={hardware.get('mps_available')} / cuda={hardware.get('cuda_available')}")
    print(f"  mlx_lm           : {hardware.get('mlx_lm')}")
    print(f"  data dir         : {config.dataset.output_dir}")
    print(f"  train/valid/test : {counts['train.jsonl']}/{counts['valid.jsonl']}/{counts['test.jsonl']}")
    print(f"  epochs           : {config.training.epochs} ({steps_per_epoch(config, counts['train.jsonl'])} steps/epoch)")
    print(f"  iterations       : {iters} (requested)")
    print(f"  batch/grad_accum : {config.training.batch_size}/{config.training.gradient_accumulation_steps}")
    print(f"  optimizer updates: {stats['optimizer_updates']} estimated "
          f"({stats['partial_accumulation_iterations']} trailing iterations not applied)")
    print(f"  lr / max_seq     : {config.training.learning_rate} / {config.model.max_sequence_length}")
    print(f"  lora r/alpha/drop: {config.lora.rank}/{config.lora.alpha}/{config.lora.dropout} (layers={config.lora.num_layers})")
    print(f"  lora mlx config  : {lora_config_path}")
    print(f"  report intervals : report={config.training.steps_per_report} eval={config.training.steps_per_eval} save={config.training.save_every}")
    print(f"  adapter out      : {adapter_path}")
    print("  command:")
    print("    " + " ".join(shlex.quote(part) for part in cmd))

    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"  plan report      : {report_path}")

    if dry_run:
        print("Dry run complete. No model downloaded, no training started.")
        return 0

    print("Starting training (explicit user request)...")
    adapter_path.mkdir(parents=True, exist_ok=True)
    report["status"] = "running"
    report["started_at"] = datetime.now(timezone.utc).isoformat()
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    exit_code, output = _run_and_capture(cmd)
    metrics = parse_training_output(output)

    actual_iterations = metrics.pop("last_reported_iteration")
    reported_rank = metrics.pop("reported_lora_rank")
    adapter_config = _read_adapter_config(adapter_path)
    adapter_lora = adapter_config.get("lora_parameters") or {}
    if reported_rank is None and adapter_lora.get("rank") is not None:
        reported_rank = int(adapter_lora["rank"])
    if adapter_lora:
        report["lora"]["actual_from_adapter_config"] = {
            "rank": adapter_lora.get("rank"),
            "scale": adapter_lora.get("scale"),
            "dropout": adapter_lora.get("dropout"),
        }
    if adapter_config:
        report["training"]["actual_from_adapter_config"] = {
            "iters": adapter_config.get("iters"),
            "batch_size": adapter_config.get("batch_size"),
            "gradient_accumulation_steps": adapter_config.get("grad_accumulation_steps"),
            "num_layers": adapter_config.get("num_layers"),
            "mask_prompt": adapter_config.get("mask_prompt"),
        }
    if reported_rank is not None and reported_rank != config.lora.rank:
        report["notes"].append(
            f"MLX-LM reported LoRA rank {reported_rank}, expected {config.lora.rank}."
        )
    if actual_iterations is None and exit_code == 0:
        # MLX-LM runs exactly `--iters` iterations when the loop completes.
        actual_iterations = iters
    actual_stats = update_stats(actual_iterations, config.training.gradient_accumulation_steps) if actual_iterations else stats

    report["metrics"].update(metrics)
    report["training"]["actual_iterations"] = actual_iterations
    report["training"]["optimizer_updates"] = actual_stats["optimizer_updates"] if actual_iterations else None
    report["lora"]["reported_rank"] = reported_rank
    report["artifacts"]["checkpoints"] = _checkpoints(adapter_path)
    report["exit_code"] = exit_code
    report["finished_at"] = datetime.now(timezone.utc).isoformat()
    report["status"] = "completed" if exit_code == 0 else "failed"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    if exit_code != 0:
        raise RuntimeError(f"Training command failed with exit code {exit_code}. See {report_path}")
    print(f"Training finished. Adapter: {adapter_path}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train or dry-run MLX LoRA fine-tuning")
    parser.add_argument("--config", type=Path, default=None, help="Path to training config YAML")
    parser.add_argument("--dry-run", action="store_true", help="Validate and print plan without training")
    args = parser.parse_args(argv)

    config = load_training_config(args.config)
    return run_training(config, dry_run=args.dry_run)


if __name__ == "__main__":
    raise SystemExit(main())
