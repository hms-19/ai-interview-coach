# Development Task: Fix and Improve MLX-LM LoRA Training Pipeline

You are working on my existing `ai-interview-coach` project.

Your task is to audit, fix, and improve the existing MLX-LM training pipeline based on issues discovered during the first fine-tuning experiment.

**Important:** Learn the existing architecture before making changes. Reuse existing modules, configurations, naming conventions, and coding patterns. Do not rebuild the training system from scratch or introduce unnecessary frameworks.

## 1. Project Context

Project: AI Interview Coach

Base model:
`Qwen/Qwen2.5-3B-Instruct`

Training framework:
`MLX-LM` for Apple Silicon.

Training method:
Supervised Fine-Tuning (SFT) with LoRA.

Hardware:
MacBook Air M4, 16GB unified memory.

Dataset:
- Training: 93 examples
- Validation: 11 examples
- Test: 13 examples
- Total: 117 examples

Current intended configuration:

- Epochs: 2
- Batch size: 1
- Gradient accumulation: 4
- Learning rate: 0.0002
- Maximum sequence length: 2048
- Random seed: 42
- LoRA rank: 16
- LoRA alpha: 16
- LoRA dropout: 0.05
- LoRA target layers: 16
- Gradient checkpointing: enabled

## 2. Fix the Confirmed Iteration Calculation Bug

Inspect:

`training/config.py`

And the existing training entry point, especially:

- `estimate_iters()`
- `build_mlx_command()`
- `run_training()`

Current implementation incorrectly calculates iterations using gradient accumulation:

```python
updates_per_epoch = ceil(
    steps_per_epoch / gradient_accumulation_steps
)

iters = updates_per_epoch * epochs
```

This produced 48 iterations instead of the intended 186.

Correct behavior:

MLX-LM's `--iters` must represent the number of training iterations, not the number of optimizer updates.

For the current dataset:

```text
Training examples: 93
Batch size: 1
Epochs: 2

Batches per epoch: 93
Total training iterations: 186
```

Implement:

```python
def estimate_iters(config, train_count):
    if config.training.max_iters is not None:
        return config.training.max_iters

    steps_per_epoch = (
        train_count + config.training.batch_size - 1
    ) // config.training.batch_size

    return steps_per_epoch * config.training.epochs
```

Adapt types and implementation to the existing codebase.

Verify the installed MLX-LM version's actual iteration, batch loading, epoch, and gradient accumulation semantics. Do not claim exact epoch completion unless it is verified.

## 3. Fix LoRA Configuration Propagation

The existing configuration declares:

```python
rank = 16
alpha = 16
dropout = 0.05
num_layers = 16
```

However, the previous training output reported:

```text
type lora · 16 layers · rank 8
```

The current command builder does not explicitly propagate rank and alpha.

Investigate the installed MLX-LM version and determine the correct supported configuration mechanism.

Requirements:

- Apply configured LoRA rank.
- Apply configured LoRA alpha if supported.
- Apply configured dropout if supported.
- Apply configured number of target layers.
- Ensure the training report records actual values.
- Never silently ignore unsupported settings.
- Never invent CLI flags or assume Transformers arguments work with MLX-LM.

If the backend uses a YAML or JSON adapter configuration, generate it using the correct MLX-LM schema.

## 4. Review Quantization Configuration

The existing configuration contains:

```python
load_in_4bit = True
```

But this setting is not passed to the MLX backend.

Investigate the installed MLX-LM version and determine how model quantization is actually handled.

Requirements:

- Distinguish model quantization from LoRA adapter training.
- Do not assume `load_in_4bit` from Transformers automatically applies to MLX.
- Report the actual model precision or quantization configuration.
- Avoid unnecessary model conversion or duplicated downloads.

## 5. Review Gradient Accumulation

Current configuration:

```python
gradient_accumulation_steps = 4
```

Verify how the installed MLX-LM version implements gradient accumulation.

Determine:

- Whether accumulation is supported by the installed version.
- Whether it changes optimizer update frequency.
- How incomplete accumulation groups are handled.
- Whether the final batch of an epoch is processed correctly.

Do not divide `--iters` by the accumulation factor.

Clearly distinguish:

- Training iterations.
- Batches processed.
- Optimizer updates.
- Effective batch size.

Only report effective batch size if it accurately reflects actual backend behavior.

## 6. Improve Training Configuration and Reporting

Review the existing training report architecture.

The report should capture:

```json
{
  "run_id": "...",
  "backend": "mlx",
  "model": {},
  "dataset": {
    "train_examples": 93,
    "validation_examples": 11,
    "test_examples": 13
  },
  "training": {
    "requested_epochs": 2,
    "batch_size": 1,
    "gradient_accumulation_steps": 4,
    "estimated_steps_per_epoch": 93,
    "requested_iterations": 186,
    "actual_iterations": null,
    "optimizer_updates": null,
    "learning_rate": 0.0002
  },
  "lora": {
    "rank": 16,
    "alpha": 16,
    "dropout": 0.05,
    "num_layers": 16
  },
  "metrics": {
    "training_loss": [],
    "validation_loss": [],
    "final_training_loss": null,
    "final_validation_loss": null
  },
  "artifacts": {
    "adapter_path": "...",
    "checkpoints": []
  },
  "status": "planned"
}
```

This is an illustrative schema. Adapt it to the existing report format and preserve backward compatibility where practical.

Capture subprocess output safely while retaining live terminal progress.

Record actual metrics only when they can be extracted reliably.

Do not invent missing metrics.

## 7. Improve Training Controls

Review these hardcoded settings:

```python
"--steps-per-report", "10",
"--steps-per-eval", "50",
"--save-every", "50",
```

Move configurable settings into `config.yaml` where appropriate.

For a short 186-iteration experiment, use sensible reporting, validation, and checkpoint intervals.

Ensure the final adapter is saved even when the total iteration count is not divisible by the checkpoint interval, if supported by the backend.

## 8. Protect Dataset Separation

Preserve the current dataset structure:

```text
training/data/
    train.jsonl
    valid.jsonl
    test.jsonl
    split_manifest.json
```

Strict rules:

- Training data is used only for training.
- Validation data is used for validation and model selection.
- Test data is reserved for independent final evaluation.
- Never use test examples for training.
- Never use test loss to tune hyperparameters or select checkpoints.
- Preserve the original dataset and split manifest.

## 9. Add Automated Tests

Add tests for:

1. Iteration calculation.
2. Explicit `max_iters` override.
3. Different batch sizes.
4. Gradient accumulation not reducing training iterations.
5. LoRA rank and alpha propagation.
6. Unsupported backend configuration detection.
7. Quantization configuration reporting.
8. Training command generation.
9. Dataset separation.
10. Training report generation.

Important test cases:

```text
Case A:
train_count = 93
batch_size = 1
epochs = 2
gradient_accumulation = 4
expected iterations = 186

Case B:
train_count = 100
batch_size = 2
epochs = 3
gradient_accumulation = 4
expected iterations = 150

Case C:
train_count = 93
batch_size = 1
epochs = 2
max_iters = 50
expected iterations = 50
```

## 10. Preserve the First Experiment

Do not overwrite or delete:

```text
training/outputs/adapters/20261207_081758
```

Use a new unique run ID and adapter directory for future experiments.

Preserve the first training report for comparison.

## 11. Implementation Workflow

Follow this order:

**Phase 1 — Architecture inspection**
- Read the training configuration.
- Read the training entry point.
- Inspect dataset preparation and splitting.
- Inspect existing tests.
- Inspect the installed MLX-LM version and supported arguments.

**Phase 2 — Implementation**
- Fix iteration calculation.
- Fix LoRA configuration propagation.
- Fix quantization configuration handling.
- Verify gradient accumulation.
- Improve reporting and configurable training intervals.

**Phase 3 — Testing**
- Add unit tests.
- Run existing tests.
- Run new tests.
- Run a training dry-run.
- Inspect the generated command and report.

**Phase 4 — Final report**

Provide:

1. Root causes identified.
2. Files modified.
3. Technical changes made.
4. Actual MLX-LM configuration supported.
5. Test results.
6. Dry-run output.
7. Expected training iterations for the current dataset.
8. Remaining limitations.

## Critical Constraints

- Do not automatically start model training.
- Do not download the base model again unnecessarily.
- Do not overwrite existing adapters.
- Do not change the dataset or silently regenerate examples.
- Do not introduce LangChain, LangGraph, or another training framework.
- Do not fabricate MLX-LM capabilities.
- Prefer minimal, maintainable changes over unnecessary abstraction.

**The goal is to make the existing training pipeline correct, reproducible, configurable, and measurable before starting Experiment 002.**