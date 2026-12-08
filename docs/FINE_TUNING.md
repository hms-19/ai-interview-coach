# Development Task: Implement Qwen 2.5 3B LoRA Fine-Tuning for AI Interview Coach

## 1. Objective

Implement a complete, reproducible model training pipeline for the existing AI Interview Coach project.

The project currently has approximately 120 generated interview examples.

We want to use these approved examples to fine-tune:

**Base Model:** `Qwen/Qwen2.5-3B-Instruct`

**Training Method:** Supervised Fine-Tuning (SFT) with LoRA or QLoRA where supported.

**Initial Goal:** Teach the model to behave like a professional AI Engineer interviewer that evaluates candidate answers, provides constructive feedback, assigns scores, and asks adaptive follow-up questions.

This is an experimental first training run. Prioritize correctness, reproducibility, and evaluation rather than maximizing training volume.

## 2. CRITICAL: Understand Existing Architecture First

Before implementing anything, inspect the entire existing repository.

Read:
- `AGENT.md`
- `README.md`
- Existing application architecture
- Existing dataset generation architecture
- Existing Pydantic schemas
- Existing dataset examples
- Dataset approval workflow
- Existing JSONL files
- Existing model configuration
- Existing training-related scripts, if any
- Existing requirements and dependencies

Understand how the current application works before making modifications.

### Existing dataset architecture

The project has a Dataset Generation Agent using:

- Python
- Anthropic Claude
- Pydantic
- YAML configuration
- JSON / JSONL storage
- Automated validation
- Claude-assisted technical review
- Human approval through Streamlit

The dataset examples use a nested structure similar to:

```json
{
  "example": {
    "category": "interview_conversation",
    "topic": "LLMOps",
    "level": "senior",
    "question_type": "practical",
    "difficulty": 9,
    "candidate_quality": "weak",
    "turns": [
      {
        "question": "...",
        "candidate_answer": "...",
        "evaluation": {
          "assessment": "...",
          "score": 3,
          "strengths": [],
          "weaknesses": [],
          "followup": "...",
          "followup_reason": "..."
        }
      }
    ],
    "final_summary": null,
    "id": "gen_20261207_000002",
    "messages": [
      {
        "role": "system",
        "content": "..."
      },
      {
        "role": "assistant",
        "content": "..."
      },
      {
        "role": "user",
        "content": "..."
      },
      {
        "role": "assistant",
        "content": "..."
      }
    ]
  },
  "metadata": {
    "source": "generated",
    "generation": {},
    "validation": {
      "valid": true,
      "issues": []
    },
    "review": {
      "approved": true,
      "overall_score": 8
    },
    "approval": {
      "status": "approved",
      "reason": "",
      "decided_at": "..."
    }
  }
}
```

This is an illustrative example. Inspect the real files and actual schema. Do not assume every example has exactly these fields.

### Architecture rules

1. Preserve the existing application.
2. Preserve the original dataset.
3. Do not change the dataset-generation pipeline unnecessarily.
4. Do not introduce another database.
5. Do not create a separate unrelated AI Interview Coach application.
6. Reuse existing configuration conventions.
7. Follow existing project coding standards.
8. Avoid unnecessary dependencies.
9. Do not implement a new agent framework.
10. Do not assume all 120 examples are approved.

First produce a concise architecture report and implementation plan. Then implement the training pipeline.

## 3. Training Strategy

Use supervised fine-tuning with LoRA.

Initial configuration:

| Parameter | Initial value |
|---|---|
| Base model | Qwen/Qwen2.5-3B-Instruct |
| Training method | SFT |
| Adapter | LoRA |
| Quantization | 4-bit where supported |
| Initial epochs | 2 |
| Batch size | 1 |
| Gradient accumulation | Configurable |
| Learning rate | 2e-4 initial experiment |
| Maximum sequence length | 2048 initially |
| Evaluation | Validation loss + behavioral evaluation |
| Random seed | Fixed and configurable |

These are starting values, not guaranteed optimal hyperparameters.

Make every important parameter configurable.

Do not hard-code training settings throughout the codebase.

### Hardware strategy

Inspect the actual hardware and runtime environment before choosing the training backend.

Support the appropriate backend based on the available hardware:

**Option A: Apple Silicon / MacBook M4**

- Use MLX-LM for LoRA fine-tuning.
- Use supported MLX model formats.
- Check memory requirements before loading the model.
- Avoid assuming PyTorch CUDA or Unsloth will work on Apple Silicon.
- Make sure the selected Qwen model and tokenizer are compatible with MLX.

**Option B: NVIDIA GPU**

- Use PyTorch with Hugging Face Transformers, PEFT, and TRL.
- Use Unsloth where supported and beneficial.
- Use 4-bit quantization if supported by the hardware.
- Check CUDA availability and GPU memory before training.

Do not mix incompatible training backends.

Keep training logic sufficiently modular so a backend can be selected through configuration.

If only one backend is practical for the initial implementation, implement that backend cleanly and document the limitation instead of building unnecessary abstractions.

## 4. Dataset Preparation Pipeline

Create a dataset preparation pipeline that reads the existing approved examples.

### Approval filtering

Only include examples with explicit human approval.

Inspect the actual approval schema.

For example, if the real schema uses:

```json
"approval": {
  "status": "approved"
}
```

then only examples with `approval.status == "approved"` should be included.

Do not rely exclusively on:

- `metadata.review.approved`
- `metadata.validation.valid`
- Claude review score

These do not replace human approval.

Rejected, pending, or unreviewed examples must be excluded.

Produce a clear report showing:

- Total examples found
- Approved examples
- Rejected examples
- Pending examples
- Invalid examples
- Examples excluded from training
- Final training-eligible count

### Training format

Use the existing `messages` field as the primary source for conversation formatting, provided it passes validation.

The target training pattern should look like:

```json
{
  "messages": [
    {
      "role": "system",
      "content": "You are a professional AI Engineer interviewer..."
    },
    {
      "role": "assistant",
      "content": "You run an internal LLM gateway..."
    },
    {
      "role": "user",
      "content": "I would check that the API is still up..."
    },
    {
      "role": "assistant",
      "content": "Score: 3/10\n\n..."
    }
  ]
}
```

This is the expected conversation pattern for the provided example.

Important:
- Preserve the intended role order.
- Do not reverse interviewer and candidate roles.
- Do not train on generation metadata.
- Do not train on review metadata.
- Do not train on approval decisions.
- Do not include internal generation prompts unless they are genuinely part of the intended conversation.
- Do not include candidate-quality labels in the target output unless there is a deliberate training objective for them.
- Do not expose reviewer-only information to the model.
- Preserve the interviewer evaluation and follow-up response as assistant targets.

Use the actual existing messages whenever possible instead of rebuilding conversations from duplicated fields.

If the existing `messages` field is inconsistent with `turns`, report the inconsistency and apply a documented normalization rule. Do not silently choose whichever field looks more convenient.

### Multi-turn handling

Inspect how multi-turn examples are represented.

Preserve conversation order and context.

For training, use the appropriate conversation template and assistant response masking so that the model learns to generate assistant messages rather than reproduce user messages.

For multi-turn examples, make sure the model can learn from previous question-answer-evaluation-follow-up interactions.

Do not flatten independent interview sessions into one conversation.

### Tokenization

Use the tokenizer associated with the selected base model.

Apply the correct chat template.

Use the appropriate assistant completion masking so that loss is calculated on assistant target tokens rather than user and system messages.

Do not manually concatenate roles into plain text if the model's chat template is available.

Handle examples that exceed the maximum sequence length.

Never silently truncate important evaluation or follow-up content.

Report truncated or excluded examples and explain why.

## 5. Train / Validation / Test Split

For an initial dataset of approximately 120 examples, target:

| Split | Target |
|---|---:|
| Train | 96 |
| Validation | 12 |
| Test | 12 |

These numbers are targets, not permission to fabricate or duplicate examples.

If fewer than 120 examples pass human approval and validation, adjust the split according to the actual eligible count.

Requirements:

- Use a fixed random seed.
- Make splits reproducible.
- Avoid duplicate examples across splits.
- Avoid placing related variations of the same scenario in different splits.
- Group related conversations by scenario or parent ID before splitting.
- Keep the test set untouched during training and hyperparameter selection.
- Report the final distribution by topic, level, question type, and candidate quality.

Do not create synthetic examples to fill missing split counts.

Store split manifests containing example IDs so that the same split can be reproduced.

## 6. Training Data Quality Checks

Before training, validate:

- Required fields exist.
- Every example has valid conversation messages.
- Messages have supported roles.
- Conversations have appropriate assistant targets.
- No empty assistant responses.
- Scores are within 1–10.
- No duplicate examples.
- No train/test leakage.
- No pending or rejected examples.
- No metadata leakage.
- No malformed JSONL records.

Create a preparation summary.

If the dataset contains quality inconsistencies, report them before training.

Do not silently modify approved source examples.

Create normalized training copies instead.

## 7. Training Implementation Structure

Adapt this proposed structure to the existing project:

```text
ai-interview-coach/
├── dataset/
│   ├── data/
│   ├── generated/
│   └── ...
│
├── training/
│   ├── __init__.py
│   ├── config.yaml
│   ├── prepare_dataset.py
│   ├── split_dataset.py
│   ├── train.py
│   ├── evaluate.py
│   ├── compare_models.py
│   │
│   ├── backends/
│   │   ├── __init__.py
│   │   ├── mlx_backend.py
│   │   └── transformers_backend.py
│   │
│   ├── evaluation/
│   │   ├── behavioral_tests.py
│   │   ├── scoring_tests.py
│   │   └── evaluation_report.py
│   │
│   ├── data/
│   │   ├── train.jsonl
│   │   ├── validation.jsonl
│   │   ├── test.jsonl
│   │   └── split_manifest.json
│   │
│   └── outputs/
│       ├── adapters/
│       ├── checkpoints/
│       ├── logs/
│       └── reports/
│
└── ...
```

Do not move existing dataset files merely to match this proposed structure.

Keep original generated examples separate from normalized training data.

## 8. Training Configuration

Create a configurable training YAML.

Example:

```yaml
model:
  name: Qwen/Qwen2.5-3B-Instruct
  max_sequence_length: 2048
  load_in_4bit: true

training:
  backend: auto
  method: lora
  epochs: 2
  batch_size: 1
  gradient_accumulation_steps: 4
  learning_rate: 0.0002
  warmup_ratio: 0.05
  weight_decay: 0.01
  random_seed: 42

lora:
  rank: 16
  alpha: 16
  dropout: 0.05

dataset:
  require_human_approval: true
  train_ratio: 0.8
  validation_ratio: 0.1
  test_ratio: 0.1

evaluation:
  enabled: true
  compare_with_base_model: true

output:
  directory: training/outputs/
  save_adapter: true
  save_checkpoints: true
```

Validate configuration before starting training.

The backend must interpret only the settings it supports.

Do not pretend a configuration option is active if the selected backend ignores it.

## 9. Training Execution

The training pipeline must:

1. Detect the hardware.
2. Select or validate the training backend.
3. Load the model and tokenizer.
4. Load prepared train and validation datasets.
5. Apply the correct chat template.
6. Apply assistant-only loss masking.
7. Configure LoRA.
8. Start training.
9. Evaluate validation loss.
10. Save checkpoints.
11. Save the final adapter.
12. Record training configuration.
13. Record dataset manifest and source IDs.
14. Generate a training summary.

Save the following information:

- Base model name and revision
- Tokenizer revision
- Training backend
- Hardware information
- Dataset version
- Training example IDs
- Hyperparameters
- Training start and end times
- Epoch-level training loss
- Validation loss
- Best checkpoint
- Final adapter path

Training must be reproducible.

Do not overwrite previous training runs.

Give each run its own output directory.

## 10. Evaluation Strategy

Training loss alone is insufficient.

The objective is to improve interviewer behavior.

Build an evaluation suite that tests the following behaviors:

### A. Interview Question Quality

Can the model ask realistic and relevant AI Engineer questions?

### B. Technical Evaluation

Can it identify incorrect technical explanations?

### C. Score Consistency

Does the assigned score match the candidate's actual answer?

### D. Strengths and Weaknesses

Can it identify specific strengths and weaknesses rather than generic feedback?

### E. Follow-up Questions

Does it ask questions that directly address gaps in the candidate's answer?

### F. Multi-turn Context

Can it maintain context across multiple interview turns?

### G. Interviewer Behavior

Does it behave professionally, ask one question at a time, and avoid revealing answers prematurely?

### Evaluation comparison

Run the same evaluation scenarios against:

1. Original Qwen 2.5 3B base model.
2. Fine-tuned Qwen 2.5 3B model.

Use the same system prompt, generation settings, and test scenarios for both.

Create an evaluation report comparing:

- Question relevance
- Technical accuracy
- Score consistency
- Feedback quality
- Follow-up relevance
- Context retention
- Overall interviewer behavior

Use a combination of deterministic checks and human review.

If Claude is used as an evaluation judge, keep its results separate from deterministic metrics and human ratings.

Do not use test examples for training or prompt tuning.

## 11. Overfitting Prevention

There are only approximately 120 examples.

This is a small dataset for fine-tuning a 3B model.

Therefore:

- Start with 2 epochs.
- Use LoRA rather than full fine-tuning.
- Monitor training and validation loss.
- Inspect whether validation loss increases.
- Save checkpoints.
- Compare model behavior with the base model.
- Avoid assuming lower training loss means better interview behavior.
- Do not automatically increase epochs when training loss is high.
- Do not automatically accept a fine-tuned model if it performs worse than the base model.

Treat this as an experimental baseline.

Document limitations caused by dataset size and diversity.

## 12. CLI Commands

Provide clear commands consistent with the existing project.

Suggested commands:

```bash
# Inspect and validate training-eligible examples
python -m training.prepare_dataset

# Create reproducible splits
python -m training.split_dataset

# Display training configuration and hardware compatibility
python -m training.train --dry-run

# Start fine-tuning
python -m training.train

# Evaluate fine-tuned model
python -m training.evaluate

# Compare base and fine-tuned models
python -m training.compare_models
```

Adapt command names if the repository already has a CLI convention.

Never start a large training job automatically during development.

Require explicit user execution for the actual training run.

## 13. Integration With Existing Interview Coach

After training, the application should be able to load the fine-tuned adapter.

Preserve the existing application interface and candidate workflow.

The model-loading layer should support:

- Original base model
- Fine-tuned model or adapter

Provide a configurable model selection mechanism.

Do not replace the production/default model automatically after training.

The user must explicitly choose when to use the fine-tuned model.

If the existing application uses a different inference backend, inspect its compatibility before implementing adapter loading.

Document any required adapter merging or model conversion.

## 14. Testing Requirements

Add tests for:

- Human approval filtering
- Schema normalization
- Conversation role ordering
- Assistant-only training target construction
- Dataset split reproducibility
- Duplicate detection
- Grouped scenario splitting
- Tokenization
- Sequence length handling
- Configuration validation
- Backend detection
- Training data loading
- Evaluation report generation

Use mocked model and tokenizer components where possible.

Automated tests must not require downloading a 3B model or running actual fine-tuning.

## 15. Implementation Milestones

Implement incrementally.

### Milestone 1: Architecture Inspection

- Understand existing project.
- Identify dataset format.
- Identify training data eligibility.
- Check hardware.
- Propose implementation structure.
- Report compatibility risks.

### Milestone 2: Dataset Preparation

- Approval filtering.
- Schema validation.
- Conversation formatting.
- Tokenization checks.
- Dataset splitting.
- Data quality report.

### Milestone 3: Training Backend

- Implement the appropriate backend.
- Implement LoRA configuration.
- Load the base model.
- Add dry-run support.
- Verify a minimal training batch.

### Milestone 4: Training

- Execute the first experimental run.
- Save checkpoints and adapter.
- Record metrics.
- Generate training report.

### Milestone 5: Evaluation

- Evaluate base model.
- Evaluate fine-tuned model.
- Compare behavioral performance.
- Report overfitting indicators.

### Milestone 6: Application Integration

- Add optional fine-tuned model loading.
- Preserve base model functionality.
- Test actual interview conversations.

Do not skip milestones.

## 16. Definition of Done

The implementation is complete when:

- Existing architecture is understood and preserved.
- Only human-approved examples are included.
- Training data is normalized correctly.
- Dataset splits are reproducible.
- No train/test leakage exists.
- The correct chat template is used.
- Assistant-only loss masking works.
- The selected backend is compatible with the hardware.
- LoRA fine-tuning works.
- Training checkpoints are saved.
- Training configuration and dataset manifests are recorded.
- Base and fine-tuned models can be compared.
- An evaluation report is generated.
- The existing Interview Coach can optionally load the adapter.
- All relevant tests pass.

## 17. Final Instructions

Do not start by writing the training script immediately.

First inspect the existing codebase and report:

1. Current architecture.
2. Actual dataset location.
3. Actual dataset schema.
4. Number of approved examples.
5. Number of examples eligible for training.
6. Existing conversation format.
7. Current hardware and training compatibility.
8. Recommended implementation structure.
9. Potential problems and risks.

Then implement the training pipeline incrementally.

**Primary objective: Fine-tune the existing Qwen 2.5 3B model to become a better AI Engineer interviewer, not simply to memorize 120 interview conversations.**