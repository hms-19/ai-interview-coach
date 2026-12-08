# AI Interview Coach

A small local project for practicing the Unsloth SFT workflow. The app simulates a technical interviewer: the user picks a name, role, and experience level, then answers questions in chat and receives feedback.

This repository is currently at the **project initialization** stage. The Streamlit UI works with a mock interviewer, and the MLX-LM LoRA training pipeline supports dry-run and training (see below); evaluation and real inference are intentionally not implemented yet.

## Architecture

```
JSONL datasets -> (future) Unsloth LoRA SFT -> LoRA adapter
                                      |
Streamlit UI -> (future) inference module -> base or fine-tuned Qwen model
```

Planned separation:

- `src/train.py` loads config + JSONL, trains LoRA with Unsloth, saves adapter and metadata.
- `src/inference.py` loads either the base model or base + LoRA adapter and keeps conversation history.
- `src/evaluate.py` compares base and fine-tuned responses on the same test examples.
- `app/app.py` holds only UI state (`st.session_state`) and calls inference later.

## Project structure

```
ai-interview-coach/
├── data/
│   ├── train.jsonl
│   ├── validation.jsonl
│   └── test.jsonl
├── src/
│   ├── __init__.py
│   ├── config.py          # placeholder
│   ├── dataset.py         # placeholder
│   ├── train.py           # placeholder
│   ├── evaluate.py        # placeholder
│   └── inference.py       # placeholder
├── configs/
│   └── training.yaml
├── scripts/
│   ├── prepare_dataset.py # placeholder
│   └── run_inference.py   # placeholder
├── adapters/              # saved LoRA adapters (gitignored)
├── outputs/               # evaluation results (gitignored)
├── app/
│   └── app.py
├── requirements.txt       # full training environment
├── requirements-mac.txt   # local UI / base inference on Apple Silicon
├── .env.example
├── .gitignore
└── README.md
```

## Environment setup

Python 3.12 is recommended.

For a CUDA training machine (full stack, including Unsloth):

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env
```

For a Mac with Apple Silicon (UI and base-model work only):

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements-mac.txt
cp .env.example .env
```

Unsloth training generally requires a CUDA-capable NVIDIA GPU. MPS is not a drop-in replacement for CUDA here; do not assume Unsloth SFT runs natively on macOS. Use a CUDA machine (local NVIDIA GPU or a cloud GPU) for training, then copy the adapter back for local experimentation.

## Dataset format

Each line of a JSONL file is one example using conversational `messages`:

```json
{"messages":[{"role":"system","content":"You are a professional technical interviewer..."},{"role":"user","content":"Start an interview for Maya, AI Engineer, Junior."},{"role":"assistant","content":"Hi Maya, ... First question: ..."}],"role":"AI Engineer","level":"Junior","expected_behavior":"Greets the candidate and asks a junior-level question."}
```

Extra fields (`role`, `level`, `expected_behavior`) are kept for filtering and later evaluation; training will use `messages`.

Current split: 6 training examples, 2 validation examples, 2 test examples, covering AI Engineer and Backend Developer roles plus answer evaluation, 1-10 scoring, strengths, weaknesses, improved answers, follow-ups, and multi-turn conversations. Keep additions small and hand-written.

## How to prepare datasets

Edit `data/train.jsonl`, `data/validation.jsonl`, and `data/test.jsonl` directly for now. `scripts/prepare_dataset.py` is a placeholder for future validation/splitting helpers.

## Dataset generation agent

`dataset/` and `dataset_review/` contain a separate synthetic-data pipeline. It does not modify `data/*.jsonl` or the Interview Coach UI. Set `ANTHROPIC_API_KEY` and `ANTHROPIC_MODEL` in `.env`, then run:

```bash
python -m dataset.generation.cli plan
python -m dataset.generation.cli generate --chunks 1
python -m dataset.generation.cli review
python -m dataset.generation.cli approve
python -m dataset.generation.cli approve --claude-approved-only --min-score 8
streamlit run dataset_review/app.py
```

Generation is chunk-based and resumable via `dataset/generation_progress.json`. The plan, limits, distributions, and review threshold live in `dataset/generation_config.yaml`. Examples pass schema/quality/duplicate validation, then Claude review, then require approval before being saved under `dataset/generated/approved/`. `approve` bulk-approves every reviewed example in one command (add `--claude-approved-only --min-score 8` to only approve examples Claude passed), while `streamlit run dataset_review/app.py` lets you approve, reject, or regenerate examples individually. `status` shows progress and `retry` regenerates queued or failed work. No training or splitting is performed by this pipeline yet.

## How to prepare training data

Only examples with `approval.status == "approved"` are eligible. Preparation reads `dataset/generated/approved/`, validates conversations, drops duplicates, and writes normalized data plus a report:

```bash
python -m training.prepare_dataset
python -m training.split_dataset
```

This produces `training/data/prepared.jsonl`, reproducible grouped `train.jsonl` / `valid.jsonl` / `test.jsonl` (plus `validation.jsonl` and `split_manifest.json`), and reports under `training/outputs/reports/`. Settings live in `training/config.yaml`.

## How to start SFT training

The training entry point is `training/train.py`, using MLX-LM LoRA on Apple Silicon (this machine is an Apple M4 with 16 GB RAM and no CUDA, so the Unsloth/CUDA path does not apply). Always dry-run first; it validates the data/config and writes a plan without downloading or training:

```bash
python -m training.train --dry-run
python -m training.train
```

Key MLX-LM details (verified against the installed 0.32.2):

- `--iters` counts training iterations (batches), not optimizer updates. For the current 93-example split, 2 epochs, batch size 1: `93 * 2 = 186` iterations.
- Gradient accumulation only changes optimizer update frequency; it does not divide `--iters`.
- LoRA rank/alpha/dropout are not CLI flags. Each run writes an MLX YAML config (`training/outputs/configs/<run_id>_mlx_lora.yaml`) and passes it with `--config`; MLX calls LoRA alpha `scale`.
- MLX-LM has no runtime `load_in_4bit` flag. Training uses the model repository's precision (BF16 for `Qwen/Qwen2.5-3B-Instruct`). For QLoRA, set `model.quantized_name` to a pre-quantized repo such as `mlx-community/Qwen2.5-3B-Instruct-4bit` (or convert once with `mlx_lm.convert`); `load_in_4bit: true` without a quantized repo is rejected rather than silently ignored.
- Report/eval/checkpoint intervals live in `training/config.yaml` (`steps_per_report`, `steps_per_eval`, `save_every`).

Reports are written to `training/outputs/reports/training_run_<run_id>.json`; adapters go to `training/outputs/adapters/<run_id>/`. The first experiment (`20261207_081758`) is preserved.

Run the pipeline tests with:

```bash
python -m unittest discover -s tests -v
```

## How to run base model inference

Not implemented yet. Planned CLI usage:

```bash
python scripts/run_inference.py --mode base --name Maya --role "AI Engineer" --level Junior
```

## How to run fine-tuned model inference

Not implemented yet. Planned CLI usage:

```bash
python scripts/run_inference.py --mode finetuned --adapter adapters/interview-coach
```

## How to launch Streamlit

```bash
streamlit run app/app.py
```

Stage 1 asks for candidate name, target role, and experience level. Stage 2 shows the chat, keeps history in `st.session_state`, provides an End interview button, and displays a simple summary. Responses are mocked until inference is wired in.

## How to compare base vs fine-tuned model

Not implemented yet. `src/evaluate.py` will run the same `data/test.jsonl` examples through both models and write `outputs/evaluation.json` with `role`, `level`, `question`, `candidate_answer`, `expected_behavior`, `base_response`, and `finetuned_response`. The fine-tuned model is not assumed to be better.

## Experiments to try later

- Dataset size and example quality
- LoRA rank (`lora_r`) and `lora_alpha`
- Learning rate
- Number of training epochs
- Sequence length (`max_seq_length`)
- Different Qwen 2-3B instruction models
