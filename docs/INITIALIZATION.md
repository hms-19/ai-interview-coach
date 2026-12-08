# AI Coding Agent Prompt — AI Interview Coach (Unsloth SFT)

You are a senior AI/ML engineer helping me build a small **AI Interview Q&A Coach** project specifically to practice **Unsloth SFT fine-tuning**.

## Goal

Build a simple local project where users can practice job interviews with an AI Interviewer.

The application workflow:

1. User enters their name.
2. User enters their target job role (e.g. AI Engineer, Backend Developer, Full-Stack Developer).
3. User selects their experience level (Junior, Mid-Level, Senior).
4. The application starts a conversational chat interface.
5. AI Interviewer asks relevant interview questions based on the selected role and level.
6. User answers questions through chat.
7. AI Interviewer evaluates answers, provides constructive feedback, and asks follow-up questions.

The main purpose is to practice the complete SFT workflow using Unsloth, not to build a production application.

## Tech Stack

- Python 3.12
- PyTorch
- Unsloth
- Hugging Face Transformers
- TRL
- PEFT
- Datasets
- YAML configuration
- JSONL dataset
- Streamlit for UI

## Project Structure

Create this structure:

```text
ai-interview-coach/
│
├── data/
│   ├── train.jsonl
│   ├── validation.jsonl
│   └── test.jsonl
│
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── dataset.py
│   ├── train.py
│   ├── evaluate.py
│   └── inference.py
│
├── configs/
│   └── training.yaml
│
├── scripts/
│   ├── prepare_dataset.py
│   └── run_inference.py
│
├── adapters/
│
├── outputs/
│
├── app/
│   └── app.py
│
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

## Dataset

Use conversational `messages` format.

Create a few initial training examples covering:

- Interview question generation.
- Different experience levels.
- Different software engineering roles.
- Candidate answer evaluation.
- Score from 1–10.
- Strengths and weaknesses.
- Improved answers.
- Follow-up questions.
- Natural multi-turn interview conversations.

The dataset should teach the model to behave like a professional interviewer, not just generate technical questions.

Start with a small, high-quality dataset. Do not generate hundreds of fake examples automatically.

Include examples for AI Engineer and Backend Developer roles initially.

## Training

Use **Unsloth + LoRA/QLoRA + SFT**.

Use a Qwen 2–3B instruct model as the base model.

Recommended default:

```yaml
model_name: "Qwen/Qwen2.5-3B-Instruct"
```

Keep the model name configurable so I can experiment with other Qwen 2–3B models later.

Important: My primary development machine is a MacBook with Apple Silicon. Unsloth's supported training environment may require a CUDA-compatible NVIDIA GPU. Do not assume that MPS support means Unsloth training will work natively on macOS.

Design the project so training can be run on a supported CUDA environment if necessary, while local inference and UI development can be tested separately on my Mac.

Use configurable training parameters:

```yaml
model_name:
max_seq_length:
load_in_4bit:
lora_r:
lora_alpha:
lora_dropout:
learning_rate:
num_train_epochs:
per_device_train_batch_size:
gradient_accumulation_steps:
output_dir:
```

Do not hard-code these values throughout Python files.

## Training Script

`src/train.py` should:

1. Load configuration.
2. Load JSONL datasets.
3. Load Qwen using Unsloth.
4. Apply LoRA.
5. Configure the SFT trainer.
6. Train the model.
7. Save the LoRA adapter.
8. Save training configuration and metadata.

Keep the implementation readable and beginner-friendly.

## Evaluation

Create `src/evaluate.py`.

Compare:

```text
Base Model
     vs
Fine-tuned Model
```

Use the same test examples for both models.

Evaluate:

- Interview question relevance.
- Role-specific knowledge.
- Level-appropriate difficulty.
- Feedback quality.
- Follow-up question quality.
- Conversational consistency.
- Output format adherence.

Save results to:

```text
outputs/evaluation.json
```

Include:

```text
role
level
question
candidate_answer
expected_behavior
base_response
finetuned_response
```

Do not automatically assume the fine-tuned model performs better.

## Inference

Create `src/inference.py`.

Support:

- Loading the base model.
- Loading the fine-tuned model with its LoRA adapter.
- Generating conversational responses.
- Maintaining conversation history.
- Accepting role, level, and candidate name as context.

Allow selecting:

```text
base
finetuned
```

The inference module should be reusable by the Streamlit application.

## Streamlit UI

Create a simple, modern, clean Streamlit application.

The UI must have two stages.

### Stage 1 — Interview Setup

Display a welcome screen:

**AI Interview Coach**

Subtitle: Practice real-world technical interviews with your AI interviewer.

Input fields:

```text
Candidate Name:
[ Enter your name ]

Target Job Role:
[ AI Engineer / Backend Developer / Frontend Developer / Full-Stack Developer / DevOps Engineer ]

Experience Level:
[ Junior / Mid-Level / Senior ]

[ Start Interview ]
```

Validate that all fields are completed before starting.

### Stage 2 — Interview Chat

After clicking Start Interview, transition to a chat interface.

Display interview information:

```text
AI Interview Coach

Candidate: [Name]
Role: [Selected Role]
Level: [Selected Level]

Status: Interview in Progress
```

Chat interface:

- AI Interviewer messages appear on one side.
- Candidate messages appear on the other side.
- Use a chat input at the bottom.
- Display conversation history.
- Support multiple question-and-answer turns.
- Maintain conversation context.
- Show a loading indicator while the AI generates a response.

Interview behavior:

1. AI starts by greeting the candidate by name.
2. AI introduces the interview briefly.
3. AI asks the first question based on the selected role and experience level.
4. Candidate submits an answer.
5. AI evaluates the answer and provides constructive feedback.
6. AI asks a relevant follow-up or next interview question.
7. Continue the conversation naturally.

Add a button to end the interview.

When the interview ends, display a simple summary:

- Total questions answered.
- Overall performance score.
- Strengths.
- Areas for improvement.
- Recommendations.

Do not implement complicated scoring logic yet. Keep the summary simple.

### UI Technical Requirements

- Use Streamlit's native chat components.
- Use `st.session_state` to maintain candidate information and conversation history.
- Keep the chat state separate from model-loading logic.
- Load the model only once per application session where possible.
- Make sure the interface works with either the base model or fine-tuned model.

Do not add authentication, databases, or external APIs.

## Configuration

Use:

`configs/training.yaml`

Example:

```yaml
model_name: "Qwen/Qwen2.5-3B-Instruct"

max_seq_length: 2048
load_in_4bit: true

lora_r: 16
lora_alpha: 16
lora_dropout: 0.0

learning_rate: 0.0002
num_train_epochs: 3

per_device_train_batch_size: 1
gradient_accumulation_steps: 4

output_dir: "./adapters/interview-coach"
```

Make configuration easy to modify for experiments.

## Important Development Rules

- Keep the architecture simple.
- Do not add databases.
- Do not add authentication.
- Do not add Docker.
- Do not add APIs.
- Do not over-engineer.
- Do not create unnecessary abstractions.
- Keep training code beginner-friendly.
- Add useful comments around Unsloth, LoRA, datasets, and SFT.
- Detect CUDA/MPS/CPU availability.
- Do not assume CUDA is available.
- Clearly separate training environment requirements from Mac local inference requirements.
- Make model and training parameters configurable.
- Fail with clear error messages when dependencies or model files are missing.
- Do not implement unsupported Unsloth training on Apple Silicon by pretending MPS is equivalent to CUDA.

## README

Create a practical README explaining:

1. Project overview.
2. Architecture.
3. Project structure.
4. Environment setup.
5. Dataset format.
6. How to prepare datasets.
7. How to start SFT training.
8. How to run base model inference.
9. How to run fine-tuned model inference.
10. How to launch Streamlit.
11. How to compare base vs fine-tuned model.
12. Mac Apple Silicon limitations and alternative CUDA training setup.
13. Experiments to try:
    - Dataset size.
    - LoRA rank.
    - Learning rate.
    - Training epochs.
    - Sequence length.
    - Different Qwen models.

## First Task — Project Initialization Only

Do NOT immediately implement everything.

First:

1. Create the project structure.
2. Create the configuration file.
3. Create minimal example datasets.
4. Create `requirements.txt`.
5. Create `.env.example`.
6. Create `.gitignore`.
7. Create the initial README.
8. Create a basic Streamlit UI with the two-stage interview setup and chat layout, using a mock response initially.
9. Make sure the project structure is clean.

Do not implement the actual model training or inference pipeline yet.

After completing the first task:

- Show me all files created.
- Explain the purpose of each file briefly.
- Explain how to install dependencies and launch the initial UI.
- List any environment limitations.

Then wait for my next instruction before implementing the training pipeline.