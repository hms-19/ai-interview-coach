# Task: Build a Local AI Interview Coach UI with Streamlit

Act as a Senior AI Engineer and Python Developer. Build a complete Streamlit application inside my existing `ai-interview-coach` project that allows users to interact with my locally fine-tuned Qwen2.5-3B-Instruct model using MLX-LM and my trained LoRA adapter.

## 1. Project Context

This is an existing AI Interview Coach project. Do not create a separate project or rewrite the existing architecture.

Environment:
- Machine: MacBook Air M4, 16GB unified memory
- OS: macOS / Apple Silicon
- Python: 3.12
- Backend: MLX-LM
- Base model: `Qwen/Qwen2.5-3B-Instruct`
- Fine-tuning: Supervised Fine-Tuning (SFT) with LoRA
- Training framework: MLX-LM

Latest trained adapter:
`training/outputs/adapters/20261208_040537`

Training configuration:
- LoRA rank: 16
- LoRA alpha: 16
- LoRA dropout: 0.05
- LoRA layers: 16
- Max sequence length: 2048
- Learning rate: 0.0002
- Training iterations: 186
- Batch size: 1
- Gradient accumulation: 4
- Training examples: 93
- Validation examples: 11
- Test examples: 13

Important: Preserve all existing training code, datasets, reports, adapters, and configurations.

## 2. Main Objective

Build a Streamlit-based web interface where users can:
1. Enter candidate information.
2. Start a mock technical interview.
3. Chat interactively with my locally fine-tuned model.
4. Answer interview questions.
5. Receive follow-up questions based on previous answers.
6. Receive feedback and an overall interview assessment.

The application must use my actual locally trained LoRA adapter, not a hosted API or an unrelated pretrained model.

## 3. Before Development: Inspect Existing Architecture

First inspect the project:
- Existing folder structure.
- Model loading and inference code.
- Training configuration.
- MLX-LM version and compatibility.
- Dataset JSONL format and chat template.
- LoRA adapter files and configuration.
- Existing evaluation modules.
- Existing prompts and system instructions.

Identify reusable modules before implementing anything.

Do not duplicate existing functionality unnecessarily.

If the adapter cannot be loaded directly, investigate the installed MLX-LM version and implement the correct loading mechanism based on its actual API.

Do not guess function names or CLI parameters.

## 4. Model Loading and Inference

Implement a reusable model service.

Requirements:
- Load `Qwen/Qwen2.5-3B-Instruct`.
- Load the selected local LoRA adapter.
- Use MLX-LM for inference.
- Support Apple Silicon.
- Avoid CUDA and PyTorch GPU dependencies.
- Load the model once and reuse it across Streamlit reruns.
- Do not reload the model after every message.
- Provide configurable temperature, top-p, and maximum generation tokens.
- Use the correct Qwen chat template.
- Preserve conversation history.
- Handle generation errors gracefully.
- Show model-loading status.

Default model path:
`Qwen/Qwen2.5-3B-Instruct`

Default adapter path:
`training/outputs/adapters/20261208_040537`

Allow the adapter path to be changed from the UI or configuration.

## 5. Streamlit UI Design

Create a professional, clean, modern AI chat interface.

### Sidebar: Interview Configuration

Fields:
- Candidate name.
- Target job role.
- Experience level:
  - Junior
  - Mid-level
  - Senior
- Interview category:
  - Full-stack Development
  - AI Engineering
  - Generative AI
  - RAG
  - AI Agents
  - Machine Learning
  - Python
  - System Design
  - DevOps / MLOps
  - Behavioral Interview
  - Custom
- Interview difficulty:
  - Easy
  - Medium
  - Hard
- Number of questions.
- Interview language:
  - English
  - Burmese

Add a Start Interview button.

### Main Area: Interview Chat

Display:
- Candidate information.
- Current interview progress.
- Interview question number.
- Chat history.
- AI interviewer messages.
- Candidate responses.
- Streaming response if supported by the installed MLX-LM version.
- Clear visual distinction between interviewer and candidate messages.

The interviewer should ask one question at a time.

Do not reveal expected answers before the candidate responds.

### Interview Controls

Provide:
- Start Interview.
- End Interview.
- Restart Interview.
- Clear Conversation.
- Generate Final Evaluation.

Prevent accidental loss of the conversation when Streamlit reruns.

## 6. Interview Behavior

The AI must behave like a professional technical interviewer.

System instructions should establish these rules:

1. Ask one question at a time.
2. Adapt follow-up questions to the candidate's previous answers.
3. Do not immediately reveal the correct answer.
4. Ask for clarification when answers are incomplete.
5. Adjust difficulty based on candidate performance.
6. Test practical understanding, not just memorized definitions.
7. Keep questions relevant to the selected role and experience level.
8. Avoid repeating questions.
9. Maintain conversation context.
10. Provide constructive feedback after the interview ends.

The model should act as an interviewer, not as a general-purpose chatbot.

## 7. Interview Evaluation

After the interview, generate a structured assessment.

Evaluate:

- Technical accuracy.
- Depth of understanding.
- Problem-solving ability.
- Practical experience.
- Communication.
- System design knowledge, where relevant.
- Ability to explain trade-offs.

Provide:
- Overall score out of 100.
- Individual category scores.
- Strengths.
- Weaknesses.
- Missing knowledge areas.
- Recommended learning topics.
- Example improvements for weak answers.

Clearly distinguish actual evidence from assumptions.

Do not fabricate candidate experience or technical achievements.

## 8. Architecture

Use a modular structure that fits the existing repository.

Suggested structure (adapt it after inspecting the project):

`app.py`
`ui/`
`services/`
`core/`
`config/`

Potential modules:
- Streamlit UI.
- Local MLX model service.
- Interview session manager.
- Prompt manager.
- Evaluation service.
- Configuration loader.

Avoid putting all business logic inside `app.py`.

Keep model inference independent from Streamlit so it can later be reused by FastAPI or another frontend.

## 9. Session Management

Use Streamlit session state to manage:
- Candidate configuration.
- Interview status.
- Conversation messages.
- Current question number.
- Interview progress.
- Final evaluation.
- Model loading status.

Ensure that rerunning Streamlit does not reset the interview.

## 10. Performance and Hardware

This application runs locally on an M4 MacBook Air with 16GB RAM.

Optimize for:
- Memory efficiency.
- Single model instance.
- Reasonable generation speed.
- Avoiding unnecessary model reloads.
- Avoiding multiple concurrent model instances.

Add configurable generation parameters.

Do not attempt to load multiple copies of the 3B model.

## 11. Testing

Implement tests for:
- Model service initialization.
- Adapter path validation.
- Prompt generation.
- Conversation history handling.
- Interview state transitions.
- Evaluation output parsing.
- Error handling.

Mock model inference in unit tests so tests do not require loading the full model.

Provide a separate manual test procedure using the real LoRA adapter.

## 12. Important Model Quality Consideration

My latest training run had these validation losses:

- Step 1: 2.810
- Step 50: 2.251
- Step 100: 2.434
- Step 150: 2.579
- Step 186: 2.784

Do not assume the final adapter is necessarily the best checkpoint.

Keep adapter selection configurable so I can compare:
- Base model without adapter.
- My previous adapter: `training/outputs/adapters/20261207_081758`
- My latest adapter: `training/outputs/adapters/20261208_040537`
- Available intermediate checkpoints.

Make it possible to switch models without changing application code.

Do not automatically overwrite or delete any adapter.

## 13. Documentation

Create `STREAMLIT_APP.md` documenting:

- Application architecture.
- Installation.
- Dependencies.
- How model loading works.
- How LoRA adapters are loaded.
- How to start the application.
- How to change adapters.
- How conversation history is managed.
- How evaluation works.
- Troubleshooting common MLX-LM errors.

Provide the exact commands to run the application.

Expected launch command:

`streamlit run app.py`

## 14. Development Rules

- Inspect first, implement second.
- Reuse the existing project architecture.
- Do not change training behavior.
- Do not modify existing datasets or training outputs.
- Do not upload anything to Hugging Face.
- Do not use Anthropic, OpenAI, Gemini, or other hosted LLM APIs for interview inference.
- Do not introduce unnecessary dependencies.
- Follow Python typing and clean-code practices.
- Keep the implementation compatible with Python 3.12 and the installed MLX-LM version.
- Do not start training automatically.
- Do not claim functionality is working unless it has been tested.

## 15. Final Deliverables

When development is complete, provide:

1. Summary of implemented features.
2. New and modified files.
3. Architecture explanation.
4. Installation commands.
5. Exact run command.
6. Test results.
7. Known limitations.
8. Instructions for comparing the base model and LoRA adapters.

The final goal is a working local AI Interview Coach application powered by my own fine-tuned model, with an architecture that I can understand, maintain, evaluate, and extend.