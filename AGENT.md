# AGENT.md — AI Interview Coach & Dataset Generation Agent

## 1. Project Overview

This project is an **AI Interview Q&A Coach for AI Engineer candidates**.

The system has two main objectives:

1. Build an AI Interview Coach that conducts realistic technical interviews and evaluates candidate answers.
2. Build a Dataset Generation Agent that generates, validates, reviews, and prepares high-quality training datasets for fine-tuning the Interview Coach.

The project uses **Anthropic Claude as the primary LLM provider** for dataset generation and AI-assisted technical review.

The Dataset Generation Agent must be a controlled, resumable pipeline rather than a fully autonomous system.

Human approval is mandatory before generated examples become approved training data.

---

## 2. Core Technology Stack

### Dataset Generation Agent

- Python 3.12+
- Anthropic Python SDK (`anthropic`)
- Pydantic for structured data validation
- PyYAML for configuration
- python-dotenv for environment configuration
- Streamlit for dataset review UI
- JSON / JSONL for dataset storage
- pytest for automated testing

### Interview Coach

- Python
- Qwen 2.5 3B Instruct (planned fine-tuning target)
- Unsloth for LoRA fine-tuning where supported
- Streamlit for the interview interface

Do not implement model fine-tuning as part of the initial Dataset Generation Agent implementation.

### Development Principles

- Prefer simple Python orchestration over unnecessary frameworks.
- Do not introduce LangChain, LangGraph, CrewAI, or other agent frameworks unless there is a clear technical requirement.
- Keep provider integrations isolated.
- Keep the pipeline modular and testable.
- Avoid introducing databases, Docker, authentication, or backend APIs during the initial implementation unless explicitly requested.

---

## 3. Project Architecture

The project contains three logical components.

### A. AI Interview Coach

The actual application that conducts interviews.

Expected functionality:

1. Candidate enters their name.
2. Candidate selects their target role.
3. Candidate selects their experience level.
4. AI interviewer asks relevant questions.
5. Candidate submits answers.
6. AI interviewer evaluates each answer.
7. The system provides feedback and a score after every answer.
8. The interviewer asks adaptive follow-up questions.
9. The interview concludes with a final evaluation summary.

Initial supported role:

- AI Engineer

Supported levels:

- Junior
- Mid
- Senior

The application should manage candidate-specific context dynamically.

Candidate names, roles, experience levels, and interview history should be provided through application context rather than memorized through fine-tuning.

### B. Dataset Generation Agent

Responsible for creating high-quality interview training examples.

Responsibilities:

- Dataset planning
- Generation chunk management
- Claude API integration
- Structured content generation
- Schema validation
- Quality validation
- Duplicate detection
- AI-assisted technical review
- Retry and regeneration
- Progress tracking
- Dataset export

### C. Dataset Review UI

A Streamlit application that allows the user to inspect, approve, reject, edit, and regenerate generated examples.

Human approval is the final authority.

Claude's review is an additional quality-control layer, not a replacement for human judgment.

---

## 4. Dataset Generation Requirements

### Initial Dataset Target

Target approximately 300 high-quality examples.

The existing 26 examples are reference examples only.

They may be used to understand:

- Expected JSON structure
- Interviewer tone
- Evaluation style
- Feedback quality
- Conversation format

**Important:** Existing examples must not be used as direct generation seeds.

Claude must generate new and independent examples. Do not simply paraphrase, rewrite, or reproduce the existing examples.

Use the reference examples selectively, with a small number of diverse examples per generation chunk.

### Target Distribution by Experience Level

| Level | Target |
|---|---:|
| Junior | 90 |
| Mid | 120 |
| Senior | 90 |
| Total | 300 |

### Target Topics

- Python
- Machine Learning
- Deep Learning
- LLM Fundamentals
- RAG
- Vector Databases
- AI Agents
- Fine-Tuning
- Evaluation
- Inference
- LLMOps
- MLOps
- AI Security
- System Design
- Behavioral Interviewing

### Question Types

- Opening
- Behavioral
- Conceptual
- Practical
- Troubleshooting
- System Design
- Multi-turn Conversation

### Candidate Answer Quality Categories

Generated conversations should represent different candidate abilities:

- Weak
- Partial
- Good
- Strong
- Excellent

Avoid generating only ideal answers.

Realistic interview datasets must include incorrect answers, incomplete answers, misconceptions, reasonable answers, and excellent answers.

---

## 5. Interviewer Behavior Requirements

The dataset must teach the Interview Coach to behave like a professional technical interviewer.

The interviewer should:

1. Ask clear and relevant questions.
2. Adapt questions based on candidate responses.
3. Evaluate technical accuracy.
4. Identify missing concepts and misconceptions.
5. Provide constructive feedback.
6. Explain strengths and weaknesses.
7. Assign a score from 1 to 10.
8. Ask useful follow-up questions.
9. Maintain context across multiple turns.
10. Avoid revealing the expected answer before the candidate responds.

### Scoring Rubric

| Score | Meaning |
|---|---|
| 1–2 | Incorrect or almost no understanding |
| 3–4 | Weak understanding with major gaps |
| 5–6 | Partial understanding with important gaps |
| 7–8 | Good understanding with minor gaps |
| 9–10 | Excellent technical depth and reasoning |

Scores must be consistent with the candidate's actual answer.

Do not assign high scores merely because an answer contains technical terminology.

### Feedback Requirements

Feedback should contain:

- Overall evaluation
- Score
- Strengths
- Weaknesses
- Missing technical concepts
- Suggested improvement
- Follow-up question

Feedback should be concise, professional, technically accurate, and constructive.

---

## 6. Anthropic Claude Integration

Anthropic Claude is the primary LLM provider for dataset generation and AI-assisted review.

Use the official Anthropic Python SDK.

### Environment Variables

Use the following configuration:

```env
ANTHROPIC_API_KEY=your_anthropic_api_key
ANTHROPIC_MODEL=your_selected_claude_model
```

Never hard-code API keys or model names in source code.

The selected model must remain configurable through environment variables or application configuration.

### Provider Architecture

Implement a generic provider interface so that the application is not tightly coupled to Anthropic.

Recommended structure:

```text
providers/
├── base_provider.py
└── claude_provider.py
```

Responsibilities:

**base_provider.py**

- Define the common LLM provider contract.
- Define generation and review interfaces.
- Define consistent error handling.
- Make it possible to introduce another provider later.

**claude_provider.py**

- Initialize the Anthropic client.
- Handle API requests.
- Handle response extraction.
- Handle token usage information when available.
- Handle API errors and rate limits.
- Support structured response generation.
- Return normalized responses to the application.

All Claude-specific implementation details must remain inside the provider layer.

Agents must not directly initialize Anthropic clients.

### Structured Output

Generation must return structured data compatible with the project's Pydantic schemas.

Use supported Anthropic structured-output capabilities when available for the selected model and API.

Otherwise, use carefully defined JSON-only prompting and strict Pydantic validation.

Never assume that an LLM response is valid JSON.

Do not rely on fragile regular-expression extraction or arbitrary string manipulation to repair malformed responses.

If a response is invalid:

1. Record the generation failure.
2. Retry according to the configured retry policy.
3. Preserve the raw response for debugging where appropriate.
4. Do not silently accept invalid examples.

### API Efficiency

- Use chunked generation.
- Keep prompts focused.
- Avoid sending the complete existing dataset in every request.
- Send only a small, diverse selection of reference examples when needed.
- Track token usage where available.
- Allow generation limits to be configured.
- Avoid unnecessary repeated review calls.

---

## 7. Dataset Generation Pipeline

The generation pipeline should be deterministic in orchestration, even though generated content is probabilistic.

Recommended workflow:

```text
Dataset Configuration
        |
        v
Dataset Planner
        |
        v
Chunk Manager
        |
        v
Claude Generator
        |
        v
Raw Dataset Storage
        |
        v
Schema Validation
        |
        v
Quality Validation
        |
        v
Duplicate Detection
        |
        v
Claude Technical Review
        |
        v
Human Review UI
        |
        v
Approved Dataset
        |
        v
Train / Validation / Test Export
```

Each stage must have a clear responsibility.

### Generation Rules

- Generate examples in small batches.
- Default chunk size should be configurable.
- Start implementation testing with a chunk size of 3.
- Do not immediately generate all 300 examples.
- Each generation chunk must follow its assigned topic, level, question type, and quality distribution.
- Maintain diversity between chunks.
- Track generated example IDs.
- Avoid generating duplicate scenarios.
- Store raw outputs before validation.

### Generation Independence

The generation system must create new scenarios independently.

Examples:

- Different company contexts
- Different technical problems
- Different candidate backgrounds
- Different implementation approaches
- Different troubleshooting situations
- Different levels of technical depth

Do not repeatedly use the same question with slightly different wording.

---

## 8. Dataset Schema

Use Pydantic models as the source of truth for dataset structure.

The exact schema should be inspected and aligned with the existing 26 seed examples before implementation.

Do not unnecessarily break existing dataset compatibility.

Every example should contain appropriate fields for:

- Unique ID
- Role
- Experience level
- Topic
- Question type
- Difficulty
- Candidate answer quality
- Interviewer question
- Candidate answer
- Evaluation
- Score
- Strengths
- Weaknesses
- Suggested improvement
- Follow-up question
- Conversation context where applicable
- Technical references or source notes where applicable
- Generation metadata
- Review status

For multi-turn examples, preserve the order and relationship between conversation turns.

Use stable IDs.

Do not generate duplicate IDs.

---

## 9. Automated Validation

Every generated example must pass automated validation before it reaches the review stage.

### A. Schema Validation

Check:

- Required fields
- Correct data types
- Valid enum values
- Valid score ranges
- Valid conversation structure
- Non-empty required content
- Unique IDs

### B. Quality Validation

Check:

- Question clarity
- Answer relevance
- Evaluation completeness
- Score consistency
- Feedback usefulness
- Technical terminology
- Follow-up relevance
- Conversation continuity

### C. Duplicate Detection

Implement duplicate detection at multiple levels:

1. Exact duplicate detection.
2. Normalized text comparison.
3. Similarity-based detection.

Flag potential duplicates for review rather than automatically deleting potentially useful examples.

### D. Distribution Validation

Track:

- Experience level distribution
- Topic distribution
- Question type distribution
- Difficulty distribution
- Candidate answer quality distribution

The planner must reconcile all distribution targets so they do not conflict.

Do not assume that separate distribution dimensions are independent row totals.

---

## 10. Claude Technical Review Agent

Implement a separate reviewer agent.

The reviewer must evaluate generated examples independently from the generator's self-assessment.

### Review Responsibilities

- Verify technical correctness.
- Detect misleading technical explanations.
- Check whether the evaluation matches the candidate's answer.
- Verify score consistency.
- Detect unrealistic interview scenarios.
- Identify weak or generic feedback.
- Check follow-up question relevance.
- Identify potential hallucinations.
- Recommend acceptance or rejection.

### Review Result

The reviewer should return structured results containing:

- Review status
- Technical accuracy score
- Interview quality score
- Evaluation consistency score
- Feedback quality score
- Identified issues
- Improvement suggestions
- Overall recommendation

Use a configurable minimum review score.

Default minimum score: 8/10.

Examples below the threshold should be flagged for human attention or regeneration.

Claude review must never automatically grant final human approval.

### Technical Sources

When technical verification is needed, use trustworthy references such as:

- Official Python documentation
- Official scikit-learn documentation
- Official PyTorch documentation
- Hugging Face documentation
- Official framework documentation
- Official research papers

Do not treat Claude's confidence as proof of technical correctness.

Keep source references and verification notes where available.

---

## 11. Human Review System

Build a Streamlit interface for manual dataset review.

The user must be able to:

- Browse generated examples.
- Filter by level.
- Filter by topic.
- Filter by question type.
- Filter by difficulty.
- Filter by candidate answer quality.
- Inspect the full conversation.
- View automated validation results.
- View Claude review results.
- Edit generated content.
- Approve examples.
- Reject examples.
- Add rejection reasons.
- Request regeneration.
- View review history.

### Review Status

Use clear statuses:

- Raw
- Validated
- Reviewed
- Approved
- Rejected
- Needs Regeneration

Only approved examples may enter the final training dataset.

Human approval must be explicitly recorded.

---

## 12. Regeneration and Retry System

The system must support recovery from failed generation requests.

Requirements:

- Configurable maximum retries.
- Exponential backoff for retryable API errors.
- Respect provider rate limits.
- Handle network errors.
- Handle malformed structured responses.
- Track failed chunks.
- Resume incomplete runs.
- Avoid generating duplicate replacements.
- Preserve rejected examples and rejection reasons.

Regeneration must create a new version or replacement linked to the original example.

Never silently overwrite previously generated or reviewed content.

---

## 13. Progress Tracking and Resumability

The pipeline must be resumable after interruption.

Persist:

- Generation run ID
- Planned example counts
- Completed chunks
- Failed chunks
- Generated example IDs
- Validation results
- Review results
- Approval status
- Retry count
- Timestamps
- Token usage where available
- Error details

The pipeline must not restart from the beginning when interrupted.

Use a simple JSON-based progress manager initially.

Ensure writes are safe and avoid corrupting existing progress files.

---

## 14. Storage Structure

Use the existing repository structure as the starting point.

Inspect the repository before creating, moving, or modifying files.

Recommended structure:

```text
ai-interview-coach/
│
├── dataset/
│   ├── data/
│   │   ├── train.jsonl
│   │   ├── validation.jsonl
│   │   └── test.jsonl
│   │
│   ├── seeds/
│   │   └── seed_examples.jsonl
│   │
│   ├── generated/
│   │   ├── raw/
│   │   ├── validated/
│   │   ├── reviewed/
│   │   └── approved/
│   │
│   ├── generation/
│   │   ├── prompts/
│   │   │   ├── generator.md
│   │   │   └── reviewer.md
│   │   │
│   │   ├── schemas/
│   │   │   └── interview_example.py
│   │   │
│   │   ├── providers/
│   │   │   ├── base_provider.py
│   │   │   └── claude_provider.py
│   │   │
│   │   ├── agents/
│   │   │   ├── generator_agent.py
│   │   │   └── reviewer_agent.py
│   │   │
│   │   ├── validators/
│   │   │   ├── schema_validator.py
│   │   │   ├── quality_validator.py
│   │   │   └── duplicate_detector.py
│   │   │
│   │   ├── pipeline/
│   │   │   ├── chunk_manager.py
│   │   │   ├── orchestrator.py
│   │   │   └── progress_manager.py
│   │   │
│   │   ├── config.py
│   │   └── cli.py
│   │
│   ├── generation_config.yaml
│   └── generation_progress.json
│
├── dataset_review/
│   └── app.py
│
├── src/
├── configs/
├── scripts/
├── app/
│   └── app.py
│
├── tests/
│
├── requirements.txt
├── .env.example
├── .gitignore
├── README.md
└── AGENT.md
```

This structure is a recommendation, not permission to restructure the repository blindly.

Preserve existing files and adapt the proposed structure to the actual codebase.

---

## 15. Configuration Management

All generation settings must be configurable.

Example `generation_config.yaml`:

```yaml
project:
  name: ai-interview-coach
  target_examples: 300

provider:
  name: claude
  model: ${ANTHROPIC_MODEL}

generation:
  chunk_size: 10
  max_retries: 3
  reference_examples_per_chunk: 5

scope:
  role: AI Engineer

  levels:
    junior: 90
    mid: 120
    senior: 90

quality:
  schema_validation: true
  duplicate_detection: true
  scoring_validation: true
  technical_review: true
  require_manual_approval: true

review:
  minimum_score: 8

limits:
  max_examples_per_run: 30
  max_chunks_per_run: 3

storage:
  raw: dataset/generated/raw/
  validated: dataset/generated/validated/
  reviewed: dataset/generated/reviewed/
  approved: dataset/generated/approved/
```

Configuration values should be validated when the application starts.

Do not assume YAML automatically expands environment variables. Implement explicit environment-variable resolution.

Keep provider model configuration separate from generation behavior.

---

## 16. CLI Requirements

Provide a command-line interface.

Required commands:

```bash
python -m dataset.generation.cli plan

python -m dataset.generation.cli generate --chunks 1

python -m dataset.generation.cli generate --chunks 3

python -m dataset.generation.cli review

python -m dataset.generation.cli status

python -m dataset.generation.cli retry
```

The CLI must:

- Display clear progress.
- Report generation failures.
- Display chunk status.
- Support resuming.
- Respect generation limits.
- Avoid unexpected large API usage.

The Streamlit review interface should run using:

```bash
streamlit run dataset_review/app.py
```

---

## 17. Security and Cost Management

- Never commit API keys.
- Load secrets from environment variables.
- Include `.env` in `.gitignore`.
- Provide `.env.example`.
- Never expose API keys in logs or Streamlit.
- Keep API calls configurable.
- Track token usage where available.
- Limit generation per run.
- Limit chunks per run.
- Avoid unnecessary generation and review calls.
- Provide clear confirmation before large generation runs.

The system should make API usage predictable.

---

## 18. Testing Requirements

Implement tests for:

- Pydantic schema validation
- Invalid examples
- Score validation
- Duplicate detection
- Chunk allocation
- Distribution planning
- Progress persistence
- Retry behavior
- Provider response normalization
- Generation orchestration
- Review orchestration
- Approved dataset export

Use mocked Claude responses for automated tests.

Tests must not require a real Anthropic API key.

Keep a small integration test that can optionally call Claude when credentials are available.

---

## 19. Development Workflow and Implementation Priority

Do not implement the entire system in one large step.

Follow these milestones.

### Milestone 1 — Repository Inspection and Provider Foundation

1. Inspect the existing repository.
2. Read existing dataset examples and schema.
3. Understand existing scripts and dependencies.
4. Identify files that must be preserved.
5. Implement the generic provider interface.
6. Implement Claude provider integration.
7. Test a single structured response.

Do not generate a large dataset yet.

### Milestone 2 — Generation Foundation

1. Implement Pydantic schema.
2. Implement generation prompts.
3. Implement generator agent.
4. Implement chunk manager.
5. Implement raw JSONL storage.
6. Generate a test chunk containing only three examples.
7. Validate the output.

### Milestone 3 — Validation

1. Implement schema validation.
2. Implement quality validation.
3. Implement duplicate detection.
4. Implement distribution tracking.
5. Add automated tests.

### Milestone 4 — Progress and Recovery

1. Implement progress manager.
2. Implement retry mechanism.
3. Implement resumable generation.
4. Test interrupted generation.
5. Verify no duplicate replacement records are created.

### Milestone 5 — Claude Review Agent

1. Implement reviewer prompts.
2. Implement reviewer agent.
3. Add structured review results.
4. Test technical accuracy checks.
5. Test score consistency.
6. Keep reviewer decisions separate from human approval.

### Milestone 6 — Streamlit Review UI

1. Display generated examples.
2. Add filters.
3. Show validation results.
4. Show Claude review results.
5. Implement editing.
6. Implement approval and rejection.
7. Implement regeneration requests.
8. Preserve review history.

### Milestone 7 — Dataset Export and Integration

1. Export approved examples.
2. Generate train/validation/test splits.
3. Check split distributions.
4. Detect leakage and duplicates across splits.
5. Update dataset summary.
6. Verify compatibility with the Interview Coach.

Only after all milestones pass should the system begin generating the larger dataset.

---

## 20. Coding Standards

- Use Python type hints.
- Use clear function and class names.
- Keep functions focused.
- Separate business logic from API calls.
- Avoid unnecessary abstractions.
- Add useful logging.
- Handle exceptions explicitly.
- Use Pydantic for structured validation.
- Use pathlib for file operations.
- Avoid hard-coded paths.
- Keep prompts in external Markdown files.
- Keep configuration outside business logic.
- Write tests for important behavior.

Do not over-engineer the initial implementation.

---

## 21. Definition of Done

The Dataset Generation Agent is considered ready when:

- Claude integration works.
- The model is configurable.
- Structured generation works.
- Generated examples pass schema validation.
- Quality checks work.
- Duplicate detection works.
- Claude technical review works.
- Human review works.
- Approved examples are stored separately.
- Rejected examples retain their history.
- Generation can resume after interruption.
- Retry behavior works.
- CLI commands work.
- Dataset distributions can be inspected.
- Approved data can be exported to JSONL.
- Existing Interview Coach functionality remains intact.

---

## 22. Instructions for AI Coding Agents

Before changing code:

1. Read this `AGENT.md` completely.
2. Inspect the actual repository structure.
3. Inspect existing dataset examples and schemas.
4. Understand the existing application before modifying it.
5. Identify potential conflicts with current code.
6. Explain the implementation plan before making significant architectural changes.

While implementing:

- Preserve existing working functionality.
- Do not delete existing dataset examples.
- Do not overwrite the original seed dataset.
- Do not introduce unnecessary frameworks.
- Do not generate hundreds of examples during development.
- Do not make expensive API calls without explicit configuration and limits.
- Do not automatically approve generated examples.
- Do not hard-code Anthropic credentials or model names.
- Do not assume a Claude response is technically correct.
- Do not implement model fine-tuning until the dataset pipeline is ready.

After implementation:

- Run relevant tests.
- Report modified and created files.
- Report commands needed to run the application.
- Report any incomplete functionality.
- Explain any assumptions.
- Provide a short summary of the next recommended step.

**Primary engineering principle:**

Build a reliable, transparent, resumable, and human-controlled dataset generation system. Prioritize dataset quality and correctness over generation volume or unnecessary agent complexity.