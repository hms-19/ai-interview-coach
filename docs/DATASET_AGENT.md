# Build: AI Interview Dataset Generation Agent

You are working inside an existing project named `ai-interview-coach`.

We already have the core AI Interview Coach project and a seed dataset of 26 examples.

Your task is to build a **Dataset Generation Agent** inside this existing repository.

The purpose of this agent is to generate high-quality synthetic AI Engineer interview conversations in controlled chunks using the **Claude API**, automatically validate and review them, and provide a **Streamlit review UI** where the developer can manually approve, reject, or regenerate examples.

Do NOT build the actual Interview Coach application in this task.

Do NOT implement Unsloth training yet.

The goal is to build a reliable dataset-generation pipeline.

---

# 1. Existing project structure

Preserve the existing project structure.

The new agent should be added under:

```text
ai-interview-coach/
├── dataset/
│   ├── build_dataset.py
│   ├── data/
│   │   ├── train.jsonl
│   │   ├── validation.jsonl
│   │   └── test.jsonl
│   └── ...
│
├── src/
├── configs/
├── scripts/
├── adapters/
├── outputs/
├── app/
│   └── app.py
│
└── ...
```

Add the dataset-generation agent without disrupting the existing application.

Use this structure:

```text
ai-interview-coach/
│
├── dataset/
│   │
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
│   │   │   └── anthropic_provider.py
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
├── .env
├── .env.example
├── requirements.txt
└── README.md
```

If some directories already exist, reuse them rather than creating duplicates.

---

# 2. Core design

The system must follow this pipeline:

```text
Generation Plan
      │
      ▼
Chunk Manager
      │
      ▼
Claude Generator Agent
      │
      ▼
Automated Validation
      │
      ├── invalid ──► retry/regenerate
      │
      ▼
Claude Reviewer Agent
      │
      ├── low quality ──► regeneration queue
      │
      ▼
Generated Candidate Examples
      │
      ▼
Streamlit Review UI
      │
      ├── Approve
      ├── Reject
      └── Regenerate
      │
      ▼
Approved Dataset
      │
      ▼
Later: train / validation / test split
```

The generation agent should generate **new examples independently from the existing 26 examples**.

Do not simply paraphrase the existing examples.

The existing 26 examples may be used as:

- schema examples
- behavior examples
- quality references
- examples of the expected interviewer style

But the new generation must come from the topic/level/question-type generation plan.

---

# 3. Important generation philosophy

The model being fine-tuned is an **AI Interview Coach**.

Therefore the dataset must teach **interviewer behavior**, not simply technical knowledge.

The generated examples must teach the model to:

- conduct an interview
- ask appropriate questions
- adapt questions based on candidate level
- evaluate candidate answers
- assign scores
- explain strengths
- identify weaknesses
- ask meaningful follow-up questions
- probe deeper when appropriate
- handle incorrect answers
- handle incomplete answers
- handle strong answers
- maintain conversational context
- transition to new questions
- eventually produce a final interview summary

Avoid generating simple:

```text
Question → Correct Answer
```

datasets unless they are specifically needed as supporting examples.

The main dataset should represent realistic interviewer/candidate interactions.

---

# 4. Target dataset

Initial target:

```text
300 approved examples
```

The generation system must support arbitrary targets such as:

```text
50
100
300
500
1000
```

Do not hard-code 300.

The generation plan must support:

### Role

```text
AI Engineer
```

### Levels

```text
Junior
Mid
Senior
```

### Topics

```text
Python
Machine Learning
Deep Learning
LLM Fundamentals
RAG
Vector Databases
AI Agents
Fine-Tuning
Evaluation
Inference
LLMOps
MLOps
AI Security
System Design
Behavioral
```

### Question types

```text
opening
behavioral
conceptual
practical
troubleshooting
system_design
multi_turn
```

### Candidate quality

Generate different candidate-answer quality levels:

```text
weak
partial
good
strong
excellent
```

Do not make every candidate answer strong.

---

# 5. Chunk generation system

The generation must be chunk-based.

Example configuration:

```yaml
generation:
  target_examples: 300
  chunk_size: 10
  max_retries: 3
```

If the target is 300 and chunk size is 10:

```text
Chunk 1 → 10 examples
Chunk 2 → 10 examples
Chunk 3 → 10 examples
...
Chunk 30 → 10 examples
```

Each chunk must have its own identifier:

```text
chunk_0001
chunk_0002
chunk_0003
...
```

Each generated example should have a unique ID.

Example:

```text
rag_mid_practical_0001
rag_mid_practical_0002
```

or preferably a globally unique ID such as:

```text
gen_20261123_000001
```

---

# 6. Resume support

The pipeline MUST be resumable.

If generation stops at:

```text
Chunk 7
```

running the pipeline again must continue from the incomplete chunk rather than regenerating already completed chunks.

Maintain:

```text
dataset/generation_progress.json
```

Example:

```json
{
  "target": 300,
  "chunk_size": 10,
  "completed_chunks": [
    "chunk_0001",
    "chunk_0002",
    "chunk_0003"
  ],
  "current_chunk": "chunk_0004",
  "approved_count": 27,
  "generated_count": 40,
  "failed_count": 3
}
```

The system must be idempotent where practical.

---

# 7. Claude provider

Use Anthropic's official Claude Python SDK.

Use:

```text
anthropic
```

Read the API key from:

```text
ANTHROPIC_API_KEY
```

in `.env`.

Never hard-code the API key.

Example:

```env
ANTHROPIC_API_KEY=your_key_here
ANTHROPIC_MODEL=your_model_name
```

The model name must be configurable.

Do not hard-code a specific Claude model throughout the application.

Create:

```text
dataset/generation/providers/anthropic_provider.py
```

Responsibilities:

- initialize Claude client
- send structured generation requests
- send reviewer requests
- handle API errors
- retry transient failures
- return parsed structured objects
- expose token/cost information if available

Keep Claude-specific code isolated from the rest of the pipeline.

---

# 8. Strong structured output

Do NOT ask Claude for arbitrary JSON text and then attempt to repair malformed JSON using string manipulation.

Use structured output / JSON schema where supported.

Define a Pydantic model for the generated example.

Example conceptual structure:

```python
class InterviewMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class InterviewExample(BaseModel):
    id: str
    category: str
    topic: str
    level: Literal["junior", "mid", "senior"]
    question_type: str
    difficulty: int
    candidate_quality: str
    messages: list[InterviewMessage]
```

Add appropriate validation.

The exact schema should be designed carefully rather than copied blindly from this example.

---

# 9. Generated conversation structure

Every generated example should contain enough conversation to teach interviewer behavior.

For a normal evaluation example:

```text
System
  ↓
Interviewer question
  ↓
Candidate answer
  ↓
Interviewer evaluation
  ↓
Score
  ↓
Strengths
  ↓
Weaknesses
  ↓
Follow-up question
```

For multi-turn examples:

```text
System
  ↓
Interviewer question
  ↓
Candidate answer
  ↓
Evaluation
  ↓
Follow-up
  ↓
Candidate answer
  ↓
Evaluation
  ↓
Next question
  ↓
...
```

For some examples, include final interview summary behavior.

---

# 10. Score requirements

Use a 1–10 score.

The generated evaluation should explain the score.

Define a consistent scoring rubric:

```text
1–2:
Incorrect or almost no understanding.

3–4:
Weak understanding with major technical gaps.

5–6:
Partially correct but important gaps remain.

7–8:
Good answer with minor gaps.

9–10:
Excellent answer with strong technical reasoning,
depth, trade-offs, and practical understanding.
```

Do not generate arbitrary scores.

The evaluation must support the score.

For example, don't generate:

```text
Score: 9/10

The candidate does not understand RAG.
```

The score and evaluation must be internally consistent.

---

# 11. Adaptive follow-up behavior

This is one of the most important parts of the dataset.

The interviewer must respond differently depending on candidate quality.

### Weak answer

The interviewer should:

- identify the misunderstanding
- clarify the concept
- ask a narrower follow-up
- avoid immediately jumping to an extremely difficult question

### Partial answer

The interviewer should:

- acknowledge what is correct
- identify missing elements
- probe the missing area

### Strong answer

The interviewer should:

- acknowledge the answer
- ask a deeper question
- introduce trade-offs
- explore production considerations
- test reasoning rather than memorization

### Excellent answer

The interviewer may ask:

- architecture trade-offs
- scalability
- cost
- latency
- reliability
- security
- evaluation
- production failure scenarios

This behavior should be explicitly encoded in the generator prompt.

---

# 12. Generation prompt

Create:

```text
dataset/generation/prompts/generator.md
```

The generator prompt must instruct Claude to:

1. Generate NEW examples.
2. Follow the supplied topic, level, difficulty, and question type.
3. Avoid copying existing examples.
4. Create realistic candidate answers.
5. Create interviewer evaluations.
6. Assign a justified score.
7. Identify strengths.
8. Identify weaknesses.
9. Generate an adaptive follow-up.
10. Maintain realistic interviewer behavior.
11. Avoid repetitive templates.
12. Use technically correct AI Engineering concepts.
13. Prefer practical engineering scenarios over textbook definitions.
14. Vary wording and conversation structure.
15. Generate diverse candidate quality.

The generator receives the current batch specification from Python.

Do not hard-code the topic distribution into the prompt.

---

# 13. Existing examples as reference

Load the existing 26 examples from:

```text
dataset/seeds/
```

or from the existing dataset location if that is where they currently exist.

Use them as **style and quality references**, not as content to copy.

The generator should receive a small representative sample rather than the entire dataset on every request if the dataset becomes large.

Implement a mechanism such as:

```text
reference_examples_per_chunk: 5
```

Select diverse reference examples.

Do not repeatedly send thousands of examples to Claude.

---

# 14. Automated validation

Every generated example must pass automated validation before Claude review.

Implement:

```text
schema_validator.py
quality_validator.py
duplicate_detector.py
```

### Schema validation

Check:

- required fields
- valid roles
- valid level
- valid question type
- valid difficulty
- non-empty messages
- correct message ordering
- valid IDs

### Quality validation

Check:

- minimum conversation length
- candidate answer exists
- evaluation exists
- score exists
- strengths exist
- weaknesses exist
- follow-up exists
- follow-up is not identical to original question
- content is relevant to AI Engineering
- score is within 1–10

### Duplicate detection

Detect:

- exact duplicate questions
- normalized duplicate questions
- highly similar questions
- duplicate conversation structures

Use deterministic normalization first.

If practical, add semantic similarity later.

Do NOT require an external vector database for duplicate detection.

---

# 15. Claude reviewer agent

Create:

```text
dataset/generation/agents/reviewer_agent.py
```

The reviewer receives a generated example and evaluates:

### Technical correctness

Is the technical content accurate?

### Interview quality

Does the interviewer behave realistically?

### Score consistency

Does the score match the candidate's answer?

### Follow-up quality

Does the follow-up logically depend on the candidate's answer?

### Difficulty

Is the question appropriate for Junior/Mid/Senior?

### Diversity

Is this too similar to existing examples?

Return a structured review.

Example conceptual result:

```json
{
  "approved": true,
  "technical_score": 9,
  "interviewer_behavior_score": 8,
  "scoring_consistency_score": 9,
  "followup_score": 9,
  "overall_score": 9,
  "issues": [],
  "suggested_changes": []
}
```

Set an approval threshold in configuration.

Example:

```yaml
review:
  minimum_score: 8
```

Do not automatically approve examples below the threshold.

---

# 16. Hybrid approval workflow

The final decision must be:

```text
Automated validation
        ↓
Claude review
        ↓
Human review
        ↓
APPROVED / REJECTED / REGENERATE
```

Claude should NOT have final authority.

Human approval is required before an example enters:

```text
dataset/generated/approved/
```

This is important because synthetic technical data can contain subtle errors.

---

# 17. Streamlit review application

Create:

```text
dataset_review/app.py
```

Run with:

```bash
streamlit run dataset_review/app.py
```

The Streamlit application should provide a dataset-review dashboard.

### Dashboard

Display:

```text
Total generated
Validated
Claude approved
Pending human review
Human approved
Rejected
Regeneration queue
```

### Chunk selector

Allow selecting:

```text
Chunk 1
Chunk 2
Chunk 3
...
```

Show chunk status:

```text
generated
validated
reviewed
approved
completed
```

### Example review page

Display:

```text
ID
Category
Topic
Level
Question Type
Difficulty
Candidate Quality
```

Then display the conversation in readable chat format.

For example:

```text
Interviewer
What is RAG?

Candidate
...

Interviewer
Score: 6/10

Strengths
...

Weaknesses
...

Follow-up
...
```

Also show the Claude review.

---

# 18. Manual review controls

Each example must have buttons:

```text
Approve
Reject
Regenerate
```

Optional:

```text
Edit
```

If `Approve`:

Move/save it to:

```text
dataset/generated/approved/
```

If `Reject`:

Record the rejection reason.

If `Regenerate`:

Put it into a regeneration queue.

Do not delete the original generated example.

Keep the history.

---

# 19. Regeneration

When an example is rejected, regeneration should use the rejection reason.

For example:

```text
Rejected because:
"Follow-up does not depend on candidate answer."
```

The next Claude request should explicitly include:

```text
Previous example:
...

Reviewer feedback:
...

Generate a replacement that fixes the identified issue.
```

This creates an iterative generation loop rather than blindly generating another example.

---

# 20. Generation plan configuration

Create:

```text
dataset/generation_config.yaml
```

Support something like:

```yaml
project:
  target_examples: 300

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

topics:
  Python: 20
  Machine Learning: 25
  Deep Learning: 15
  LLM Fundamentals: 25
  RAG: 30
  Vector Databases: 20
  AI Agents: 25
  Fine-Tuning: 20
  Evaluation: 20
  Inference: 15
  LLMOps: 15
  MLOps: 10
  AI Security: 10
  System Design: 30
  Behavioral: 20

question_types:
  conceptual: 60
  practical: 80
  troubleshooting: 50
  system_design: 40
  behavioral: 20
  multi_turn: 40
  opening: 10
```

The exact numbers are configurable.

Implement validation so the topic/question-type totals don't silently conflict with the overall target.

---

# 21. Generation planning

Before generating examples, create a plan.

For example:

```text
target = 300

chunk_size = 10

number_of_chunks = 30
```

But the chunks should not all use the same topic.

Generate a balanced plan such as:

```text
chunk_0001
topic: RAG
level: mid
type: practical

chunk_0002
topic: Python
level: junior
type: troubleshooting

chunk_0003
topic: AI Agents
level: senior
type: system_design
```

etc.

The planner should ensure the overall target distribution is respected.

Create:

```text
dataset/generation/pipeline/chunk_manager.py
```

to handle this.

---

# 22. CLI

Create:

```text
dataset/generation/cli.py
```

Support commands such as:

```bash
python -m dataset.generation.cli plan
```

Create the generation plan.

```bash
python -m dataset.generation.cli generate
```

Generate the next pending chunks.

```bash
python -m dataset.generation.cli generate --chunks 3
```

Generate only 3 chunks.

```bash
python -m dataset.generation.cli review
```

Run Claude review on pending examples.

```bash
python -m dataset.generation.cli status
```

Display progress.

```bash
python -m dataset.generation.cli retry
```

Regenerate failed/rejected examples.

Do not require all 300 examples to be generated in one command.

---

# 23. Safety against accidental API spending

Implement limits.

Configuration:

```yaml
limits:
  max_examples_per_run: 30
  max_chunks_per_run: 3
```

Require explicit configuration changes to generate more.

Display before generation:

```text
Generation request:
Target examples: 30
Chunks: 3
Estimated API calls: ...
Proceed? [y/N]
```

This prevents accidental large API usage.

---

# 24. Logging

Every generation should produce useful logs.

Example:

```text
[INFO] Starting generation
[INFO] Target: 300
[INFO] Chunk size: 10
[INFO] Processing chunk_0004
[INFO] Claude generation completed
[INFO] Generated: 10
[INFO] Valid: 9
[INFO] Invalid: 1
[INFO] Duplicate: 1
[INFO] Claude approved: 8
[INFO] Pending human review: 8
```

Use Python logging rather than random print statements throughout the code.

---

# 25. Dependencies

Update `requirements.txt` with only necessary dependencies.

Expected core dependencies include:

```text
anthropic
pydantic
python-dotenv
pyyaml
streamlit
```

Use existing project dependencies where possible.

Do not introduce LangChain, LangGraph, CrewAI, AutoGen, or another agent framework unless there is a concrete need.

For this first version, plain Python orchestration is preferred.

---

# 26. Environment configuration

Create/update:

```text
.env.example
```

with:

```env
ANTHROPIC_API_KEY=
ANTHROPIC_MODEL=
```

Never commit `.env`.

Ensure `.gitignore` excludes:

```text
.env
dataset/generated/raw/
dataset/generated/validated/
dataset/generated/reviewed/
dataset/generated/approved/
dataset/generation_progress.json
```

if appropriate for the repository.

However, decide carefully whether approved datasets should be committed. Approved datasets may be valuable project artifacts and should not automatically be ignored.

---

# 27. Important separation of concerns

Do NOT mix:

```text
Dataset Generation Agent
```

with:

```text
Interview Coach inference application
```

The existing:

```text
app/app.py
```

is the actual Interview Coach.

The new:

```text
dataset_review/app.py
```

is the dataset-generation review interface.

They must remain independent.

---

# 28. Do not train the model yet

This task ends when we have:

```text
Generation Plan
      ↓
Chunk Generation
      ↓
Automated Validation
      ↓
Claude Review
      ↓
Streamlit Human Review
      ↓
Approved Dataset
```

Do not implement Unsloth training in this task.

Do not modify the training configuration unless required to ensure future compatibility.

---

# 29. First implementation milestone

Do NOT implement every feature simultaneously.

Build in this order:

### Milestone 1

Implement:

- Claude provider
- Pydantic dataset schema
- generator agent
- one chunk generation
- JSONL storage

Test with:

```text
chunk_size = 3
```

and verify that 3 valid examples are generated.

### Milestone 2

Add:

- automated validation
- duplicate detection
- retry
- progress tracking

Test with:

```text
3 chunks × 3 examples
```

### Milestone 3

Add:

- Claude reviewer
- review results
- regeneration queue

### Milestone 4

Build Streamlit review UI.

### Milestone 5

Connect the entire pipeline.

Only after these milestones work should the default chunk size be increased to 10.

---

# 30. Acceptance criteria

The implementation is complete only when the following workflow works:

```bash
python -m dataset.generation.cli plan
```

creates a generation plan.

Then:

```bash
python -m dataset.generation.cli generate --chunks 1
```

generates one chunk.

Then:

```bash
python -m dataset.generation.cli review
```

runs Claude quality review.

Then:

```bash
streamlit run dataset_review/app.py
```

opens the review interface.

I can inspect the generated examples and:

```text
Approve
Reject
Regenerate
```

Approved examples are saved separately from rejected examples.

If the process is interrupted, running generation again resumes instead of duplicating previous chunks.

The pipeline must preserve:

```text
source
generation metadata
review metadata
approval status
rejection reason
regeneration history
```

for each example.

---

# 31. Code quality requirements

Use:

- Python 3.12
- type hints
- Pydantic models
- clear modules
- small functions
- structured logging
- error handling
- docstrings where useful
- configuration instead of hard-coded values

Do not over-engineer.

Do not add a database.

Do not add Docker.

Do not add authentication.

Do not add a backend API.

Do not add a message queue.

JSON/JSONL + YAML + Python are sufficient for this version.

Before finishing, provide:

1. Final folder structure.
2. Files created/modified.
3. Installation command.
4. `.env` setup.
5. Command to generate one test chunk.
6. Command to launch Streamlit review.
7. Example generated dataset record.
8. Explanation of how resume/retry works.
9. Known limitations.
10. Recommended next development step.

Start by inspecting the existing `ai-interview-coach` repository and its current dataset files. Do not overwrite existing data or existing application code without checking it first.