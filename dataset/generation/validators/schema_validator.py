"""Schema and conversation-order validation for stored interview examples."""

from __future__ import annotations

from dataset.generation.schemas.interview_example import InterviewExample

EXPECTED_ROLE_SEQUENCE_PREFIX = ("system", "assistant", "user")


def validate_schema(example: InterviewExample) -> list[str]:
    """Return structural problems with required fields, roles, IDs, and ordering."""

    issues: list[str] = []
    if not example.id.strip():
        issues.append("empty example id")
    if not example.category.strip():
        issues.append("empty category")
    messages = example.messages
    if not messages:
        issues.append("no messages")
        return issues
    if any(not message.content.strip() for message in messages):
        issues.append("empty message content")
    roles = [message.role for message in messages]
    if roles[0] != "system":
        issues.append("first message must be system")
    if roles.count("system") != 1:
        issues.append("system message must appear exactly once")
    if roles[1:3] != list(EXPECTED_ROLE_SEQUENCE_PREFIX[1:]):
        issues.append("conversation must start with an interviewer question and candidate answer")
    if roles[-1] != "assistant":
        issues.append("last message must be interviewer feedback or summary")
    for index, (previous, current) in enumerate(zip(roles, roles[1:]), start=1):
        if previous == current:
            is_final_summary = (
                current == "assistant"
                and index == len(roles) - 1
                and bool(example.final_summary)
                and messages[-1].content == example.final_summary
            )
            if not is_final_summary:
                issues.append(f"consecutive {current} messages")
    if not example.turns:
        issues.append("no turns")
    return issues

