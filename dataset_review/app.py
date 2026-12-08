"""Streamlit human-review dashboard for the dataset generation pipeline."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dataset.generation.config import GenerationConfig, load_config
from dataset.generation.pipeline.chunk_manager import load_plan
from dataset.generation.pipeline.progress_manager import Progress, ProgressManager
from dataset.generation.pipeline.review_actions import apply_human_decision
from dataset.generation.storage import StoredExample, load_chunk, load_stage

STATUS_FILTERS = ("pending", "approved", "rejected", "regenerate", "all")


def reviewed_items(config: GenerationConfig) -> list[StoredExample]:
    return [StoredExample.model_validate(record) for record in load_stage(config, "reviewed")]


def render_dashboard(config: GenerationConfig, progress: Progress, items: list[StoredExample]) -> None:
    st.header("Dataset review dashboard")
    queue_count = sum(1 for item in progress.regeneration_queue if item.status == "queued")
    metrics = {
        "Total generated": len(load_stage(config, "raw")),
        "Validated": len(load_stage(config, "validated")),
        "Claude approved": sum(1 for item in items if item.metadata.review and item.metadata.review.approved),
        "Pending human review": sum(1 for item in items if item.metadata.approval.status == "pending"),
        "Human approved": sum(1 for item in items if item.metadata.approval.status == "approved"),
        "Rejected": sum(1 for item in items if item.metadata.approval.status == "rejected"),
        "Regeneration queue": queue_count,
    }
    columns = st.columns(4)
    for index, (label, value) in enumerate(metrics.items()):
        columns[index % 4].metric(label, value)


def render_conversation(item: StoredExample) -> None:
    st.subheader("Conversation")
    for message in item.example.messages:
        if message.role == "system":
            with st.expander("System instructions"):
                st.write(message.content)
            continue
        name = "Interviewer" if message.role == "assistant" else "Candidate"
        with st.chat_message(message.role):
            st.markdown(f"**{name}**")
            st.markdown(message.content)
    if item.example.final_summary:
        with st.expander("Final interview summary"):
            st.write(item.example.final_summary)


def render_review(item: StoredExample) -> None:
    st.subheader("Claude review")
    review = item.metadata.review
    if review is None:
        st.info("Claude review has not run for this example yet.")
        return
    st.metric("Overall score", f"{review.overall_score}/10")
    columns = st.columns(4)
    for column, (label, value) in zip(
        columns,
        (
            ("Technical", review.technical_score),
            ("Interviewer", review.interviewer_behavior_score),
            ("Score consistency", review.scoring_consistency_score),
            ("Follow-up", review.followup_score),
        ),
    ):
        column.metric(label, f"{value}/10")
    st.write(f"Claude approval: {'yes' if review.approved else 'no'}")
    if review.issues:
        st.write("**Issues**")
        for issue in review.issues:
            st.write(f"- {issue}")
    if review.suggested_changes:
        st.write("**Suggested changes**")
        for change in review.suggested_changes:
            st.write(f"- {change}")


def render_metadata(item: StoredExample) -> None:
    example = item.example
    columns = st.columns(4)
    values = (
        ("ID", example.id),
        ("Topic", example.topic),
        ("Level", example.level),
        ("Question type", example.question_type),
        ("Difficulty", example.difficulty),
        ("Candidate quality", example.candidate_quality),
        ("Chunk", item.metadata.generation.chunk_id),
        ("Status", item.metadata.approval.status),
    )
    for index, (label, value) in enumerate(values):
        columns[index % 4].markdown(f"**{label}**\n\n{value}")
    with st.expander("Generation and review metadata"):
        st.json(item.metadata.model_dump(mode="json"))


def render_actions(config: GenerationConfig, progress: Progress, item: StoredExample) -> None:
    st.subheader("Human decision")
    reason = st.text_input(
        "Reason (required for Reject and Regenerate)",
        key=f"reason_{item.example.id}",
        placeholder="What should be fixed in the replacement?",
    )
    approve, reject, regenerate = st.columns(3)
    if approve.button("Approve", key=f"approve_{item.example.id}", type="primary"):
        apply_human_decision(config, progress, item.example.id, "approved")
        st.success("Approved and saved to dataset/generated/approved/")
        st.rerun()
    if reject.button("Reject", key=f"reject_{item.example.id}", disabled=not reason.strip()):
        apply_human_decision(config, progress, item.example.id, "rejected", reason)
        st.success("Rejected with reason recorded")
        st.rerun()
    if regenerate.button("Regenerate", key=f"regenerate_{item.example.id}", disabled=not reason.strip()):
        apply_human_decision(config, progress, item.example.id, "regenerate", reason)
        st.success("Added to the regeneration queue")
        st.rerun()


def render_example_picker(
    config: GenerationConfig,
    progress: Progress,
    chunk_id: str,
    items: list[StoredExample],
) -> StoredExample | None:
    st.subheader(f"Chunk {chunk_id}")
    state = progress.chunks.get(chunk_id)
    if state:
        st.caption(f"Chunk status: {state.status} | attempts: {state.attempts} | valid: {state.valid_count}")

    chunk_items = [item for item in items if item.metadata.generation.chunk_id == chunk_id]
    if not chunk_items:
        st.info("No reviewed examples in this chunk yet. Run generation and review first.")
        return None

    status_filter = st.selectbox("Decision filter", STATUS_FILTERS)
    if status_filter != "all":
        chunk_items = [item for item in chunk_items if item.metadata.approval.status == status_filter]
    if not chunk_items:
        st.info("No examples match this filter.")
        return None

    by_id = {item.example.id: item for item in chunk_items}
    return by_id[st.selectbox("Example", list(by_id))]


def main() -> None:
    st.set_page_config(page_title="Dataset Review", page_icon="✅", layout="wide")
    st.title("Dataset Generation Review")
    st.caption("Human approval is required before examples enter the approved dataset.")

    config = load_config()
    manager = ProgressManager(config)
    try:
        progress = manager.load()
        plan = load_plan(config)
    except FileNotFoundError as exc:
        st.error(f"{exc}. Run `python -m dataset.generation.cli plan` first.")
        st.stop()

    items = reviewed_items(config)
    render_dashboard(config, progress, items)

    options = [
        f"{chunk.chunk_id} ({(progress.chunks.get(chunk.chunk_id).status if chunk.chunk_id in progress.chunks else 'unknown')})"
        for chunk in plan.chunks
    ]
    choice = st.sidebar.selectbox("Chunk", options)
    selected = render_example_picker(config, progress, choice.split(" ")[0], items)
    if selected is None:
        return
    render_metadata(selected)
    render_conversation(selected)
    render_review(selected)
    render_actions(config, progress, selected)


if __name__ == "__main__":
    main()
