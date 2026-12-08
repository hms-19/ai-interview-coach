import streamlit as st


ROLES = [
    "AI Engineer",
    "Backend Developer",
    "Frontend Developer",
    "Full-Stack Developer",
    "DevOps Engineer",
]
LEVELS = ["Junior", "Mid-Level", "Senior"]
MODEL_OPTIONS = ["Mock interviewer", "Base model", "Fine-tuned model"]

FIRST_QUESTIONS = {
    "AI Engineer": {
        "Junior": "Can you walk me through a small machine learning project you built end to end, including how you split your data?",
        "Mid-Level": "How would you evaluate whether a fine-tuned model is better than a strong prompt and retrieval setup for a support assistant?",
        "Senior": "You need to ship an LLM feature with a fixed latency budget. How would you choose between prompting, retrieval, and distillation?",
    },
    "Backend Developer": {
        "Junior": "What is the difference between GET and POST, and which status codes would you return for validation errors?",
        "Mid-Level": "How would you design a POST /orders endpoint that handles validation, duplicate submissions, and partial failures?",
        "Senior": "A payment webhook can be delivered twice and out of order. How would you keep downstream state correct?",
    },
    "Frontend Developer": {
        "Junior": "When would you use state instead of a local variable in a React component?",
        "Mid-Level": "How would you keep a long list of items responsive when every row can be selected?",
        "Senior": "How would you structure a design system that works across several product teams?",
    },
    "Full-Stack Developer": {
        "Junior": "How would you fetch data from an API and handle loading and error states in the UI?",
        "Mid-Level": "How would you keep the frontend and API contracts in sync as the product changes?",
        "Senior": "How would you decide which behavior belongs on the client versus the server?",
    },
    "DevOps Engineer": {
        "Junior": "What is the difference between a container image and a container?",
        "Mid-Level": "How would you roll out a new application version with minimal downtime and a safe rollback path?",
        "Senior": "How would you design an observability strategy for a service with intermittent latency spikes?",
    },
}

FOLLOW_UPS = {
    "AI Engineer": [
        "How would you measure whether that approach beats a simple baseline?",
        "What would change if your training data were small and noisy?",
        "How would you debug a sudden drop in quality after deployment?",
    ],
    "Backend Developer": [
        "What happens if the worker crashes after doing the work but before recording success?",
        "How would you expose progress to clients without polling the database directly?",
        "Which database indexes would you add, and how would you verify they help?",
    ],
    "Frontend Developer": [
        "How would you test that behavior?",
        "What accessibility concerns would you check?",
        "How would your approach change on a slow mobile connection?",
    ],
    "Full-Stack Developer": [
        "How would you handle that failure on the client?",
        "How would you keep the API backwards compatible?",
        "What would you monitor after release?",
    ],
    "DevOps Engineer": [
        "How would you automate that check in the deployment pipeline?",
        "What would you alert on, and what would you deliberately not alert on?",
        "How would you reduce the mean time to recovery?",
    ],
}

STRENGTH_GENERIC = "You answered directly and stayed focused on the question."
WEAKNESSES_GENERIC = "Add a concrete example with measurable outcomes to make the answer more credible."


def make_feedback(answer: str, role: str, level: str, question_number: int):
    word_count = len(answer.split())
    score = min(10, max(2, 4 + word_count // 8))

    if word_count >= 25:
        strength = "You gave a detailed answer with enough context to follow your reasoning."
    else:
        strength = STRENGTH_GENERIC

    if word_count < 25:
        weakness = WEAKNESSES_GENERIC
    else:
        weakness = "You did not state the trade-off explicitly, so the interviewer has to infer why you chose that approach."

    improved = (
        f"For a {level.lower()} {role} interview, a stronger answer would use the STAR format: "
        "state the situation, the task, the action you took, and a measurable result."
    )
    follow_up = FOLLOW_UPS[role][(question_number - 1) % len(FOLLOW_UPS[role])]

    feedback = (
        f"**Score: {score}/10**\n\n"
        f"**Strengths:** {strength}\n\n"
        f"**Areas to improve:** {weakness}\n\n"
        f"**Stronger answer:** {improved}\n\n"
        f"**Follow-up:** {follow_up}"
    )
    return feedback, score


def start_interview():
    name = st.session_state.get("setup_name", "").strip()
    role = st.session_state.get("setup_role")
    level = st.session_state.get("setup_level")

    if not name or not role or not level:
        st.error("Please complete all fields before starting the interview.")
        return

    st.session_state.candidate_name = name
    st.session_state.role = role
    st.session_state.level = level
    st.session_state.stage = "chat"
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": (
                f"Hi {name}, welcome to your {role} interview at the {level.lower()} level. "
                "I will ask one question at a time, give short feedback after each answer, "
                "and finish with a simple summary. "
                f"{FIRST_QUESTIONS[role][level]}"
            ),
        }
    ]
    st.session_state.question_count = 0
    st.session_state.scores = []
    st.session_state.interview_ended = False
    st.rerun()


def reset_interview():
    st.session_state.stage = "setup"
    st.session_state.candidate_name = ""
    st.session_state.messages = []
    st.session_state.question_count = 0
    st.session_state.scores = []
    st.session_state.interview_ended = False
    st.rerun()


def render_setup():
    st.title("AI Interview Coach")
    st.subheader("Practice real-world technical interviews with your AI interviewer.")
    st.write("Set up your interview to begin.")

    with st.form("interview_setup", clear_on_submit=False):
        st.text_input("Candidate Name:", key="setup_name", placeholder="Enter your name")
        st.selectbox("Target Job Role:", ROLES, key="setup_role")
        st.selectbox("Experience Level:", LEVELS, key="setup_level")
        submitted = st.form_submit_button("Start Interview", type="primary")
        if submitted:
            start_interview()

    st.caption("This first version uses a mock interviewer; no model is loaded yet.")


def render_summary():
    st.divider()
    st.subheader("Interview summary")

    average = round(sum(st.session_state.scores) / len(st.session_state.scores), 1) if st.session_state.scores else "N/A"
    col1, col2 = st.columns(2)
    col1.metric("Total questions answered", st.session_state.question_count)
    col2.metric("Overall performance score", f"{average}/10" if average != "N/A" else "N/A")

    st.markdown("**Strengths**")
    st.write("- Clear, direct answers")
    st.write("- Willingness to work through follow-up questions")

    st.markdown("**Areas for improvement**")
    st.write("- Add specific examples and measurable results")
    st.write("- State trade-offs and assumptions explicitly")

    st.markdown("**Recommendations**")
    st.write("- Review one real project story using the STAR format")
    st.write(f"- Practice more {st.session_state.role} questions at the {st.session_state.level.lower()} level")

    if st.button("Start a new interview"):
        reset_interview()


def render_chat():
    st.title("AI Interview Coach")
    st.caption(
        f"Candidate: **{st.session_state.candidate_name}**  |  "
        f"Role: **{st.session_state.role}**  |  "
        f"Level: **{st.session_state.level}**"
    )

    status = "Interview ended" if st.session_state.interview_ended else "Interview in Progress"
    st.markdown(f"**Status:** {status}")

    if not st.session_state.interview_ended:
        if st.button("End interview"):
            st.session_state.interview_ended = True
            st.rerun()

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    if st.session_state.interview_ended:
        render_summary()
        st.stop()

    answer = st.chat_input("Type your answer...")
    if answer:
        with st.chat_message("user"):
            st.markdown(answer)
        st.session_state.messages.append({"role": "user", "content": answer})
        st.session_state.question_count += 1

        with st.chat_message("assistant"):
            with st.spinner("Evaluating your answer..."):
                feedback, score = make_feedback(
                    answer,
                    st.session_state.role,
                    st.session_state.level,
                    st.session_state.question_count,
                )
            st.markdown(feedback)

        st.session_state.messages.append({"role": "assistant", "content": feedback})
        st.session_state.scores.append(score)
        st.rerun()


def main():
    st.set_page_config(page_title="AI Interview Coach", page_icon="🎤", layout="centered")
    st.markdown(
        """
        <style>
        .block-container { max-width: 860px; padding-top: 2rem; }
        .stChatMessage { border-radius: 12px; }
        </style>
        """,
        unsafe_allow_html=True,
    )

    defaults = {
        "stage": "setup",
        "candidate_name": "",
        "role": ROLES[0],
        "level": LEVELS[0],
        "model_choice": MODEL_OPTIONS[0],
        "messages": [],
        "question_count": 0,
        "scores": [],
        "interview_ended": False,
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)

    with st.sidebar:
        st.selectbox("Model", MODEL_OPTIONS, key="model_choice")
        if st.session_state.model_choice != MODEL_OPTIONS[0]:
            st.info("Model inference is not implemented yet. The mock interviewer is used for now.")

    if st.session_state.stage == "setup":
        render_setup()
    else:
        render_chat()


if __name__ == "__main__":
    main()
