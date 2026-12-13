"""Minimal Streamlit UI for Talent Market Scout Agent."""

from __future__ import annotations

import os
import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import streamlit as st
from langgraph.types import Command

from scout.graph import build_graph

MAX_RUNS_PER_SESSION = 5

NODE_LABELS: dict[str, str] = {
    "intake": "Parsing hiring request & currency preference",
    "assess_clarity": "Checking role & location clarity",
    "ask_user": "Waiting for user clarification",
    "plan_search": "Building Adzuna search plan",
    "approve_plan": "Waiting for search plan approval",
    "fetch": "Fetching job postings from Adzuna",
    "extract_batch": "Extracting relevance & concrete skills (batch)",
    "evaluate_coverage": "Evaluating posting coverage",
    "broaden": "Broadening search parameters",
    "compute_stats": "Computing deterministic market metrics",
    "generate_brief": "Generating grounded brief & Markdown",
}


def _load_streamlit_secrets() -> None:
    """Populate os.environ from Streamlit Community Cloud secrets if present."""
    try:
        for key in ("ADZUNA_APP_ID", "ADZUNA_APP_KEY", "GOOGLE_API_KEY", "GEMINI_MODEL", "GEMINI_FALLBACK_MODEL"):
            if not os.getenv(key) and key in st.secrets:
                os.environ[key] = str(st.secrets[key])
    except Exception:
        pass


@st.cache_resource
def get_scout_graph():
    """Compile and cache the LangGraph StateGraph (preserves checkpointer across reruns)."""
    return build_graph()


def _run_with_progress(graph, graph_input, cfg: dict) -> tuple[dict | None, dict | None]:
    """Stream graph updates with per-step progress, returning (pending_interrupt, final_values)."""
    with st.status("Running Talent Market Scout...", expanded=True) as status:
        for chunk in graph.stream(graph_input, config=cfg, stream_mode="updates"):
            for node_name in chunk:
                if node_name == "__interrupt__":
                    continue
                label = NODE_LABELS.get(node_name, node_name)
                status.write(f"Completed: **{label}**")

        snapshot = graph.get_state(cfg)
        pending = None
        for task in snapshot.tasks:
            if task.interrupts:
                pending = task.interrupts[0].value
                break

        if pending is not None:
            status.update(label="Paused for input", state="complete")
            return pending, None

        status.update(label="Brief ready", state="complete")
        return None, dict(snapshot.values)


def main() -> None:
    st.set_page_config(page_title="Talent Market Scout", layout="centered")
    _load_streamlit_secrets()

    st.title("Talent Market Scout Agent")
    st.caption("Evidence-backed talent market briefs powered by LangGraph, Gemini, and Adzuna Jobs API.")

    if "user_id" not in st.session_state:
        st.session_state.user_id = str(uuid.uuid4())
    if "thread_id" not in st.session_state:
        st.session_state.thread_id = str(uuid.uuid4())
    if "run_count" not in st.session_state:
        st.session_state.run_count = 0
    if "pending_interrupt" not in st.session_state:
        st.session_state.pending_interrupt = None
    if "last_result" not in st.session_state:
        st.session_state.last_result = None

    with st.sidebar:
        st.subheader("Session Controls")
        st.write(f"Runs used: {st.session_state.run_count} / {MAX_RUNS_PER_SESSION}")
        enable_plan_approval = st.checkbox("Require search plan approval (HITL)", value=False)
        if st.button("New Session / Reset"):
            st.session_state.thread_id = str(uuid.uuid4())
            st.session_state.pending_interrupt = None
            st.session_state.last_result = None
            st.rerun()

    request_text = st.text_input(
        "Hiring Request",
        placeholder="e.g., Data Analyst, Bangalore  or  Engineer, Texas",
    )

    if st.button("Run Scout", type="primary", disabled=not request_text.strip()):
        if st.session_state.run_count >= MAX_RUNS_PER_SESSION:
            st.error(f"Per-session limit reached ({MAX_RUNS_PER_SESSION} runs) to protect API quota.")
        else:
            st.session_state.thread_id = str(uuid.uuid4())
            st.session_state.run_count += 1
            st.session_state.pending_interrupt = None
            st.session_state.last_result = None

            graph = get_scout_graph()
            cfg = {
                "configurable": {"thread_id": st.session_state.thread_id, "user_id": st.session_state.user_id},
                "max_concurrency": 4,
            }
            pending, values = _run_with_progress(
                graph,
                {"raw_request": request_text.strip(), "enable_plan_approval": enable_plan_approval},
                cfg,
            )
            st.session_state.pending_interrupt = pending
            st.session_state.last_result = values

    # Handle HITL interrupt (clarification or optional plan approval)
    if st.session_state.pending_interrupt is not None:
        payload = st.session_state.pending_interrupt
        graph = get_scout_graph()
        cfg = {
            "configurable": {"thread_id": st.session_state.thread_id, "user_id": st.session_state.user_id},
            "max_concurrency": 4,
        }

        if payload.get("type") == "plan_approval":
            st.info("Review and approve or edit the Search Plan before fetching postings:")
            plan = payload["plan"]
            variants_str = st.text_input("Title variants (comma-separated)", value=", ".join(plan["title_variants"]))
            loc_str = st.text_input("Location", value=plan["location"])
            days_val = st.number_input("Max days old", min_value=1, max_value=365, value=int(plan["max_days_old"]))
            if st.button("Approve & Continue"):
                edited = {
                    "title_variants": [v.strip() for v in variants_str.split(",") if v.strip()] or plan["title_variants"],
                    "location": loc_str.strip(),
                    "max_days_old": int(days_val),
                }
                pending, values = _run_with_progress(graph, Command(resume=edited), cfg)
                st.session_state.pending_interrupt = pending
                st.session_state.last_result = values
                st.rerun()
        else:
            questions = payload.get("questions", [])
            round_num = payload.get("round", 1)
            st.warning(f"Clarification Needed (Round {round_num})")
            answers: dict[str, str] = {}
            with st.form(key=f"clarify_form_{round_num}"):
                for idx, q in enumerate(questions):
                    answers[q] = st.text_input(q, key=f"q_{round_num}_{idx}")
                submitted = st.form_submit_button("Submit Answers & Resume")
            if submitted:
                pending, values = _run_with_progress(graph, Command(resume=answers), cfg)
                st.session_state.pending_interrupt = pending
                st.session_state.last_result = values
                st.rerun()

    # Display brief + downloads
    if st.session_state.last_result is not None:
        res = st.session_state.last_result
        md = res.get("brief_markdown", "")
        brief = res.get("brief")
        st.markdown(md)

        col1, col2 = st.columns(2)
        with col1:
            if brief is not None:
                st.download_button(
                    "Download brief.json",
                    data=brief.model_dump_json(indent=2),
                    file_name="brief.json",
                    mime="application/json",
                )
        with col2:
            st.download_button(
                "Download brief.md",
                data=md,
                file_name="brief.md",
                mime="text/markdown",
            )


if __name__ == "__main__":
    main()
