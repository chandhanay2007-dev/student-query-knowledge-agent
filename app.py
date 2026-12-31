"""Student Query Knowledge Agent — Local Streamlit Q&A, retrieval, and analytics app."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

from knowledge_agent import (
    StudentKnowledgeAgent,
    format_query_log,
    load_knowledge_base,
    summarize_categories,
)

DATA_PATH = Path(__file__).parent / "data" / "student_faqs.csv"

st.set_page_config(
    page_title="Student Query Knowledge Agent",
    page_icon="🎓",
    layout="wide",
)


@st.cache_data
def get_base_dataframe(path_str: str) -> pd.DataFrame:
    """Cache the initial CSV load for fast reruns."""
    return load_knowledge_base(path_str)


def init_session_state() -> None:
    """Initialize knowledge base, query logs, and UI state."""
    if "kb_df" not in st.session_state:
        st.session_state.kb_df = get_base_dataframe(str(DATA_PATH))
    if "query_logs" not in st.session_state:
        st.session_state.query_logs = []
    if "sample_query" not in st.session_state:
        st.session_state.sample_query = ""


def main() -> None:
    init_session_state()
    agent = StudentKnowledgeAgent(st.session_state.kb_df)

    st.title("🎓 Student Query Knowledge Agent")
    st.caption(
        "100% local, zero-API-key knowledge retrieval using TF-IDF + cosine similarity "
        "with confidence thresholds, escalation guidance, and KB management."
    )

    # Sidebar controls
    with st.sidebar:
        st.header("Retrieval Settings")
        selected_category = st.selectbox(
            "Filter by Category",
            options=["All"] + agent.categories,
            index=0,
        )
        top_k = st.slider("Top-K Matches", min_value=1, max_value=6, value=3)
        confidence_threshold = st.slider(
            "Confidence Threshold",
            min_value=0.05,
            max_value=0.60,
            value=0.22,
            step=0.01,
            help="Queries below this blended similarity score are flagged for human advisor escalation.",
        )

        st.divider()
        st.header("Upload Custom KB (CSV)")
        uploaded = st.file_uploader(
            "Columns: faq_id, category, question, answer, tags",
            type=["csv"],
        )
        if uploaded is not None:
            try:
                uploaded_df = pd.read_csv(uploaded)
                _ = StudentKnowledgeAgent(uploaded_df)  # Validate schema
                st.session_state.kb_df = uploaded_df
                st.success(f"Loaded {len(uploaded_df)} entries.")
                st.rerun()
            except Exception as exc:
                st.error(f"Invalid CSV: {exc}")

        if st.button("Reset to Sample KB", use_container_width=True):
            st.session_state.kb_df = get_base_dataframe(str(DATA_PATH)).copy()
            st.rerun()

    # Top KPI strip
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Knowledge Base Entries", len(st.session_state.kb_df))
    col2.metric("Categories", len(agent.categories))
    col3.metric("Queries Asked (Session)", len(st.session_state.query_logs))
    logs_df = format_query_log(st.session_state.query_logs)
    resolved_rate = (
        f"{(logs_df['status'] == 'Answered').mean() * 100:.0f}%"
        if not logs_df.empty
        else "—"
    )
    col4.metric("Auto-Resolved Rate", resolved_rate)

    tab_ask, tab_kb, tab_add, tab_analytics = st.tabs(
        ["Ask a Query", "Knowledge Base Explorer", "Add FAQ Entry", "Session Analytics"]
    )

    # Tab 1: Interactive Q&A
    with tab_ask:
        st.subheader("Ask a Student Question")
        quick_prompts = [
            "How do I drop a class after add/drop ends?",
            "Missed my final exam because I was sick",
            "Reset campus wifi password",
            "Can I get credit for an internship?",
        ]
        q_cols = st.columns(len(quick_prompts))
        for idx, prompt in enumerate(quick_prompts):
            if q_cols[idx].button(prompt, key=f"quick_{idx}", use_container_width=True):
                st.session_state.sample_query = prompt

        query = st.text_input(
            "Enter your question",
            value=st.session_state.sample_query,
            placeholder="e.g., How do I check scholarship disbursement or request an official transcript?",
        )

        if st.button("Search Knowledge Base", type="primary") and query.strip():
            matches = agent.search(
                query=query,
                top_k=top_k,
                category=selected_category,
                min_score=0.0,
            )

            top_score = matches[0].score if matches else 0.0
            is_confident = bool(matches) and top_score >= confidence_threshold

            st.session_state.query_logs.append(
                {
                    "timestamp": datetime.now().strftime("%H:%M:%S"),
                    "query": query.strip(),
                    "category_filter": selected_category,
                    "top_score": top_score,
                    "status": "Answered" if is_confident else "Escalated",
                }
            )

            if is_confident:
                best = matches[0]
                st.success(
                    f"**Best Match ({best.faq_id} · {best.category} · Score: {best.score:.2f})**"
                )
                st.markdown(f"**Matched Question:** {best.question}")
                st.write(best.answer)
            else:
                st.warning(
                    "Low confidence match — recommend escalating this query to an academic advisor "
                    "or student support desk."
                )

            if len(matches) > 1:
                st.markdown("### Related Matches")
                for match in matches[1:]:
                    with st.expander(
                        f"[{match.score:.2f}] {match.question} ({match.category})"
                    ):
                        st.write(match.answer)
                        st.caption(f"ID: {match.faq_id} | Tags: {match.tags}")

    # Tab 2: Browse & export KB
    with tab_kb:
        st.subheader("Knowledge Base Explorer")
        search_filter = st.text_input("Filter table by keyword", "")
        view_df = st.session_state.kb_df.copy()
        if selected_category != "All":
            view_df = view_df[view_df["category"] == selected_category]
        if search_filter.strip():
            needle = search_filter.strip().lower()
            mask = view_df.apply(
                lambda r: needle in " ".join(r.astype(str)).lower(), axis=1
            )
            view_df = view_df[mask]

        st.dataframe(view_df, use_container_width=True, hide_index=True)
        st.download_button(
            "Download Current KB as CSV",
            data=st.session_state.kb_df.to_csv(index=False).encode("utf-8"),
            file_name="student_faqs_export.csv",
            mime="text/csv",
        )

    # Tab 3: Add new FAQ live
    with tab_add:
        st.subheader("Add a New FAQ to the Session Knowledge Base")
        with st.form("add_faq_form", clear_on_submit=True):
            new_category = st.text_input("Category", value="Academics")
            new_question = st.text_input("Question")
            new_answer = st.text_area("Answer", height=120)
            new_tags = st.text_input("Tags (comma-separated)", placeholder="advisor, exams, portal")
            submitted = st.form_submit_button("Add to Knowledge Base")

        if submitted:
            if new_question.strip() and new_answer.strip():
                updated_agent = agent.add_entry(
                    category=new_category,
                    question=new_question,
                    answer=new_answer,
                    tags=new_tags,
                )
                st.session_state.kb_df = updated_agent.kb_df
                st.success("Added FAQ entry and rebuilt the TF-IDF index.")
                st.rerun()
            else:
                st.error("Please provide both a question and an answer.")

    # Tab 4: Analytics
    with tab_analytics:
        st.subheader("Knowledge Base & Query Analytics")
        chart_col, log_col = st.columns([1, 1.3])
        with chart_col:
            st.markdown("**Entries by Category**")
            cat_summary = summarize_categories(st.session_state.kb_df)
            st.bar_chart(cat_summary.set_index("category"))

        with log_col:
            st.markdown("**Session Query Log**")
            logs_df = format_query_log(st.session_state.query_logs)
            if logs_df.empty:
                st.info("No queries logged yet. Ask a question in the first tab.")
            else:
                st.dataframe(logs_df, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
