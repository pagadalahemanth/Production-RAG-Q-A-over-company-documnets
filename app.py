"""Minimal Streamlit UI for demoing role-based cited Q&A and full traces."""

import json
import os
from pathlib import Path
import streamlit as st

from qa_engine import QAEngine
from rag_pipeline import ALL_ROLES

TRACE_FOLDER = Path(__file__).resolve().parent / "traces"

st.set_page_config(page_title="Company Doc Q&A RAG", layout="wide")
st.title("Company Document Q&A (Permission-Aware & Cited)")


@st.cache_resource
def load_engine() -> QAEngine:
    return QAEngine()


if not os.getenv("COHERE_API_KEY", "").strip():
    st.error(
        "Cohere API key is missing. Create a `.env` file in the project folder, "
        "set `COHERE_API_KEY` to your own key, then restart Streamlit.",
        title="Configure your Cohere API key",
    )
    st.code(
        "Copy-Item .env.example .env\n"
        "# Edit .env and replace the COHERE_API_KEY placeholder with your key\n"
        "streamlit run app.py",
        language="powershell",
    )
    st.stop()


engine = load_engine()

col1, col2 = st.columns([2, 1])
with col1:
    question = st.text_input(
        "Ask a company question:",
        value="What was Q3 2026 total revenue?",
    )
with col2:
    user_role = st.selectbox("Select User Role:", ALL_ROLES, index=0)
    use_reranker = st.checkbox("Enable Cross-Encoder Reranker", value=False)

if st.button("Ask", type="primary") and question.strip():
    with st.spinner("Retrieving allowed chunks and generating cited answer..."):
        result = engine.answer(question, user_role, use_reranker=use_reranker)

    st.subheader("Answer")
    if result["grounded"]:
        st.success(result["answer"])
    else:
        st.warning(result["answer"])

    st.caption(f"Role: `{result['user_role']}` | Grounded: `{result['grounded']}` | Trace ID: `{result['trace_id']}`")

    if result["citations"]:
        st.subheader("Citations")
        for c in result["citations"]:
            st.markdown(f"**[{c['ref']}] {c['title']}** (`{c['doc_id']}` / `{c['chunk_id']}`)")
            st.code(c["excerpt"], language=None)

    with st.expander("JSON Response Payload"):
        st.json(result)

    trace_path = TRACE_FOLDER / f"{result['trace_id']}.json"
    if trace_path.exists():
        with st.expander(f"Full Execution Trace ({result['trace_id']})"):
            st.json(json.loads(trace_path.read_text(encoding="utf-8")))
