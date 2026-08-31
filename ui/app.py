"""
Streamlit Chat UI for Enterprise Customer Support RAG.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st
from src.pipeline import SupportRAGPipeline


st.set_page_config(
    page_title="Enterprise Support RAG",
    page_icon="💼",
    layout="wide",
)

st.title("💼 Enterprise Customer Support Assistant")
st.caption("Multi-source RAG system for support executives")


@st.cache_resource
def load_pipeline(rebuild: bool = False):
    return SupportRAGPipeline(rebuild_index=rebuild)


# Sidebar
with st.sidebar:
    st.header("Settings")
    rebuild = st.button("🔄 Rebuild Index")
    top_k = st.slider("Top-K results", 3, 10, 5)
    st.markdown("---")
    st.markdown("### Data Sources")
    st.markdown("- Knowledge Base (FAQs, Guides)")
    st.markdown("- Historical Support Tickets")
    st.markdown("- Release Notes & Changelogs")
    st.markdown("---")
    st.info("Add more documents to the `data/` folders and rebuild the index.")


# Load pipeline
try:
    pipeline = load_pipeline(rebuild=rebuild)
except Exception as e:
    st.error(f"Failed to load pipeline: {e}")
    st.stop()

# Chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if "sources" in msg and msg["sources"]:
            with st.expander("Sources"):
                for s in msg["sources"]:
                    st.markdown(f"- **{s['source_type']}** — `{s['file_name']}`")

# Chat input
if prompt := st.chat_input("Ask a support question..."):
    # User message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Assistant response
    with st.chat_message("assistant"):
        with st.spinner("Searching knowledge base..."):
            result = pipeline.query(prompt, top_k=top_k)

        st.markdown(result["answer"])

        if result["sources"]:
            with st.expander("Sources used"):
                for s in result["sources"]:
                    st.markdown(f"- **{s['source_type']}** — `{s['file_name']}`")

        st.session_state.messages.append({
            "role": "assistant",
            "content": result["answer"],
            "sources": result["sources"],
        })
