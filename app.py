"""Streamlit interface for the Finance RAG assistant."""

import os
import tempfile

import streamlit as st

from ingest import get_collection, ingest_files
from rag import DEFAULT_TOP_K, answer_question

st.set_page_config(page_title="Finance RAG — Infosys Quarterly Results", layout="centered")
st.title("Finance RAG — Infosys Quarterly Results")
st.caption("Ask questions about Infosys's quarterly results. Answers are grounded only in the indexed PDFs.")

collection = get_collection()
existing_count = collection.count()

with st.sidebar:
    st.header("Index status")
    st.metric("Chunks currently stored", existing_count)
    st.caption("This reflects what's already persisted in chroma_db/, including from previous runs.")

st.subheader("1. Upload and index")
uploaded_files = st.file_uploader("Upload one or more quarterly results PDFs", type="pdf", accept_multiple_files=True)

if "index_confirmation" not in st.session_state:
    st.session_state.index_confirmation = None

if st.button("Index uploaded files", disabled=not uploaded_files):
    with st.spinner("Loading, chunking, and embedding..."):
        tmp_paths = []
        with tempfile.TemporaryDirectory() as tmp_dir:
            for f in uploaded_files:
                path = os.path.join(tmp_dir, f.name)
                with open(path, "wb") as out:
                    out.write(f.getbuffer())
                tmp_paths.append(path)
            n_files, n_chunks = ingest_files(tmp_paths)
    st.session_state.index_confirmation = f"{n_files} files processed, {n_chunks} chunks stored"
    st.rerun()

if st.session_state.index_confirmation:
    st.success(st.session_state.index_confirmation)

st.subheader("2. Ask a question")
question = st.text_input("Your question", placeholder="What was total revenue in the most recent quarter?")
top_k = st.slider("Number of chunks to retrieve (top_k)", min_value=3, max_value=8, value=DEFAULT_TOP_K)

if st.button("Ask", disabled=not question):
    if collection.count() == 0:
        st.warning("No documents indexed yet. Upload and index at least one PDF first.")
    else:
        with st.spinner("Retrieving context and asking Gemini..."):
            result = answer_question(question, top_k=top_k)

        st.markdown("### Answer")
        st.write(result["answer"])

        st.markdown("### Sources")
        if result["sources"]:
            for src in result["sources"]:
                st.markdown(f"- **{src['file']}**, page {src['page']}")
        else:
            st.caption("No sources retrieved.")
