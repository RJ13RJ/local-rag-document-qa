"""Browser interface for the local RAG project."""

from pathlib import Path

import streamlit as st

from rag import ROOT, answer_question, ingest


UPLOAD_DIR = ROOT / "documents" / "uploads"
ALLOWED_TYPES = ["pdf", "txt", "md"]

st.set_page_config(page_title="Local Document Q&A", page_icon="📚", layout="wide")
st.title("Local Document Q&A")
st.caption("Upload documents, then ask questions. Your files and model run on this computer.")

with st.sidebar:
    st.header("1. Add documents")
    uploaded_files = st.file_uploader(
        "Choose PDF, text, or Markdown files",
        type=ALLOWED_TYPES,
        accept_multiple_files=True,
    )
    if st.button("Save uploaded files", disabled=not uploaded_files, use_container_width=True):
        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        saved = []
        for uploaded in uploaded_files:
            # Keep only the filename so an upload cannot choose a path outside this folder.
            safe_name = Path(uploaded.name).name
            target = UPLOAD_DIR / safe_name
            target.write_bytes(uploaded.getvalue())
            saved.append(safe_name)
        st.success(f"Saved {len(saved)} file(s).")

    st.header("2. Build the search index")
    if st.button("Index documents", type="primary", use_container_width=True):
        try:
            with st.spinner("Reading documents and creating searchable text…"):
                ingest(ROOT / "documents", announce=False)
            st.success("Index ready. You can ask questions now.")
        except RuntimeError as exc:
            st.error(str(exc))

    st.caption("The example document is already in the documents folder. Uploaded files are saved in documents/uploads.")

st.header("3. Ask a question")
with st.form("question_form"):
    question = st.text_input("Your question", placeholder="For example: What does RAG do?")
    top_k = st.slider("How many document passages to check", min_value=1, max_value=10, value=5)
    submitted = st.form_submit_button("Get answer", type="primary")

if submitted:
    if not question.strip():
        st.warning("Type a question first.")
    else:
        try:
            with st.spinner("Searching your documents and writing an answer…"):
                answer, sources = answer_question(question, top_k)
            st.subheader("Answer")
            st.write(answer)
            st.subheader("Passages found")
            for number, source in enumerate(sources, start=1):
                location = source["source"]
                if source["page"]:
                    location += f" — page {source['page']}"
                with st.expander(f"{number}. {location} (similarity {source['score']:.2f})"):
                    st.write(source["content"])
        except RuntimeError as exc:
            st.error(str(exc))

st.divider()
st.caption("Local prototype. Answers can be wrong; check the passages shown above.")
