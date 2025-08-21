import os
import shutil
import streamlit as st
from dotenv import load_dotenv

# Local modules
from loaders.file_loader import load_files_to_documents
from indexes.llamaindex_utils import (
    INDEX_PATH,
    init_settings,
    create_index,
    load_index,
    get_docs_from_index,
)
from retrievers.hybrid import build_hybrid_retriever, lc_docs_to_li_nodes
from prompts.templates import QA_TEMPLATE, SYSTEM_RULES

from llama_index.core.response_synthesizers import get_response_synthesizer

load_dotenv()

st.set_page_config(page_title="🧭 JLP RAG App (LI × LC)", layout="wide")
st.title("🧭 RAG Assistant for Jamaica Labour Party — LlamaIndex × LangChain")

# --- Sidebar info
with st.sidebar:
    st.markdown("**Hybrid retrieval:** LlamaIndex vectors (FAISS) + LangChain BM25 + Ensemble")

# --- Session bootstrap
if "index" not in st.session_state:
    st.session_state.index, st.session_state.docs_cache = load_index(), None

# Convenience getters
li_index = st.session_state.index

# --- Controls
uploaded_files = st.file_uploader(
    "Upload PDFs / DOCX / TXT / MD", type=["pdf", "docx", "txt", "md"], accept_multiple_files=True
)
col1, col2 = st.columns(2)

with col1:
    if st.button("Index Files", type="primary"):
        if not uploaded_files:
            st.warning("Please select files to index.")
        else:
            with st.spinner("Indexing files…"):
                init_settings()
                docs = load_files_to_documents(uploaded_files)
                if not docs:
                    st.warning("No readable content detected.")
                else:
                    st.session_state.index = create_index(docs)
                    st.success(f"Indexed {len(docs)} documents.")
                    li_index = st.session_state.index

with col2:
    if st.button("Clear Index"):
        if os.path.exists(INDEX_PATH):
            shutil.rmtree(INDEX_PATH)
        st.session_state.index = None
        st.success("Index cleared.")

query = st.text_input("Ask about the JLP's work or policies:")
k = st.slider("Top-K (retrieval)", min_value=2, max_value=8, value=3)

if st.button("Ask") and query:
    if not st.session_state.index:
        st.warning("Please index files first.")
    else:
        with st.spinner("Retrieving & answering…"):
            # Build ensemble retriever (LangChain) over LI vectors + LC BM25
            docs_for_bm25 = get_docs_from_index(st.session_state.index)
            ensemble = build_hybrid_retriever(st.session_state.index, docs_for_bm25, k=k)

            # Hybrid retrieval via LangChain
            lc_docs = ensemble.get_relevant_documents(query)

            # Convert to LlamaIndex nodes and synthesize answer
            li_nodes = lc_docs_to_li_nodes(lc_docs)
            synthesizer = get_response_synthesizer(
                response_mode="compact",
                text_qa_template=QA_TEMPLATE.partial_format(system_rules=SYSTEM_RULES),
            )
            response = synthesizer.synthesize(query, li_nodes)
            answer = getattr(response, "response", str(response)).strip()

            st.subheader("Answer")
            st.write(answer)

            if lc_docs:
                st.markdown("**Sources**")
                seen = set()
                for i, d in enumerate(lc_docs, 1):
                    src = d.metadata.get("source", "unknown")
                    if src in seen:
                        continue
                    seen.add(src)
                    st.markdown(f"- [{i}] {src}")
