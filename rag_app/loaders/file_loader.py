import os
import tempfile
from typing import List

import fitz  # PyMuPDF
import docx2txt

from llama_index.core.schema import Document


def _read_pdf(path: str) -> str:
    with fitz.open(path) as doc:
        return "\n".join([p.get_text() for p in doc])


def _read_docx(path: str) -> str:
    return docx2txt.process(path) or ""


def _read_text(path: str) -> str:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()


def load_files_to_documents(uploaded_files) -> List[Document]:
    docs: List[Document] = []
    for uploaded in uploaded_files:
        ext = os.path.splitext(uploaded.name)[1].lower()
        with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
            tmp.write(uploaded.read())
            tmp_path = tmp.name
        try:
            if ext == ".pdf":
                text = _read_pdf(tmp_path)
            elif ext == ".docx":
                text = _read_docx(tmp_path)
            elif ext in {".txt", ".md"}:
                text = _read_text(tmp_path)
            else:
                # ignore unsupported; Streamlit can warn at caller
                text = ""
            text = text.strip()
            if text:
                docs.append(Document(text=text, metadata={"source": uploaded.name}))
        finally:
            try:
                os.unlink(tmp_path)
            except Exception:
                pass
    return docs
