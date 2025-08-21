import os
from typing import List
import faiss

from llama_index.core import (
    StorageContext,
    Settings,
    VectorStoreIndex,
    load_index_from_storage,
    Document
)
from llama_index.vector_stores.faiss import FaissVectorStore
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.llms.ollama import Ollama

# =========================
# Config
# =========================
INDEX_PATH = "faiss_index"
EMBED_DIM = 768  # nomic-embed-text dimensionality
USE_HNSW = True  # set False if you want brute-force exact search
OLLAMA_URL = "http://127.0.0.1:11500"  # where Ollama is running


def init_settings():
    """Initialize LlamaIndex global settings (LLM, embeddings, chunking)."""
    Settings.llm = Ollama(
        model="llama3.1",
        base_url=OLLAMA_URL,
        request_timeout=120,
        temperature=0.2
    )
    Settings.embed_model = OllamaEmbedding(
        model_name="nomic-embed-text",
        base_url=OLLAMA_URL,
        normalize=True   # ensures cosine similarity when using L2
    )
    Settings.embed_batch_size = 32  # batch embeddings for speed
    Settings.chunk_size = 1000      # fewer chunks, faster search


def create_index(docs: List[Document]) -> VectorStoreIndex:
    """Create FAISS index (HNSW or Flat)."""
    init_settings()

    if USE_HNSW:
        # HNSW (Hierarchical Navigable Small World) for fast ANN search
        faiss_index = faiss.IndexHNSWFlat(EMBED_DIM, 32)  # 32 = neighbors
        faiss_index.hnsw.efConstruction = 200  # indexing tradeoff
        faiss_index.hnsw.efSearch = 64         # search tradeoff
    else:
        # Exact search (good for small datasets)
        faiss_index = faiss.IndexFlatL2(EMBED_DIM)

    vector_store = FaissVectorStore(faiss_index=faiss_index)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    index = VectorStoreIndex.from_documents(docs, storage_context=storage_context)
    index.storage_context.persist(persist_dir=INDEX_PATH)
    return index

from llama_index.vector_stores.faiss import FaissVectorStore

def load_index() -> VectorStoreIndex | None:
    """Load an existing FAISS index from disk."""
    if not os.path.exists(INDEX_PATH):
        return None

    init_settings()

    # Load FAISS index manually
    faiss_index_path = os.path.join(INDEX_PATH, "faiss.index")
    if not os.path.exists(faiss_index_path):
        return None

    faiss_index = faiss.read_index(faiss_index_path)
    vector_store = FaissVectorStore(faiss_index=faiss_index)

    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    index = load_index_from_storage(storage_context)
    return index



def get_docs_from_index(index: VectorStoreIndex) -> List[Document]:
    """Return original documents stored in index."""
    if index is None:
        return []
    return list(index.storage_context.docstore.docs.values())
