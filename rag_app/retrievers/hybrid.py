from typing import List

# LangChain imports (handle version differences)
try:
    from langchain.retrievers import EnsembleRetriever
except Exception:  # older split
    from langchain_community.retrievers import EnsembleRetriever

try:
    from langchain_community.retrievers import BM25Retriever
except Exception:
    from langchain.retrievers import BM25Retriever

from langchain_core.documents import Document as LCDocument

from llama_index.core import Settings
from llama_index.core.schema import TextNode, NodeWithScore

from .adapters import LlamaIndexAsLangChainRetriever


def build_langchain_bm25_over_nodes(docs_llamaindex) -> BM25Retriever:
    """Build BM25 over the same nodes used for vectors (better alignment)."""
    nodes = Settings.node_parser.get_nodes_from_documents(docs_llamaindex)
    lc_docs = [
        LCDocument(page_content=n.get_content(), metadata=dict(n.metadata or {}))
        for n in nodes
    ]
    return BM25Retriever.from_documents(lc_docs)


def build_hybrid_retriever(index, docs_llamaindex: List, k: int = 3):
    """Combine LlamaIndex vector retriever with LangChain BM25 via an ensemble."""
    # 1) LlamaIndex vector retriever
    li_vec = index.as_retriever(similarity_top_k=k)
    lc_li = LlamaIndexAsLangChainRetriever(li_retriever=li_vec, top_k=k)

    # 2) BM25 over nodes
    bm25 = build_langchain_bm25_over_nodes(docs_llamaindex)

    # 3) Weighted ensemble (slight bias toward semantic vectors)
    ensemble = EnsembleRetriever(retrievers=[lc_li, bm25], weights=[0.7, 0.3])
    return ensemble


def lc_docs_to_li_nodes(lc_docs: List[LCDocument]) -> List[NodeWithScore]:
    """Convert LangChain docs into LlamaIndex nodes wrapped with scores."""
    nodes: List[NodeWithScore] = []
    for d in lc_docs:
        text_node = TextNode(text=d.page_content, metadata=dict(d.metadata or {}))
        nodes.append(NodeWithScore(node=text_node, score=1.0))  # Default score
    return nodes
