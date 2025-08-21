from typing import List
from langchain_core.retrievers import BaseRetriever
from langchain_core.documents import Document as LCDocument
from pydantic import Field


class LlamaIndexAsLangChainRetriever(BaseRetriever):
    """Wrap a LlamaIndex retriever so it can be used in LangChain ensembles."""

    li_retriever: any = Field(...)  # ✅ declare pydantic field
    top_k: int = Field(default=3)

    def _get_relevant_documents(self, query: str) -> List[LCDocument]:
        nodes = self.li_retriever.retrieve(query)
        docs: List[LCDocument] = []
        for n in nodes[: self.top_k]:
            docs.append(
                LCDocument(
                    page_content=n.get_content(),
                    metadata=dict(n.metadata or {}),
                )
            )
        return docs

    async def _aget_relevant_documents(self, query: str) -> List[LCDocument]:
        return self._get_relevant_documents(query)
