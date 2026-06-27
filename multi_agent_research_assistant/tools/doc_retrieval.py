from typing import List, Dict, Any
from multi_agent_research_assistant.retrieval.hybrid import HybridRetriever
from multi_agent_research_assistant.retrieval.reranking import Reranker

class DocRetrievalTool:
    """Retrieves document chunks matching user query using hybrid retrieval and reranking."""

    def __init__(self, hybrid_retriever: HybridRetriever, reranker: Reranker):
        self.name = "document_retrieval"
        self.description = "Retrieve relevant passages and document chunks from the uploaded internal knowledge base."
        self.retriever = hybrid_retriever
        self.reranker = reranker

    def run(self, query: str, k: int = 4) -> List[Dict[str, Any]]:
        # Retrieve candidate chunks
        candidates = self.retriever.retrieve(query, k=k*2)
        if not candidates:
            return []
            
        # Rerank candidates
        reranked = self.reranker.rerank(query, candidates, k=k)
        return reranked
