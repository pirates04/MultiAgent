from typing import List, Dict, Any
from rank_bm25 import BM25Okapi
from multi_agent_research_assistant.vectorstore.manager import VectorStoreManager

class HybridRetriever:
    """Combines Dense Retrieval (embeddings) with Sparse Retrieval (BM25)."""
    
    def __init__(self, vectorstore_manager: VectorStoreManager):
        self.vectorstore = vectorstore_manager
        self.bm25 = None
        self._initialize_bm25()

    def _initialize_bm25(self):
        if not self.vectorstore.documents:
            self.bm25 = None
            return
            
        corpus = [doc["text"].lower().split() for doc in self.vectorstore.documents]
        self.bm25 = BM25Okapi(corpus)

    def retrieve(self, query: str, k: int = 5, dense_weight: float = 0.5) -> List[Dict[str, Any]]:
        self._initialize_bm25() # Ensure BM25 matches current state of documents
        
        if not self.vectorstore.documents:
            return []
            
        # 1. Dense retrieval
        dense_results = self.vectorstore.similarity_search(query, k=len(self.vectorstore.documents))
        dense_scores = {res["text"]: res["score"] for res in dense_results}
        
        # 2. Sparse retrieval (BM25)
        bm25_scores = {}
        if self.bm25:
            tokenized_query = query.lower().split()
            scores = self.bm25.get_scores(tokenized_query)
            
            # Normalize BM25 scores to [0, 1] range to make them comparable
            max_score = max(scores) if len(scores) > 0 else 0
            min_score = min(scores) if len(scores) > 0 else 0
            range_score = max_score - min_score
            
            for idx, doc in enumerate(self.vectorstore.documents):
                raw_score = scores[idx]
                norm_score = (raw_score - min_score) / range_score if range_score > 0 else 0.0
                bm25_scores[doc["text"]] = norm_score
        
        # 3. Combine scores
        combined_results = []
        for doc in self.vectorstore.documents:
            text = doc["text"]
            d_score = dense_scores.get(text, 0.0)
            s_score = bm25_scores.get(text, 0.0)
            
            # Weighted reciprocal score or direct combination
            combined_score = (dense_weight * d_score) + ((1.0 - dense_weight) * s_score)
            
            combined_results.append({
                "text": text,
                "metadata": doc["metadata"],
                "score": combined_score
            })
            
        # Sort and return top k
        combined_results.sort(key=lambda x: x["score"], reverse=True)
        return combined_results[:k]
