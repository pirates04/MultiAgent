from typing import List, Dict, Any

class Reranker:
    """Reranks retrieved documents based on relevance metrics."""

    def __init__(self, model_name: str = "mock"):
        self.model_name = model_name
        # In production, we'd initialize the cross-encoder:
        # from sentence_transformers import CrossEncoder
        # self.model = CrossEncoder(model_name)
        self.model = None

    def rerank(self, query: str, documents: List[Dict[str, Any]], k: int = 3) -> List[Dict[str, Any]]:
        if not documents:
            return []

        # Simple semantic-overlap based reranking fallback that works offline instantly
        query_words = set(query.lower().split())
        
        reranked = []
        for doc in documents:
            doc_words = set(doc["text"].lower().split())
            intersection = query_words.intersection(doc_words)
            union = query_words.union(doc_words)
            
            jaccard_score = len(intersection) / len(union) if union else 0.0
            
            # Combine the original retrieval score with our overlap boost
            boosted_score = (doc.get("score", 0.5) * 0.7) + (jaccard_score * 0.3)
            
            reranked.append({
                "text": doc["text"],
                "metadata": doc["metadata"],
                "score": boosted_score
            })

        # Sort by boosted score
        reranked.sort(key=lambda x: x["score"], reverse=True)
        return reranked[:k]
