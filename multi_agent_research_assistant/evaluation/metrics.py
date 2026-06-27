import re
from typing import List, Dict, Any

class EvaluationMetrics:
    """Calculates factual consistency, relevance, and precision of generation."""

    @staticmethod
    def calculate_faithfulness(answer: str, contexts: List[str]) -> float:
        """Checks if answer claims are grounded in context."""
        if not contexts or not answer:
            return 0.0
            
        combined_context = " ".join(contexts).lower()
        sentences = re.split(r'[.!?]+', answer)
        sentences = [s.strip() for s in sentences if len(s.strip()) > 5]
        
        if not sentences:
            return 1.0
            
        grounded_count = 0
        for sent in sentences:
            # Check overlap or key terms matching context
            words = [w for w in re.findall(r'\w+', sent.lower()) if len(w) > 3]
            if not words:
                grounded_count += 1
                continue
            matches = sum(1 for w in words if w in combined_context)
            if matches / len(words) >= 0.5: # 50% keyword overlap means likely grounded
                grounded_count += 1
                
        return float(grounded_count / len(sentences))

    @staticmethod
    def calculate_relevancy(answer: str, query: str) -> float:
        """Determines query alignment with the answer."""
        if not query or not answer:
            return 0.0
            
        q_words = set(w for w in re.findall(r'\w+', query.lower()) if len(w) > 3)
        if not q_words:
            return 1.0
            
        a_words = set(w for w in re.findall(r'\w+', answer.lower()) if len(w) > 3)
        matches = q_words.intersection(a_words)
        return float(len(matches) / len(q_words))

    @staticmethod
    def calculate_hallucination_score(answer: str, contexts: List[str]) -> float:
        """Higher means more hallucinations (1 - faithfulness)."""
        return 1.0 - EvaluationMetrics.calculate_faithfulness(answer, contexts)

    @staticmethod
    def calculate_retrieval_quality(contexts: List[str], query: str) -> float:
        """Evaluates whether retrieval matched the query terms."""
        if not contexts or not query:
            return 0.0
            
        q_words = set(w for w in re.findall(r'\w+', query.lower()) if len(w) > 3)
        if not q_words:
            return 1.0
            
        matched_chunks = 0
        for context in contexts:
            c_words = set(w for w in re.findall(r'\w+', context.lower()) if len(w) > 3)
            if q_words.intersection(c_words):
                matched_chunks += 1
                
        return float(matched_chunks / len(contexts))
