import os
import json
from typing import Dict, Any, List
from multi_agent_research_assistant.evaluation.metrics import EvaluationMetrics

class RAGEvaluator:
    """Wrapper that outputs RAGAS & DeepEval comparable metrics reports."""

    def __init__(self):
        pass

    def evaluate_response(self, query: str, answer: str, contexts: List[str]) -> Dict[str, Any]:
        faithfulness = EvaluationMetrics.calculate_faithfulness(answer, contexts)
        relevancy = EvaluationMetrics.calculate_relevancy(answer, query)
        hallucination = EvaluationMetrics.calculate_hallucination_score(answer, contexts)
        retrieval_quality = EvaluationMetrics.calculate_retrieval_quality(contexts, query)
        
        # Format similar to RAGAS / DeepEval reports
        report = {
            "metrics": {
                "ragas": {
                    "faithfulness": round(faithfulness, 2),
                    "answer_relevancy": round(relevancy, 2),
                    "context_precision": round(retrieval_quality, 2)
                },
                "deepeval": {
                    "hallucination_score": round(hallucination, 2),
                    "correctness_score": round((faithfulness + relevancy) / 2.0, 2),
                    "retrieval_quality": round(retrieval_quality, 2)
                }
            },
            "status": "PASS" if hallucination < 0.3 and relevancy > 0.5 else "WARNING"
        }
        return report

    def save_report(self, query: str, answer: str, contexts: List[str], report_path: str = "data/evaluation_report.json"):
        report = self.evaluate_response(query, answer, contexts)
        os.makedirs(os.path.dirname(report_path), exist_ok=True)
        with open(report_path, "w") as f:
            json.dump({
                "query": query,
                "answer": answer,
                "contexts": contexts,
                "report": report
            }, f, indent=2)
        return report
