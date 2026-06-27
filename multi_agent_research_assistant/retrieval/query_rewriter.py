import os
from typing import List
import httpx

class QueryRewriter:
    """Rewrites queries for optimized search and retrieval."""

    def __init__(self, api_key: str = None):
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")

    def rewrite(self, query: str) -> List[str]:
        """Rewrites the input query into multiple search variants."""
        if not self.api_key or self.api_key == "mock-key":
            # Simple rule-based query expansion for testing/mock mode
            variants = [
                query,
                f"detailed explanation of {query}",
                f"{query} summary and overview",
                f"documentation regarding {query}"
            ]
            return variants[:3]
            
        # In a real environment, query an LLM (e.g. OpenAI GPT-4o-mini)
        try:
            headers = {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json"
            }
            payload = {
                "model": "gpt-4o-mini",
                "messages": [
                    {"role": "system", "content": "You are a search query optimizer. Given a user query, output 3 different search query variants optimized for search engines, separated by newlines. Do not output numbering or bullet points."},
                    {"role": "user", "content": query}
                ],
                "temperature": 0.3
            }
            response = httpx.post("https://api.openai.com/v1/chat/completions", json=payload, headers=headers, timeout=10.0)
            if response.status_code == 200:
                content = response.json()["choices"][0]["message"]["content"]
                variants = [line.strip() for line in content.split("\n") if line.strip()]
                return variants if len(variants) > 0 else [query]
        except Exception:
            pass
            
        return [query, f"information about {query}"]
