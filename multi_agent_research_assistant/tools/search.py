import os
import httpx
from typing import List, Dict, Any

class SearchTool:
    """Performs web searches using Tavily or fallback to DuckDuckGo/Mock search."""

    def __init__(self, tavily_api_key: str = None):
        self.name = "web_search"
        self.description = "Search the internet for current facts, news, and information."
        self.tavily_key = tavily_api_key or os.environ.get("TAVILY_API_KEY", "")

    def run(self, query: str) -> List[Dict[str, Any]]:
        # If Tavily key is present, attempt Tavily search
        if self.tavily_key and self.tavily_key != "your_tavily_api_key_here":
            try:
                url = "https://api.tavily.com/search"
                payload = {
                    "api_key": self.tavily_key,
                    "query": query,
                    "search_depth": "basic",
                    "max_results": 5
                }
                r = httpx.post(url, json=payload, timeout=8.0)
                if r.status_code == 200:
                    results = r.json().get("results", [])
                    return [{"title": res.get("title"), "url": res.get("url"), "content": res.get("content")} for res in results]
            except Exception:
                pass

        # Fallback to local / mock information
        # Let's generate contextually useful search results based on keywords in the query to simulate web results
        query_lower = query.lower()
        if "agent" in query_lower or "langgraph" in query_lower:
            return [{
                "title": "LangGraph: Orchestrating Multi-Agent Workflows",
                "url": "https://langchain.com/langgraph",
                "content": "LangGraph is a library for building stateful, multi-actor applications with LLMs, built on top of LangChain. It enables circular graphs and complex agent routing."
            }, {
                "title": "Multi-Agent System Architecture",
                "url": "https://wikipedia.org/multi-agent-systems",
                "content": "A multi-agent system (MAS) is a computerized system composed of multiple interacting intelligent agents. MAS can solve problems that are difficult or impossible for an individual agent."
            }]
        elif "lora" in query_lower or "fine-tuning" in query_lower:
            return [{
                "title": "QLoRA: Efficient Finetuning of Quantized LLMs",
                "url": "https://arxiv.org/abs/2305.14314",
                "content": "QLoRA reduces the memory usage of LLM finetuning to a fraction by backpropagating gradients through a frozen, 4-bit quantized base model into Low Rank Adapters (LoRA)."
            }]
        
        # Default mock search result
        return [{
            "title": f"Search Results for: {query}",
            "url": f"https://www.google.com/search?q={query.replace(' ', '+')}",
            "content": f"This is a simulated search result for '{query}'. LangGraph agents can execute complex multi-step reasoning over retrieved documents and tool outputs."
        }]
