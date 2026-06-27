import pytest
from multi_agent_research_assistant.agents.workflow import build_agent_graph
from multi_agent_research_assistant.tools import load_all_tools
from multi_agent_research_assistant.vectorstore.manager import VectorStoreManager
from multi_agent_research_assistant.retrieval.hybrid import HybridRetriever
from multi_agent_research_assistant.retrieval.reranking import Reranker

def test_graph_compilation():
    vsm = VectorStoreManager(persist_dir="data/test_vectorstore")
    hr = HybridRetriever(vsm)
    rr = Reranker()
    tools = load_all_tools(hr, rr, db_path="data/test_research.db")
    
    graph = build_agent_graph(tools)
    assert graph is not None
    
    # Clear indexes after test
    vsm.clear_index()
