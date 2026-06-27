import os
import pytest
from multi_agent_research_assistant.rag.ingestion import DocumentProcessor
from multi_agent_research_assistant.vectorstore.manager import VectorStoreManager

def test_chunking():
    text = "Hello world. This is a simple document text processing pipeline test."
    chunks = DocumentProcessor.chunk_text(text, chunk_size=5, chunk_overlap=1)
    assert len(chunks) > 0
    assert chunks[0]["text"] is not None

def test_vectorstore_indexing():
    vsm = VectorStoreManager(persist_dir="data/test_vectorstore_2")
    chunks = [{"text": "LangGraph is stateful", "start_idx": 0, "end_idx": 21}]
    vsm.add_documents(chunks, {"source": "test.txt"})
    
    results = vsm.similarity_search("LangGraph", k=1)
    assert len(results) == 1
    assert "stateful" in results[0]["text"]
    
    # Cleanup
    vsm.clear_index()
