import os
import shutil
from typing import Dict, Any, List
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from pydantic import BaseModel

# Imports from our library modules
from multi_agent_research_assistant.rag.ingestion import DocumentIngester, DocumentProcessor
from multi_agent_research_assistant.vectorstore.manager import VectorStoreManager
from multi_agent_research_assistant.retrieval.hybrid import HybridRetriever
from multi_agent_research_assistant.retrieval.reranking import Reranker
from multi_agent_research_assistant.tools import load_all_tools
from multi_agent_research_assistant.agents import build_agent_graph
from multi_agent_research_assistant.memory.long_term import LongTermMemory
from multi_agent_research_assistant.evaluation.evaluator import RAGEvaluator
from multi_agent_research_assistant.finetuning.dataset import SyntheticDatasetGenerator
from multi_agent_research_assistant.finetuning.train import QLoRATrainer

app = FastAPI(title="Multi-Agent Research Assistant API", version="1.0.0")

# Setup folder directories
UPLOAD_DIR = "data/uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

# Initialize core services
vs_manager = VectorStoreManager()
hybrid_retriever = HybridRetriever(vs_manager)
reranker = Reranker()
tools = load_all_tools(hybrid_retriever, reranker)
graph = build_agent_graph(tools)
lt_memory = LongTermMemory()
evaluator = RAGEvaluator()

class ChatRequest(BaseModel):
    query: str
    user_id: str = "default_user"
    session_id: str = "default_session"

class EvaluateRequest(BaseModel):
    query: str
    answer: str
    contexts: List[str]

@app.post("/chat")
def chat(request: ChatRequest) -> Dict[str, Any]:
    try:
        # Run graph workflow
        inputs = {
            "query": request.query,
            "user_id": request.user_id,
            "history": [],
            "memories": [],
            "tasks": [],
            "current_task": "",
            "research_docs": [],
            "web_docs": [],
            "reasoning_trace": "",
            "citations": [],
            "final_answer": "",
            "eval_report": {},
            "agent_activity": []
        }
        res = graph.invoke(inputs)
        return {
            "query": request.query,
            "answer": res["final_answer"],
            "reasoning_trace": res["reasoning_trace"],
            "citations": res["citations"],
            "eval_report": res["eval_report"],
            "agent_activity": res["agent_activity"]
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/upload")
async def upload_document(file: UploadFile = File(...), user_id: str = Form("default_user")):
    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in [".pdf", ".docx", ".doc", ".txt", ".md", ".markdown"]:
        raise HTTPException(status_code=400, detail="Unsupported file format.")

    dest_path = os.path.join(UPLOAD_DIR, file.filename)
    with open(dest_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    try:
        # Parse doc
        data = DocumentIngester.ingest_file(dest_path)
        cleaned_text = DocumentProcessor.clean_text(data["text"])
        chunks = DocumentProcessor.chunk_text(cleaned_text)
        
        # Embed and index
        vs_manager.add_documents(chunks, data["metadata"])
        
        # Save trace context info
        lt_memory.save_memory(user_id, f"Uploaded document: {file.filename}", importance=6)
        
        return {
            "filename": file.filename,
            "chunks_processed": len(chunks),
            "status": "SUCCESS"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/train")
def train_model(dataset_path: str = Form("data/finetuning/dataset.json")):
    try:
        # If no documents are ingested, generate a default synthetic dataset first
        if not vs_manager.documents:
            default_text = "Attention Is All You Need is a landmark paper published in 2017 introducing the Transformer architecture, which replaced RNNs in natural language processing."
            qa_pairs = SyntheticDatasetGenerator.generate_qa_pairs(default_text, num_pairs=3)
            SyntheticDatasetGenerator.save_sft_dataset(qa_pairs, dataset_path)
        else:
            # Combine all document texts to generate SFT QA pairs
            combined_text = "\n\n".join([doc["text"] for doc in vs_manager.documents])
            qa_pairs = SyntheticDatasetGenerator.generate_qa_pairs(combined_text, num_pairs=10)
            SyntheticDatasetGenerator.save_sft_dataset(qa_pairs, dataset_path)

        # Trigger QLoRA
        trainer = QLoRATrainer()
        res = trainer.run_training(dataset_path)
        return res
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/evaluate")
def evaluate(request: EvaluateRequest):
    try:
        report = evaluator.evaluate_response(request.query, request.answer, request.contexts)
        return report
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/memory")
def get_memory(user_id: str = "default_user"):
    try:
        memories = lt_memory.get_memories(user_id, limit=20)
        return {"user_id": user_id, "memories": memories}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
