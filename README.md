# 🤖 Production-Grade Multi-Agent Research Assistant

An advanced, portfolio-grade Generative AI application integrating multiple collaborative agents with LangGraph, hybrid RAG pipelines, QLoRA fine-tuning workflows, Model Context Protocol (MCP), structured database querying, long-term memory, automated RAGAS/DeepEval evaluation, and sleek dashboards.

---

## 🏗️ Agent Swarm Architecture

The supervisor agent coordinates specialized nodes using a stateful directed acyclic graph:

```mermaid
graph TD
    UserQuery[User Query] --> Memory[Memory Agent]
    Memory --> Supervisor[Supervisor Agent]
    
    Supervisor --> Research[Research Agent]
    Supervisor --> WebResearch[Web Research Agent]
    
    Research --> Reasoning[Reasoning Agent]
    WebResearch --> Reasoning
    
    Reasoning --> Citation[Citation Agent]
    Citation --> Evaluation[Evaluation Agent]
    Evaluation --> FinalAnswer[Final Answer]
```

---

## 🛠️ Project Structure
```
multi_agent_research_assistant/
├── agents/             # LangGraph state configurations & agent nodes
├── rag/                # Ingestion, parsing, and chunking (PDF, DOCX, TXT, MD)
├── retrieval/          # Hybrid BM25/Dense retrievers, query rewriters, rerankers
├── vectorstore/        # Embeddings & Vector index managers (FAISS & ChromaDB)
├── finetuning/         # QLoRA Mistral/Llama training, synthetic data, inference
├── mcp/                # Model Context Protocol servers and discovery
├── tools/              # Specialized tools (SQL, Math Calculator, Web search)
├── memory/             # Redis & Vector store short/long-term memory
├── evaluation/         # Automated evaluator for RAGAS & DeepEval metrics
├── api/                # FastAPI backend routers and server
├── frontend/           # Streamlit Glassmorphic dashboard UI
├── configs/            # Config variables & settings
├── tests/              # Pytest verification suites
├── docker/             # Docker configuration files
├── docker-compose.yml  # Multi-service docker composition setup
├── requirements.txt    # Python dependencies
└── README.md           # Application documentation
```

---

## 🚀 Setup & Execution Guide

### 1. Local Setup
Create a virtual environment, install requirements, and set up your variables:
```bash
python -m venv venv
source venv/Scripts/activate  # Windows: .\venv\Scripts\activate
pip install -r requirements.txt
```

Create a `.env` file using the placeholder schema in `.env.example`:
```bash
cp .env.example .env
```

### 2. Running Services Locally
Start the FastAPI backend server:
```bash
python -m uvicorn multi_agent_research_assistant.api.app:app --reload --port 8000
```

Start the Streamlit dashboard in a separate terminal:
```bash
python -m streamlit run multi_agent_research_assistant/frontend/app.py
```

### 3. Docker Deployment
Spin up the complete multi-agent cluster (Redis, FastAPI, Streamlit) with a single command:
```bash
docker-compose up --build
```

---

## 📊 Evaluation & Fine-Tuning
- **Evaluation Dashboard**: Calculates Faithfulness, Answer Relevancy, Hallucination Score, and Retrieval Quality dynamically upon answer generation.
- **QLoRA Fine-Tuning**: Generates synthetic instruction dataset pairs from ingested PDFs/Docs, registers configurations inside MLflow, compiles LoRA adapter weights, and runs quantized inference.
