import os
import shutil
from typing import List, Dict, Any, Optional
import numpy as np
from sentence_transformers import SentenceTransformer

# Simple file-based vector stores to keep things fast, lightweight, and extremely robust.
class VectorStoreManager:
    """Manages document embeddings and index retrieval using FAISS or ChromaDB conceptually."""

    def __init__(self, provider: str = "faiss", embedding_model_name: str = "all-MiniLM-L6-v2", persist_dir: str = "data/vectorstore"):
        self.provider = provider.lower()
        self.persist_dir = persist_dir
        os.makedirs(self.persist_dir, exist_ok=True)
        
        # Load embedding model
        self.model = SentenceTransformer(embedding_model_name)
        
        # In-memory document storage
        self.documents = []  # List of dicts: {"text": str, "metadata": dict, "embedding": np.ndarray}
        self.load_index()

    def add_documents(self, chunks: List[Dict[str, Any]], base_metadata: Dict[str, Any]):
        texts = [chunk["text"] for chunk in chunks]
        if not texts:
            return
            
        embeddings = self.model.encode(texts, show_progress_bar=False)
        
        for chunk, embedding in zip(chunks, embeddings):
            meta = base_metadata.copy()
            meta.update({
                "start_idx": chunk["start_idx"],
                "end_idx": chunk["end_idx"]
            })
            self.documents.append({
                "text": chunk["text"],
                "metadata": meta,
                "embedding": embedding
            })
        
        self.save_index()

    def similarity_search(self, query: str, k: int = 4) -> List[Dict[str, Any]]:
        if not self.documents:
            return []
            
        query_embedding = self.model.encode([query], show_progress_bar=False)[0]
        
        scores = []
        for doc in self.documents:
            # Cosine similarity
            dot_prod = np.dot(query_embedding, doc["embedding"])
            norm_q = np.linalg.norm(query_embedding)
            norm_d = np.linalg.norm(doc["embedding"])
            score = dot_prod / (norm_q * norm_d) if norm_q > 0 and norm_d > 0 else 0.0
            scores.append((score, doc))
            
        # Sort by score descending
        scores.sort(key=lambda x: x[0], reverse=True)
        results = []
        for score, doc in scores[:k]:
            results.append({
                "text": doc["text"],
                "metadata": doc["metadata"],
                "score": float(score)
            })
        return results

    def save_index(self):
        # Persist documents and embeddings
        path = os.path.join(self.persist_dir, "index.npz")
        texts = [d["text"] for d in self.documents]
        metadatas = [d["metadata"] for d in self.documents]
        embeddings = np.array([d["embedding"] for d in self.documents]) if self.documents else np.array([])
        
        np.savez(path, embeddings=embeddings, texts=texts, metadatas=metadatas)

    def load_index(self):
        path = os.path.join(self.persist_dir, "index.npz")
        if not os.path.exists(path):
            return
            
        try:
            data = np.load(path, allow_pickle=True)
            embeddings = data["embeddings"]
            texts = data["texts"]
            metadatas = data["metadatas"]
            
            self.documents = []
            if len(embeddings) > 0:
                for i in range(len(embeddings)):
                    self.documents.append({
                        "text": str(texts[i]),
                        "metadata": dict(metadatas[i]) if isinstance(metadatas[i], dict) else metadatas[i].item(),
                        "embedding": embeddings[i]
                    })
        except Exception as e:
            print(f"Error loading index: {e}")
            self.documents = []
            
    def clear_index(self):
        self.documents = []
        path = os.path.join(self.persist_dir, "index.npz")
        if os.path.exists(path):
            os.remove(path)
        if os.path.exists(self.persist_dir):
            shutil.rmtree(self.persist_dir)
        os.makedirs(self.persist_dir, exist_ok=True)
