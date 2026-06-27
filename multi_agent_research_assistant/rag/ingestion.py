import os
from typing import Dict, Any, List
import PyPDF2
from docx import Document as DocxDocument

class DocumentIngester:
    """Ingests files of various formats and extracts text with basic metadata."""

    @staticmethod
    def ingest_file(file_path: str) -> Dict[str, Any]:
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")

        ext = os.path.splitext(file_path)[1].lower()
        metadata = {
            "source": file_path,
            "filename": os.path.basename(file_path),
            "file_size": os.path.getsize(file_path),
            "extension": ext
        }

        if ext == ".pdf":
            text = DocumentIngester._read_pdf(file_path)
        elif ext in [".docx", ".doc"]:
            text = DocumentIngester._read_docx(file_path)
        elif ext in [".txt", ".md", ".markdown"]:
            text = DocumentIngester._read_text(file_path)
        else:
            raise ValueError(f"Unsupported file format: {ext}")

        return {
            "text": text,
            "metadata": metadata
        }

    @staticmethod
    def _read_pdf(file_path: str) -> str:
        text = []
        with open(file_path, "rb") as f:
            reader = PyPDF2.PdfReader(f)
            for page in reader.pages:
                page_text = page.extract_text()
                if page_text:
                    text.append(page_text)
        return "\n".join(text)

    @staticmethod
    def _read_docx(file_path: str) -> str:
        doc = DocxDocument(file_path)
        text = []
        for paragraph in doc.paragraphs:
            if paragraph.text:
                text.append(paragraph.text)
        return "\n".join(text)

    @staticmethod
    def _read_text(file_path: str) -> str:
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()
class DocumentProcessor:
    """Handles text cleaning, recursive splitting, and chunk preparation."""
    
    @staticmethod
    def clean_text(text: str) -> str:
        # Standard cleanups: remove extra whitespace, control characters
        text = " ".join(text.split())
        return text

    @staticmethod
    def chunk_text(text: str, chunk_size: int = 500, chunk_overlap: int = 50) -> List[Dict[str, Any]]:
        chunks = []
        words = text.split()
        
        step = chunk_size - chunk_overlap
        if step <= 0:
            step = chunk_size
            
        for i in range(0, len(words), step):
            chunk_words = words[i:i + chunk_size]
            chunk_text = " ".join(chunk_words)
            chunks.append({
                "text": chunk_text,
                "start_idx": i,
                "end_idx": i + len(chunk_words)
            })
        return chunks
