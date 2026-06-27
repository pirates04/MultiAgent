import os
import sqlite3
from typing import Dict, List, Any

class SQLTool:
    """Queries structured SQLite datasets and analytics tables."""

    def __init__(self, db_path: str = "data/research.db"):
        self.name = "sql_query"
        self.description = "Execute read-only SQL queries on the research metadata SQLite database."
        self.db_path = db_path
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        self._initialize_sample_db()

    def _initialize_sample_db(self):
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Create a sample research table
        cursor.execute("""
        CREATE TABLE IF NOT EXISTS publications (
            id INTEGER PRIMARY KEY,
            title TEXT,
            author TEXT,
            year INTEGER,
            citations INTEGER,
            topic TEXT
        )
        """)
        
        # Insert sample rows if empty
        cursor.execute("SELECT COUNT(*) FROM publications")
        if cursor.fetchone()[0] == 0:
            sample_data = [
                ("Attention Is All You Need", "Vaswani et al.", 2017, 115000, "Deep Learning"),
                ("QLoRA: Efficient Finetuning of Quantized LLMs", "Dettmers et al.", 2023, 1200, "Fine-Tuning"),
                ("Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks", "Lewis et al.", 2020, 2500, "RAG"),
                ("LangGraph: Stateful Multi-Agent Orchestration", "Harrison et al.", 2024, 150, "Agents"),
                ("BERT: Pre-training of Deep Bidirectional Transformers", "Devlin et al.", 2018, 98000, "Deep Learning")
            ]
            cursor.executemany("INSERT INTO publications (title, author, year, citations, topic) VALUES (?, ?, ?, ?, ?)", sample_data)
            conn.commit()
        conn.close()

    def run(self, sql_query: str) -> str:
        # Prevent destructive statements
        forbidden = ["drop", "delete", "insert", "update", "alter", "truncate", "create table"]
        query_lower = sql_query.lower()
        if any(cmd in query_lower for cmd in forbidden):
            return "Error: Write operations are not allowed on this database."

        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            cursor.execute(sql_query)
            cols = [desc[0] for desc in cursor.description]
            rows = cursor.fetchall()
            conn.close()
            
            # Format as simple table
            res = [f"Columns: {', '.join(cols)}"]
            for row in rows[:20]: # Limit rows returned
                res.append(str(row))
            if len(rows) > 20:
                res.append(f"...[truncated {len(rows) - 20} rows]...")
            return "\n".join(res)
        except Exception as e:
            return f"Error executing query: {str(e)}"
