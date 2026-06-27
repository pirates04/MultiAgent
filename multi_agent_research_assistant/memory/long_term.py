import os
import json
from typing import List, Dict, Any, Optional
import redis

class LongTermMemory:
    """Long Term memory system with Redis storage and local JSON fallback."""

    def __init__(self, redis_url: str = None, fallback_file: str = "data/long_term_memory.json"):
        self.redis_url = redis_url or os.environ.get("REDIS_URL", "redis://localhost:6379/0")
        self.fallback_file = fallback_file
        self.use_redis = False
        self.redis_client = None
        self.local_db: Dict[str, List[Dict[str, Any]]] = {}

        # Initialize connection
        try:
            self.redis_client = redis.Redis.from_url(self.redis_url, socket_timeout=2.0)
            self.redis_client.ping()
            self.use_redis = True
        except Exception:
            # Fallback to local file
            os.makedirs(os.path.dirname(self.fallback_file), exist_ok=True)
            self.load_local_db()

    def load_local_db(self):
        if os.path.exists(self.fallback_file):
            try:
                with open(self.fallback_file, "r") as f:
                    self.local_db = json.load(f)
            except Exception:
                self.local_db = {}

    def save_local_db(self):
        try:
            with open(self.fallback_file, "w") as f:
                json.dump(self.local_db, f, indent=2)
        except Exception as e:
            print(f"Error saving long term memory file: {e}")

    def save_memory(self, user_id: str, fact: str, importance: int = 5):
        memory_entry = {
            "fact": fact,
            "importance": importance,
            "timestamp": str(os.environ.get("CURRENT_TIME", "2026-06-27T12:41:09+05:30"))
        }

        if self.use_redis and self.redis_client:
            try:
                key = f"ltm:{user_id}"
                self.redis_client.rpush(key, json.dumps(memory_entry))
                return
            except Exception:
                # Redis failure fallback
                pass

        if user_id not in self.local_db:
            self.local_db[user_id] = []
        self.local_db[user_id].append(memory_entry)
        self.save_local_db()

    def get_memories(self, user_id: str, query: str = None, limit: int = 5) -> List[Dict[str, Any]]:
        memories = []

        if self.use_redis and self.redis_client:
            try:
                key = f"ltm:{user_id}"
                raw_memories = self.redis_client.lrange(key, 0, -1)
                memories = [json.loads(m) for m in raw_memories]
            except Exception:
                pass

        if not memories:
            memories = self.local_db.get(user_id, [])

        # If a query is provided, rank by keyword match similarity
        if query and memories:
            query_words = set(query.lower().split())
            ranked = []
            for mem in memories:
                fact_words = set(mem["fact"].lower().split())
                score = len(query_words.intersection(fact_words)) + (mem["importance"] * 0.1)
                ranked.append((score, mem))
            ranked.sort(key=lambda x: x[0], reverse=True)
            memories = [item[1] for item in ranked]

        return memories[:limit]

    def clear_memories(self, user_id: str):
        if self.use_redis and self.redis_client:
            try:
                self.redis_client.delete(f"ltm:{user_id}")
            except Exception:
                pass
        if user_id in self.local_db:
            self.local_db[user_id] = []
            self.save_local_db()
