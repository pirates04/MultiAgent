from typing import List, Dict, Any

class ShortTermMemory:
    """Manages conversational session buffer memory."""

    def __init__(self, limit: int = 10):
        self.limit = limit
        self.sessions: Dict[str, List[Dict[str, Any]]] = {}

    def add_message(self, session_id: str, role: str, content: str):
        if session_id not in self.sessions:
            self.sessions[session_id] = []
        self.sessions[session_id].append({"role": role, "content": content})
        if len(self.sessions[session_id]) > self.limit * 2: # Keep double to count pairs
            self.sessions[session_id] = self.sessions[session_id][-self.limit * 2:]

    def get_history(self, session_id: str) -> List[Dict[str, Any]]:
        return self.sessions.get(session_id, [])
        
    def clear(self, session_id: str):
        if session_id in self.sessions:
            self.sessions[session_id] = []
