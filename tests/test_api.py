from fastapi.testclient import TestClient
from multi_agent_research_assistant.api.app import app

client = TestClient(app)

def test_get_memory():
    response = client.get("/memory?user_id=test_user")
    assert response.status_code == 200
    assert "memories" in response.json()

def test_chat():
    payload = {"query": "What is attention mechanism?", "user_id": "test_user"}
    response = client.post("/chat", json=payload)
    assert response.status_code == 200
    assert "answer" in response.json()
    assert "agent_activity" in response.json()
