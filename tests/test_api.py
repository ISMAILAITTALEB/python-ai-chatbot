"""API tests: health, chat, intents, history persistence (temp SQLite)."""

import os
import tempfile

import pytest
from fastapi.testclient import TestClient

# Point the app at a throwaway database before importing it
_tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
_tmp.close()
os.environ["NOVA_DB_PATH"] = _tmp.name

from app.main import app  # noqa: E402


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health(client):
    res = client.get("/api/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["model"]["intents"] >= 25
    assert body["model"]["patterns"] >= 150


def test_chat_english(client):
    res = client.post("/api/chat", json={
        "message": "Is he available for an internship?",
        "session_id": "api-test-1",
    })
    assert res.status_code == 200
    body = res.json()
    assert body["intent"] == "internship"
    assert body["confidence"] > 0.5
    assert "2027" in body["reply"]
    assert body["suggestions"]
    assert body["session_id"] == "api-test-1"


def test_chat_french_and_darija(client):
    fr = client.post("/api/chat", json={"message": "Quelles sont ses competences ?"})
    assert fr.json()["intent"] == "skills"
    dr = client.post("/api/chat", json={"message": "chkoun ismail"})
    assert dr.json()["intent"] == "who_is_ismail"


def test_chat_generates_session_id(client):
    res = client.post("/api/chat", json={"message": "hello"})
    assert res.status_code == 200
    assert res.json()["session_id"]


def test_chat_context_follow_up(client):
    client.post("/api/chat", json={"message": "Show me his projects",
                                   "session_id": "api-ctx"})
    res = client.post("/api/chat", json={"message": "tell me more",
                                         "session_id": "api-ctx"})
    assert res.json()["intent"] == "projects_more"


def test_chat_validation(client):
    assert client.post("/api/chat", json={"message": ""}).status_code == 422
    assert client.post("/api/chat", json={}).status_code == 422


def test_intents_endpoint(client):
    res = client.get("/api/intents")
    assert res.status_code == 200
    tags = res.json()["intents"]
    assert "internship" in tags and "projects" in tags


def test_history_persisted(client):
    client.post("/api/chat", json={"message": "Who is Ismail?",
                                   "session_id": "api-hist"})
    res = client.get("/api/history/api-hist")
    assert res.status_code == 200
    messages = res.json()["messages"]
    assert len(messages) >= 2
    assert messages[0]["role"] == "user"
    assert messages[1]["role"] == "bot"
    assert messages[1]["intent"] == "who_is_ismail"


def test_stats_endpoint(client):
    res = client.get("/api/stats")
    assert res.status_code == 200
    body = res.json()
    assert body["sessions"] >= 1
    assert body["messages"] >= 2


def test_index_serves_chat_ui(client):
    res = client.get("/")
    assert res.status_code == 200
    assert "Nova" in res.text
    assert "Ismail Ait taleb" in res.text
