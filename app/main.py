"""
Nova API — FastAPI backend for the Python AI chatbot.

Endpoints
---------
GET  /                  chat UI (static/index.html, works standalone too)
GET  /api/health        service + model stats
POST /api/chat          {message, session_id} -> {reply, intent, confidence,
                         suggestions, entities}
GET  /api/intents       intent tags the model knows
GET  /api/history/{id}  stored conversation for a session (SQLite)
GET  /api/stats         session/message counts + top intents

Run:  uvicorn app.main:app --reload
Docs: http://127.0.0.1:8000/docs
"""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from chatbot import NovaChatbot

from . import database

ROOT = Path(__file__).resolve().parent.parent
INDEX_HTML = ROOT / "static" / "index.html"

bot = NovaChatbot()
conn = database.connect()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    database.init_db(conn)
    yield


app = FastAPI(
    title="Nova — Python AI Chatbot",
    description="TF-IDF intent-classification chatbot for Ismail Ait taleb. "
                "English / French / Darija. No external AI API.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=1000,
                         examples=["Is he available for an internship?"])
    session_id: str | None = Field(default=None, max_length=128)


class ChatResponse(BaseModel):
    reply: str
    intent: str
    confidence: float
    suggestions: list[str]
    entities: dict
    session_id: str


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    if not INDEX_HTML.exists():
        raise HTTPException(status_code=404, detail="Chat UI not found")
    return FileResponse(INDEX_HTML)


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok", "service": "nova-chatbot", "model": bot.stats()}


@app.post("/api/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    session_id = request.session_id or uuid.uuid4().hex
    result = bot.reply(request.message, session_id=session_id)
    database.save_exchange(
        conn, session_id, request.message,
        result["reply"], result["intent"], result["confidence"],
    )
    return ChatResponse(**result, session_id=session_id)


@app.get("/api/intents")
def intents() -> dict:
    return {"intents": bot.intent_tags(), "model": bot.stats()}


@app.get("/api/history/{session_id}")
def get_history(session_id: str, limit: int = 50) -> dict:
    return {"session_id": session_id,
            "messages": database.history(conn, session_id, limit)}


@app.get("/api/stats")
def get_stats() -> dict:
    return database.stats(conn)
