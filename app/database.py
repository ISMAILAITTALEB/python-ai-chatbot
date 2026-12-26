"""SQLite conversation history (stdlib sqlite3 — zero extra dependency)."""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path

DB_PATH = Path(os.getenv("NOVA_DB_PATH", Path(__file__).resolve().parent.parent / "nova.db"))


def connect(db_path: Path | str | None = None) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path or DB_PATH), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS sessions (
            id TEXT PRIMARY KEY,
            created_at TEXT DEFAULT (datetime('now')),
            last_seen  TEXT DEFAULT (datetime('now'))
        );
        CREATE TABLE IF NOT EXISTS messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL REFERENCES sessions(id),
            role TEXT NOT NULL CHECK (role IN ('user', 'bot')),
            text TEXT NOT NULL,
            intent TEXT,
            confidence REAL,
            created_at TEXT DEFAULT (datetime('now'))
        );
        CREATE INDEX IF NOT EXISTS idx_messages_session
            ON messages(session_id, id);
        """
    )
    conn.commit()


def save_exchange(
    conn: sqlite3.Connection,
    session_id: str,
    user_text: str,
    bot_text: str,
    intent: str,
    confidence: float,
) -> None:
    conn.execute(
        "INSERT INTO sessions(id) VALUES(?) "
        "ON CONFLICT(id) DO UPDATE SET last_seen = datetime('now')",
        (session_id,),
    )
    conn.execute(
        "INSERT INTO messages(session_id, role, text) VALUES(?, 'user', ?)",
        (session_id, user_text),
    )
    conn.execute(
        "INSERT INTO messages(session_id, role, text, intent, confidence) "
        "VALUES(?, 'bot', ?, ?, ?)",
        (session_id, bot_text, intent, confidence),
    )
    conn.commit()


def history(conn: sqlite3.Connection, session_id: str, limit: int = 50) -> list[dict]:
    rows = conn.execute(
        "SELECT role, text, intent, confidence, created_at FROM messages "
        "WHERE session_id = ? ORDER BY id DESC LIMIT ?",
        (session_id, limit),
    ).fetchall()
    return [dict(r) for r in reversed(rows)]


def stats(conn: sqlite3.Connection) -> dict:
    sessions = conn.execute("SELECT COUNT(*) FROM sessions").fetchone()[0]
    messages = conn.execute("SELECT COUNT(*) FROM messages").fetchone()[0]
    top = conn.execute(
        "SELECT intent, COUNT(*) AS n FROM messages "
        "WHERE role = 'bot' AND intent IS NOT NULL "
        "GROUP BY intent ORDER BY n DESC LIMIT 5"
    ).fetchall()
    return {
        "sessions": sessions,
        "messages": messages,
        "top_intents": [dict(r) for r in top],
    }
