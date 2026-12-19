"""SQLite helpers for reusing answers to questions already processed."""

import hashlib
import sqlite3
from datetime import datetime, timezone
from pathlib import Path


DB_FILE = Path(__file__).with_name("results.db")


def _question_key(question: str) -> str:
    # Normalize whitespace so formatting differences do not trigger another call.
    normalized = " ".join(question.split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def initialize_cache(db_file=DB_FILE):
    with sqlite3.connect(db_file) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS question_cache (
                question_key TEXT PRIMARY KEY,
                question TEXT NOT NULL,
                answer TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)


def get_cached_answer(question: str, db_file=DB_FILE):
    """Return a cached answer, importing an older successful result if found."""
    initialize_cache(db_file)
    key = _question_key(question)

    with sqlite3.connect(db_file) as conn:
        row = conn.execute(
            "SELECT answer FROM question_cache WHERE question_key = ?",
            (key,),
        ).fetchone()
        if row:
            return row[0]

        # Migrate matching answers from the original results table on demand.
        table = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'llm_results'"
        ).fetchone()
        if table:
            row = conn.execute(
                """SELECT answer FROM llm_results
                   WHERE question = ? AND status = 'success' AND answer IS NOT NULL
                   ORDER BY created_at DESC LIMIT 1""",
                (question,),
            ).fetchone()
            if row:
                conn.execute(
                    """INSERT OR REPLACE INTO question_cache
                       (question_key, question, answer, created_at)
                       VALUES (?, ?, ?, ?)""",
                    (
                        key,
                        question,
                        row[0],
                        datetime.now(timezone.utc).isoformat(),
                    ),
                )
                return row[0]

    return None


def save_cached_answer(question: str, answer: str, db_file=DB_FILE):
    initialize_cache(db_file)
    with sqlite3.connect(db_file) as conn:
        conn.execute(
            """INSERT OR REPLACE INTO question_cache
               (question_key, question, answer, created_at)
               VALUES (?, ?, ?, ?)""",
            (
                _question_key(question),
                question,
                answer,
                datetime.now(timezone.utc).isoformat(),
            ),
        )
