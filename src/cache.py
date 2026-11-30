"""
RBAC-safe, KB-versioned exact-match SQLite response cache + curated sample questions for ask_GM.

Why exact-match (normalized) instead of semantic caching:
Legal/policy questions like "Sponsored attendance rule" vs "Self-sponsored attendance rule"
have high cosine similarity but opposite answers. Normalized exact-match caching gives <5ms
instant responses for FAQs and sample buttons with zero false-positive risk.
"""

import hashlib
import json
import re
import sqlite3
from pathlib import Path
from typing import Literal

from src.config import settings

# Curated clickable sample prompts for the Streamlit UI (strictly separated by role)
SAMPLE_QUESTIONS: dict[Literal["public", "fellow"], list[str]] = {
    "public": [
        "What is the difference between Learn2Earn and Talent Nation?",
        "How does the Sponsored vs Self-Sponsored model work now?",
        "When do 2027 internships start and what is the baseline salary?",
        "How much are the assessment fees for self-sponsored fellows?",
    ],
    "fellow": [
        "What is the minimum monthly attendance rate before my stipend is suspended?",
        "What is the official escalation hierarchy for raising a grievance?",
        "If I voluntarily leave after 3 months, can I reapply later?",
        "How did the Nov 2026 Town Hall change the old $10,000 Training Cost model?",
    ],
}


def normalize_query(query: str) -> str:
    """Lowercases, removes punctuation, and collapses whitespace for reliable FAQ matching."""
    cleaned = re.sub(r"[^\w\s]", "", query.lower())
    return " ".join(cleaned.split())


def make_cache_key(role: Literal["public", "fellow"], query: str) -> str:
    """
    Composite key: (role, kb_version, normalized_query).
    Guarantees a public user can NEVER receive a fellow-cached response (prevents RBAC cache poisoning)
    and automatically invalidates old answers whenever `settings.kb_version` changes.
    """
    raw_key = f"{role}|{settings.kb_version}|{normalize_query(query)}"
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()


class ResponseCache:
    def __init__(self, db_path: str = settings.cache_db_path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _init_db(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS response_cache (
                    cache_key TEXT PRIMARY KEY,
                    role TEXT NOT NULL,
                    kb_version TEXT NOT NULL,
                    normalized_query TEXT NOT NULL,
                    response_json TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            conn.commit()

    def get(self, role: Literal["public", "fellow"], query: str) -> dict | None:
        """Returns cached HarnessResult dict if present for this exact (role, kb_version, query)."""
        key = make_cache_key(role, query)
        with sqlite3.connect(self.db_path) as conn:
            row = conn.execute(
                "SELECT response_json FROM response_cache WHERE cache_key = ?",
                (key,),
            ).fetchone()
        return json.loads(row[0]) if row else None

    def set(self, role: Literal["public", "fellow"], query: str, response_data: dict) -> None:
        """Stores a verified HarnessResult dict. Only call this AFTER the verifier passes!"""
        key = make_cache_key(role, query)
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO response_cache
                (cache_key, role, kb_version, normalized_query, response_json)
                VALUES (?, ?, ?, ?, ?)
                """,
                (key, role, settings.kb_version, normalize_query(query), json.dumps(response_data)),
            )
            conn.commit()