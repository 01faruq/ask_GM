"""
Online vector search layer for ask_GM.

Core engineering guarantees:
1. Deterministic RBAC: namespace access is enforced in Python code via ROLE_TO_NAMESPACES.
2. Asymmetric Query Embedding: uses `RETRIEVAL_QUERY` + L2 normalization at 768 dims to match
   the `RETRIEVAL_DOCUMENT` vectors created in src/ingest.py.
3. Policy-Drift Visibility: returns `published_date`, `policy_status`, and `citation` metadata on every chunk.
"""

import math
from collections import defaultdict
from datetime import date, datetime
from typing import Literal

from google import genai
from google.genai import types
from pinecone import Pinecone
from pydantic import BaseModel

from src.config import settings

LANGFUSE_ENABLED = bool(settings.langfuse_public_key and settings.langfuse_secret_key)
if LANGFUSE_ENABLED:
    try:
        from langfuse import observe
    except ImportError:
        LANGFUSE_ENABLED = False

if not LANGFUSE_ENABLED:
    def observe(*args, **kwargs):  # type: ignore[misc]
        def decorator(fn):
            return fn
        return decorator


# Hard-coded RBAC boundary: public users can NEVER query the "internal" namespace
ROLE_TO_NAMESPACES: dict[Literal["public", "fellow"], list[str]] = {
    "public": ["public"],
    "fellow": ["public", "internal"],
}


class RetrievedChunk(BaseModel):
    vector_id: str
    doc_id: str
    access_level: str
    source_type: str
    source_name: str
    published_date: int
    policy_status: str
    citation: str
    score: float
    text: str


def _l2_normalize(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vector))
    return [v / norm for v in vector] if norm > 0 else vector


def _recency_bonus(
    published_date: int,
    max_bonus: float = 0.06,
    half_life_days: float = 120.0,
) -> float:
    if not published_date or published_date <= 0:
        return 0.0
    try:
        pub_dt = datetime.strptime(str(published_date), "%Y%m%d").date()
    except ValueError:
        return 0.0
    age_days = max(0, (date.today() - pub_dt).days)
    return max_bonus * math.exp(-age_days / half_life_days)


class RoleAwareRetriever:
    def __init__(self) -> None:
        settings.validate_required_keys()
        self.genai_client = genai.Client(api_key=settings.gemini_api_key)
        self.pc = Pinecone(api_key=settings.pinecone_api_key)
        self.index = self.pc.Index(settings.pinecone_index_name)

    def _embed_query(self, query: str) -> list[float]:
        """Embeds a user search query using Gemini's asymmetric RETRIEVAL_QUERY task type."""
        response = self.genai_client.models.embed_content(
            model=settings.embedding_model,
            contents=query,
            config=types.EmbedContentConfig(
                task_type="RETRIEVAL_QUERY",
                output_dimensionality=settings.embedding_dim,
            ),
        )
        return _l2_normalize(list(response.embeddings[0].values))

    @observe(name="pinecone_retrieve", as_type="retriever")
    def search(
        self,
        query: str,
        role: Literal["public", "fellow"],
        top_k: int = settings.top_k_retrieval,
    ) -> tuple[list[RetrievedChunk], list[str]]:
        """
        Searches ONLY the Pinecone namespaces allowed for `role`.
        Returns (ranked_chunks, namespaces_queried).
        """
        if role not in ROLE_TO_NAMESPACES:
            raise ValueError(f"Unsupported role: '{role}'. Expected 'public' or 'fellow'.")

        allowed_namespaces = ROLE_TO_NAMESPACES[role]
        query_vector = self._embed_query(query)
        per_ns_k = max(2, math.ceil(top_k / len(allowed_namespaces)))
        candidate_k = per_ns_k * 3
        chunks: list[RetrievedChunk] = []

        for ns in allowed_namespaces:
            result = self.index.query(
                vector=query_vector,
                top_k=candidate_k,
                include_metadata=True,
                namespace=ns,
            )
            ns_chunks: list[RetrievedChunk] = []
            for match in result.get("matches", []):
                meta = match.get("metadata", {})
                ns_chunks.append(
                    RetrievedChunk(
                        vector_id=match["id"],
                        doc_id=str(meta.get("doc_id", "unknown")),
                        access_level=str(meta.get("access_level", ns)),
                        source_type=str(meta.get("source_type", "unknown")),
                        source_name=str(meta.get("source_name", "Unknown Source")),
                        published_date=int(meta.get("published_date", 0)),
                        policy_status=str(meta.get("policy_status", "active")),
                        citation=str(meta.get("citation", meta.get("source_name", "Unknown"))),
                        score=round(float(match.get("score", 0.0)), 4),
                        text=str(meta.get("text", "")),
                    )
                )

            # Rank within each namespace by cosine score + exponential recency decay
            ns_chunks.sort(
                key=lambda c: c.score + _recency_bonus(c.published_date),
                reverse=True,
            )

            # Enforce max 2 chunks per doc_id per namespace so one document cannot monopolize slots
            doc_counts: dict[str, int] = defaultdict(int)
            selected_ns: list[RetrievedChunk] = []
            for chunk in ns_chunks:
                if doc_counts[chunk.doc_id] >= 2:
                    continue
                doc_counts[chunk.doc_id] += 1
                selected_ns.append(chunk)
                if len(selected_ns) >= per_ns_k:
                    break

            chunks.extend(selected_ns)

        chunks.sort(
            key=lambda c: c.score + _recency_bonus(c.published_date),
            reverse=True,
        )
        return chunks, allowed_namespaces