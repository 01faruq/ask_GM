"""
Central configuration for ask_GM.
Single source of truth for API keys, models, chunking, harness budgets, and cache versioning.
"""

import os
from dotenv import find_dotenv, load_dotenv
from pydantic import BaseModel, Field

# Load variables from .env into the process environment
load_dotenv(find_dotenv())


class Settings(BaseModel):
    # --- Project Identity & Cache Versioning ---
    app_name: str = "ask_GM"
    # Bump this string whenever you re-ingest updated policies so stale cached answers expire automatically
    kb_version: str = "2026-11-30-v3"

    # --- API Keys ---
    groq_api_key: str = Field(default_factory=lambda: os.getenv("GROQ_API_KEY", ""))
    gemini_api_key: str = Field(default_factory=lambda: os.getenv("GEMINI_API_KEY", ""))
    pinecone_api_key: str = Field(default_factory=lambda: os.getenv("PINECONE_API_KEY", ""))

    # --- Langfuse Cloud Observability (Optional: tracing auto-disables if keys are blank) ---
    langfuse_public_key: str = Field(default_factory=lambda: os.getenv("LANGFUSE_PUBLIC_KEY", ""))
    langfuse_secret_key: str = Field(default_factory=lambda: os.getenv("LANGFUSE_SECRET_KEY", ""))
    langfuse_base_url: str = Field(
        default_factory=lambda: os.getenv("LANGFUSE_BASE_URL", "https://cloud.langfuse.com")
    )

    # --- Access Control (RBAC Demo Code for Fellow Mode) ---
    fellow_access_code: str = Field(
        default_factory=lambda: os.getenv("FELLOW_ACCESS_CODE", "L2E-FELLOW-2026")
    )

    # --- Models ---
    groq_base_url: str = "https://api.groq.com/openai/v1"
    agent_model: str = "openai/gpt-oss-120b"      # Primary reasoning & tool-calling model on Groq
    judge_model: str = "qwen/qwen3.8-27b"         # Cross-family eval judge on Groq (avoids self-preference bias)
    embedding_model: str = "gemini-embedding-001"
    embedding_dim: int = 768    
                      
    # --- Pinecone Serverless ---
    pinecone_index_name: str = "learn2earn-rag"
    pinecone_cloud: str = "aws"
    pinecone_region: str = "us-east-1"

    # --- Ingestion & Deduplication ---
    pdf_chunk_size: int = 1000
    pdf_chunk_overlap: int = 180
    youtube_window_seconds: int = 90
    youtube_overlap_seconds: int = 15
    dedup_similarity_threshold: float = 0.93     # Drop older chunks >= 0.88 cosine similarity to newer ones

    # --- Runtime Harness Guardrails ---
    max_agent_steps: int = 5
    max_history_messages: int = 8
    top_k_retrieval: int = 5
    cache_db_path: str = "data/cache.db"

    def validate_required_keys(self) -> None:
        missing = [
            name
            for name, val in [
                ("GROQ_API_KEY", self.groq_api_key),
                ("GEMINI_API_KEY", self.gemini_api_key),
                ("PINECONE_API_KEY", self.pinecone_api_key),
            ]
            if not val
        ]
        if missing:
            raise ValueError(f"Missing required environment variables in .env: {', '.join(missing)}")


settings = Settings()