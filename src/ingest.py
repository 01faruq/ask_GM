"""
Offline knowledge-base ingestion pipeline for ask_GM.

Implements 3 production RAG data-hygiene patterns:
1. Idempotent Deterministic IDs: re-running overwrites existing IDs cleanly (zero re-run duplicates).
2. Temporal Metadata: every chunk carries an integer `published_date` (YYYYMMDD) and `policy_status`
   so the runtime harness can prioritize newer policies over older ones.
3. Newest-First Semantic Deduplication: processes Town Halls newest -> oldest and drops older Q&A
   chunks that are near-duplicates (>= 0.93 cosine similarity) of a newer announcement.
"""

import math
import re
import time
from pathlib import Path
from typing import Literal

from google import genai
from google.genai import types
from pinecone import Pinecone, ServerlessSpec,NotFoundError
from pypdf import PdfReader
from youtube_transcript_api import YouTubeTranscriptApi
from google.genai.errors import ClientError
from src.config import settings


def l2_normalize(vector: list[float]) -> list[float]:
    """L2-normalizes a vector (required for gemini-embedding-001 when output_dimensionality < 3072)."""
    norm = math.sqrt(sum(v * v for v in vector))
    return [v / norm for v in vector] if norm > 0 else vector


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """For L2-normalized vectors, cosine similarity equals the dot product."""
    return sum(a * b for a, b in zip(vec_a, vec_b))


class IngestionPipeline:
    def __init__(self) -> None:
        settings.validate_required_keys()
        self.genai_client = genai.Client(api_key=settings.gemini_api_key)
        self.pc = Pinecone(api_key=settings.pinecone_api_key)
        self.index = self._get_or_create_index()
        self.yt_api = YouTubeTranscriptApi()

        # Keeps normalized vectors of already-accepted chunks per namespace (newest-first)
        # so older near-duplicate chunks can be filtered out before upsert.
        self._accepted_vectors: dict[str, list[list[float]]] = {"public": [], "internal": []}

    def _get_or_create_index(self):
        existing = [idx.name for idx in self.pc.list_indexes()]
        if settings.pinecone_index_name not in existing:
            print(f"Creating Pinecone index '{settings.pinecone_index_name}'...")
            self.pc.create_index(
                name=settings.pinecone_index_name,
                dimension=settings.embedding_dim,
                metric="cosine",
                spec=ServerlessSpec(
                    cloud=settings.pinecone_cloud,
                    region=settings.pinecone_region,
                ),
            )
            while not self.pc.describe_index(settings.pinecone_index_name).status["ready"]:
                time.sleep(2)
        return self.pc.Index(settings.pinecone_index_name)

    def delete_document(self, doc_id: str, namespace: Literal["public", "internal"]) -> None:
        """
        Use this whenever an official policy (like the Learner Enrollment Agreement) is replaced.
        Deletes all old chunks belonging to `doc_id` before upserting the updated version.
        """
        try:
            self.index.delete(filter={"doc_id": {"$eq": doc_id}}, namespace=namespace)
            print(f"Cleared previous vectors for doc_id='{doc_id}' in namespace='{namespace}'.")
        except NotFoundError:
            # First-time ingestion: Pinecone creates namespaces lazily on the first upsert.
            print(f"Namespace '{namespace}' does not exist yet — skipping cleanup for '{doc_id}'.")

    def embed_documents(self, texts: list[str], batch_size: int = 20) -> list[list[float]]:
        """Embeds chunks in batches with automatic 429 rate-limit backoff for Gemini's free tier."""
        vectors: list[list[float]] = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]

            for attempt in range(5):
                try:
                    response = self.genai_client.models.embed_content(
                        model=settings.embedding_model,
                        contents=batch,
                        config=types.EmbedContentConfig(
                            task_type="RETRIEVAL_DOCUMENT",
                            output_dimensionality=settings.embedding_dim,
                        ),
                    )
                    for emb in response.embeddings:
                        vectors.append(l2_normalize(list(emb.values)))
                    break
                except ClientError as exc:
                    if "429" in str(exc) or "RESOURCE_EXHAUSTED" in str(exc):
                        wait_sec = 25 * (attempt + 1)
                        print(f"  [Rate Limit] Gemini 100/min quota hit. Waiting {wait_sec}s before retry...")
                        time.sleep(wait_sec)
                    else:
                        raise
            else:
                raise RuntimeError("Exceeded max retries for Gemini embedding rate limit.")

            time.sleep(1.0)  # Pace requests smoothly under the 100/min free tier
        return vectors

    def _dedup_and_upsert(
        self,
        doc_id: str,
        chunks: list[dict],
        namespace: Literal["public", "internal"],
        enable_semantic_dedup: bool = True,
    ) -> tuple[int, int]:
        """
        Embeds chunks, filters near-duplicates ONLY against *previous (newer)* documents,
        and upserts to Pinecone.
        """
        if not chunks:
            return 0, 0

        texts = [c["text"] for c in chunks]
        embeddings = self.embed_documents(texts)

        records_to_upsert = []
        new_doc_vectors: list[list[float]] = []
        skipped_dups = 0
        kept_idx = 0

        for chunk, vec in zip(chunks, embeddings):
            # Compare ONLY against previously ingested (newer) documents, never within the same video
            if enable_semantic_dedup and self._accepted_vectors[namespace]:
                max_sim = max(
                    cosine_similarity(vec, existing_vec)
                    for existing_vec in self._accepted_vectors[namespace]
                )
                if max_sim >= settings.dedup_similarity_threshold:
                    skipped_dups += 1
                    continue

            new_doc_vectors.append(vec)

            vector_id = f"{doc_id}#chunk_{kept_idx:04d}"
            metadata = {
                "doc_id": doc_id,
                "access_level": namespace,
                "text": chunk["text"],
                **chunk["metadata"],
            }
            records_to_upsert.append({"id": vector_id, "values": vec, "metadata": metadata})
            kept_idx += 1

        # Add this document's kept vectors AFTER finishing the document so older docs compare against it
        self._accepted_vectors[namespace].extend(new_doc_vectors)

        for i in range(0, len(records_to_upsert), 50):
            self.index.upsert(vectors=records_to_upsert[i : i + 50], namespace=namespace)

        return len(records_to_upsert), skipped_dups

    def ingest_pdf(
        self,
        pdf_path: str,
        doc_id: str,
        source_name: str,
        namespace: Literal["public", "internal"],
        published_date: int,
        policy_status: Literal["active", "superseded"] = "active",
        replace_existing: bool = True,
    ) -> None:
        """Reads a PDF page-by-page, splits into overlapping chunks, and upserts to Pinecone."""
        path = Path(pdf_path)
        if not path.exists():
            print(f"[SKIP] File not found: {pdf_path}")
            return

        if replace_existing:
            self.delete_document(doc_id, namespace)

        reader = PdfReader(str(path))
        chunks: list[dict] = []

        for page_num, page in enumerate(reader.pages, start=1):
            raw_text = (page.extract_text() or "").strip()
            if not raw_text:
                continue

            # Sliding-window chunking within each page so page citations stay accurate
            start = 0
            while start < len(raw_text):
                end = start + settings.pdf_chunk_size
                piece = raw_text[start:end].strip()
                if len(piece) > 60:  # Ignore tiny header/footer fragments
                    chunks.append(
                        {
                            "text": piece,
                            "metadata": {
                                "source_type": "pdf",
                                "source_name": source_name,
                                "page": page_num,
                                "published_date": published_date,
                                "policy_status": policy_status,
                                "citation": f"{source_name} (p. {page_num})",
                            },
                        }
                    )
                start += settings.pdf_chunk_size - settings.pdf_chunk_overlap

        # Don't semantically drop legal/guide PDF clauses against videos—keep official docs intact
        kept, skipped = self._dedup_and_upsert(
            doc_id=doc_id,
            chunks=chunks,
            namespace=namespace,
            enable_semantic_dedup=False,
        )
        print(f"[PDF] {source_name} ({namespace}): upserted {kept} chunks (skipped {skipped}).")

    def ingest_markdown(
        self,
        md_path: str,
        doc_id: str,
        source_name: str,
        namespace: Literal["public", "internal"],
        published_date: int,
        policy_status: Literal["active", "superseded"] = "active",
        replace_existing: bool = True,
    ) -> None:
        """Reads a Markdown file, chunks by top-level sections (with sliding fallback), and upserts to Pinecone."""
        path = Path(md_path)
        if not path.exists():
            print(f"[SKIP] File not found: {md_path}")
            return

        if replace_existing:
            self.delete_document(doc_id, namespace)

        raw_text = path.read_text(encoding="utf-8").strip()
        if not raw_text:
            return

        # Split cleanly at level-2 Markdown headings so each policy section remains cohesive
        sections = re.split(r"(?m)^(?=##\s+)", raw_text)
        chunks: list[dict] = []

        for sec_idx, sec in enumerate(sections, start=1):
            sec_text = sec.strip()
            if len(sec_text) <= 60:
                continue

            first_line = sec_text.splitlines()[0].lstrip("#").strip()
            section_label = first_line[:80] if first_line else f"Section {sec_idx}"

            if len(sec_text) <= settings.pdf_chunk_size:
                pieces = [sec_text]
            else:
                pieces = []
                start = 0
                while start < len(sec_text):
                    piece = sec_text[start : start + settings.pdf_chunk_size].strip()
                    if len(piece) > 60:
                        pieces.append(piece)
                    start += settings.pdf_chunk_size - settings.pdf_chunk_overlap

            for piece in pieces:
                chunks.append(
                    {
                        "text": piece,
                        "metadata": {
                            "source_type": "markdown",
                            "source_name": source_name,
                            "published_date": published_date,
                            "policy_status": policy_status,
                            "citation": f"{source_name} — {section_label}",
                        },
                    }
                )

        kept, skipped = self._dedup_and_upsert(
            doc_id=doc_id,
            chunks=chunks,
            namespace=namespace,
            enable_semantic_dedup=False,
        )
        print(f"[MARKDOWN] {source_name} ({namespace}): upserted {kept} chunks (skipped {skipped}).")
    
    def ingest_youtube_townhall(
        self,
        video_id: str,
        doc_id: str,
        title: str,
        published_date: int,
        namespace: Literal["public", "internal"] = "public",
        policy_status: Literal["active", "superseded"] = "active",
    ) -> None:
        """
        Fetches captions via youtube-transcript-api (v1.2+ .fetch() syntax),
        groups them into ~90-second overlapping windows with clickable YouTube timestamp URLs,
        and deduplicates older Town Hall Q&As against newer ones.
        """
        self.delete_document(doc_id, namespace)
        try:
            raw_segments = self.yt_api.fetch(video_id, languages=["en"]).to_raw_data()
        except Exception as exc:
            print(f"[ERROR] Could not fetch transcript for YouTube ID '{video_id}': {exc}")
            return

        chunks: list[dict] = []
        window_sec = settings.youtube_window_seconds
        overlap_sec = settings.youtube_overlap_seconds

        if not raw_segments:
            return

        max_time = raw_segments[-1]["start"] + raw_segments[-1].get("duration", 0)
        cursor = 0.0

        while cursor < max_time:
            window_end = cursor + window_sec
            window_texts = [
                seg["text"].replace("\n", " ").strip()
                for seg in raw_segments
                if cursor <= seg["start"] < window_end
            ]
            combined = " ".join(window_texts).strip()
            if len(combined) > 80:
                start_int = int(cursor)
                mins, secs = divmod(start_int, 60)
                hrs, mins = divmod(mins, 60)
                ts_label = f"{hrs:02d}:{mins:02d}:{secs:02d}"
                url = f"https://youtu.be/{video_id}?t={start_int}"

                chunks.append(
                    {
                        "text": combined,
                        "metadata": {
                            "source_type": "youtube_townhall",
                            "source_name": title,
                            "video_id": video_id,
                            "start_seconds": start_int,
                            "timestamp_url": url,
                            "published_date": published_date,
                            "policy_status": policy_status,
                            "citation": f"{title} [{ts_label}]({url})",
                        },
                    }
                )
            cursor += window_sec - overlap_sec

        kept, skipped = self._dedup_and_upsert(
            doc_id=doc_id,
            chunks=chunks,
            namespace=namespace,
            enable_semantic_dedup=True,  # Drops redundant older Q&As in favor of newer Town Halls
        )
        print(
            f"[YOUTUBE] {title} ({published_date}): upserted {kept} chunks, "
            f"deduplicated {skipped} redundant chunks."
        )


def run_full_ingestion() -> None:
    pipeline = IngestionPipeline()

    print("\n--- 1. Ingesting PUBLIC Sources (Newest -> Oldest) ---")

    # Official Public Program Guide PDF
    pipeline.ingest_pdf(
        pdf_path="docs/public/learn2earn_public_program_guide.pdf",
        doc_id="l2e_public_guide",
        source_name="Learn2Earn Public Program Guide",
        namespace="public",
        published_date=20261129,
        policy_status="active",
    )

    # Verified 2026 Policy Changelog (Sep-Nov 2026 Town Hall updates)
    pipeline.ingest_markdown(
        md_path="docs/public/2026_policy_changelog.md",
        doc_id="l2e_2026_policy_changelog",
        source_name="Learn2Earn 2026 Policy Changelog",
        namespace="public",
        published_date=20261127,
        policy_status="active",
    )

    # All 4 YouTube Town Halls in one list (ordered newest -> oldest)
    townhalls = [
        {
            "video_id": "CctQJezcLo8",
            "doc_id": "townhall_2026_11_27",
            "title": "L2E Final 2026 Town Hall (Nov 27, 2026)",
            "published_date": 20261127,
            "policy_status": "active",
        },
        {
            "video_id": "Ly1uZqsJZgk",
            "doc_id": "townhall_2026_10_23",
            "title": "L2E Community Town Hall (Oct 23, 2026)",
            "published_date": 20261023,
            "policy_status": "active",
        },
        {
            "video_id": "1zMcjiDJkZ0",
            "doc_id": "townhall_2026_09_08",
            "title": "L2E Community Town Hall (Sep 8, 2026)",
            "published_date": 20260908,
            "policy_status": "active",
        },
        {
            "video_id": "KwXcAKtrPYI",
            "doc_id": "townhall_2026_05_22",
            "title": "L2E First Community Town Hall (May 22, 2026)",
            "published_date": 20260522,
            "policy_status": "superseded",  # Older $10,000 flat-fee model replaced in Sep-Nov 2026
        },
    ]

    for th in townhalls:
        pipeline.ingest_youtube_townhall(**th, namespace="public")

    print("\n--- 2. Ingesting INTERNAL Sources (Fellow-Only Namespace) ---")

    # Confidential Enrollment Agreement + Schedule 2 Code of Conduct
    # NOTE: Ensure `docs/internal/` is in .gitignore so this PDF is never pushed to GitHub!
    pipeline.ingest_pdf(
        pdf_path="docs/internal/Learn2Earn_Enrollment_Agreement.pdf",
        doc_id="l2e_enrollment_agreement",
        source_name="Learn2Earn Learner Enrollment Agreement",
        namespace="internal",
        published_date=20260522,
        policy_status="superseded",  # Revised Dec 1, 2026 agreement supersedes $10k terms when signed
    )

    stats = pipeline.index.describe_index_stats()
    print("\n--- Ingestion Complete! Pinecone Index Stats ---")
    print(stats)


if __name__ == "__main__":
    run_full_ingestion()