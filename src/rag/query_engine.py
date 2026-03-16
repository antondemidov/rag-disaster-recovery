"""Disaster recovery RAG query engine."""

import logging
from typing import Optional

from src.database.connection import DatabaseManager
from src.embeddings.bedrock_client import BedrockEmbeddingsClient
from src.generation.llm_client import BedrockLLMClient
from src.retrieval.semantic_search import SemanticSearch
from src.utils.config import Settings

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = (
    "You are an expert Site Reliability Engineer and disaster recovery specialist. "
    "You provide clear, actionable, step-by-step guidance for resolving infrastructure incidents. "
    "Base your answers primarily on the provided documentation, but supplement with your expertise "
    "when needed. Always prioritize: 1) Stopping the bleeding (immediate mitigation), "
    "2) Root cause investigation, 3) Recovery steps, 4) Prevention. "
    "Be concise and direct — engineers need fast answers during incidents."
)


def _build_rag_prompt(
    user_question: str,
    context_chunks: list[dict],
    max_context_length: int,
) -> str:
    """Build the full RAG prompt combining system context and retrieved documentation."""
    if not context_chunks:
        return (
            f"{_SYSTEM_PROMPT}\n\n"
            "NOTE: No relevant documentation was found in the knowledge base for this query. "
            "Answer based on your general SRE expertise.\n\n"
            f"INCIDENT QUESTION:\n{user_question}"
        )

    # Build context section, respecting max_context_length
    context_parts: list[str] = []
    total_chars = 0
    for i, chunk in enumerate(context_chunks, start=1):
        header = (
            f"[Source {i}] {chunk['doc_title']} "
            f"(category: {chunk['category']}, severity: {chunk['severity']}, "
            f"similarity: {chunk['similarity']:.3f})\n"
        )
        body = chunk["content"].strip()
        entry = f"{header}{body}\n"
        if total_chars + len(entry) > max_context_length:
            # Include a truncated version of the remaining budget
            remaining = max_context_length - total_chars
            if remaining > 200:
                entry = entry[:remaining] + "\n[...truncated...]"
                context_parts.append(entry)
            break
        context_parts.append(entry)
        total_chars += len(entry)

    context_text = "\n---\n".join(context_parts)

    return (
        f"{_SYSTEM_PROMPT}\n\n"
        "RELEVANT DISASTER RECOVERY DOCUMENTATION:\n"
        "==========================================\n"
        f"{context_text}\n"
        "==========================================\n\n"
        f"INCIDENT QUESTION:\n{user_question}\n\n"
        "Provide a clear, structured response with:\n"
        "1. Immediate actions (first 5 minutes)\n"
        "2. Investigation steps\n"
        "3. Recovery procedure\n"
        "4. Verification\n"
        "5. Prevention (brief)\n"
        "\nCite the source documents where relevant."
    )


class DisasterRecoveryQueryEngine:
    """Orchestrates the full RAG pipeline for disaster recovery queries."""

    def __init__(
        self,
        db_manager: DatabaseManager,
        embeddings_client: BedrockEmbeddingsClient,
        llm_client: BedrockLLMClient,
        settings: Settings,
    ) -> None:
        self.settings = settings
        self.llm = llm_client
        self.search = SemanticSearch(db_manager, embeddings_client)

    def query(
        self,
        user_question: str,
        category: Optional[str] = None,
        top_k: Optional[int] = None,
    ) -> dict:
        """Answer a disaster recovery question using the RAG pipeline.

        Args:
            user_question: The incident question from the engineer.
            category: Optional category filter for the vector search.
            top_k: Number of context chunks to retrieve (default from settings).

        Returns:
            Dict with keys: answer, sources, category, chunks_found.
        """
        effective_top_k = top_k if top_k is not None else self.settings.top_k_results
        logger.info("RAG query: %r (category=%s, top_k=%d)", user_question[:80], category, effective_top_k)

        # Step 1: Semantic search for relevant documentation
        chunks = self.search.search(
            query=user_question,
            top_k=effective_top_k,
            category=category,
        )
        logger.info("Retrieved %d relevant chunks", len(chunks))

        if not chunks:
            logger.warning("No relevant documentation found for query; using LLM-only fallback.")

        # Step 2: Build RAG prompt
        prompt = _build_rag_prompt(
            user_question=user_question,
            context_chunks=chunks,
            max_context_length=self.settings.max_context_length,
        )

        # Step 3: LLM generation
        answer = self.llm.generate(prompt, max_tokens=2048, temperature=0.3)

        # Step 4: Format sources for the response
        sources = [
            {
                "doc_id": c["doc_id"],
                "doc_title": c["doc_title"],
                "category": c["category"],
                "severity": c["severity"],
                "similarity": c["similarity"],
            }
            for c in chunks
        ]

        # Deduplicate sources by doc_id (keep highest similarity per document)
        seen_doc_ids: set[str] = set()
        deduped_sources: list[dict] = []
        for src in sorted(sources, key=lambda x: x["similarity"], reverse=True):
            if src["doc_id"] not in seen_doc_ids:
                deduped_sources.append(src)
                seen_doc_ids.add(src["doc_id"])

        return {
            "answer": answer,
            "sources": deduped_sources,
            "category": category,
            "chunks_found": len(chunks),
        }
