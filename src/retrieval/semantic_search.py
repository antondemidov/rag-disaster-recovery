"""Semantic search over stored document chunks using pgvector cosine similarity."""

import logging
from typing import Optional

from sqlalchemy import text

from src.database.connection import DatabaseManager
from src.embeddings.bedrock_client import BedrockEmbeddingsClient

logger = logging.getLogger(__name__)


def _embedding_to_pg_literal(embedding: list[float]) -> str:
    """Convert a Python float list to the PostgreSQL vector literal format."""
    return "[" + ",".join(str(x) for x in embedding) + "]"


class SemanticSearch:
    """Performs semantic (vector) search over the document_chunks table."""

    def __init__(
        self,
        db_manager: DatabaseManager,
        embeddings_client: BedrockEmbeddingsClient,
    ) -> None:
        self.db = db_manager
        self.embeddings = embeddings_client

    def search(
        self,
        query: str,
        top_k: int = 5,
        category: Optional[str] = None,
    ) -> list[dict]:
        """Search for the most relevant document chunks for a given query.

        Args:
            query: Natural-language query string.
            top_k: Number of results to return.
            category: Optional category filter (e.g. "database", "network").

        Returns:
            List of result dicts ordered by descending similarity.
            Each dict contains: doc_id, doc_title, content, category,
            severity, tags, similarity.
        """
        logger.debug("Embedding query: %r", query[:80])
        query_embedding = self.embeddings.embed_text(query)
        embedding_literal = _embedding_to_pg_literal(query_embedding)

        # Inline both the embedding literal and all other values directly.
        # psycopg + SQLAlchemy text() cannot handle ::vector casts alongside bind params.
        category_clause = (
            f"category = '{category}'" if category else "TRUE"
        )
        sql = text(
            f"""
            SELECT
                doc_id,
                doc_title,
                content,
                category,
                severity,
                tags,
                1 - (embedding <=> '{embedding_literal}'::vector) AS similarity
            FROM document_chunks
            WHERE {category_clause}
            ORDER BY embedding <=> '{embedding_literal}'::vector
            LIMIT {top_k}
            """
        )

        with self.db.session() as sess:
            rows = sess.execute(sql).fetchall()

        results = [
            {
                "doc_id": row.doc_id,
                "doc_title": row.doc_title,
                "content": row.content,
                "category": row.category,
                "severity": row.severity,
                "tags": row.tags,
                "similarity": float(row.similarity),
            }
            for row in rows
        ]

        logger.debug("Search returned %d results (top_k=%d)", len(results), top_k)
        return results
