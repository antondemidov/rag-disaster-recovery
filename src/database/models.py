"""SQLAlchemy ORM models for the disaster recovery RAG system."""

from datetime import datetime

from pgvector.sqlalchemy import Vector
from sqlalchemy import DateTime, Integer, String, Text, UniqueConstraint, func
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    """Base class for all ORM models."""

    pass


class DocumentChunk(Base):
    """Stores chunked DR scenario knowledge with vector embeddings."""

    __tablename__ = "document_chunks"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)

    # Source document identification
    doc_id: Mapped[str] = mapped_column(String(255), nullable=False)
    doc_title: Mapped[str] = mapped_column(Text, nullable=False)

    # Chunk content
    content: Mapped[str] = mapped_column(Text, nullable=False)
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False)

    # Metadata for filtering and context
    category: Mapped[str] = mapped_column(String(100), nullable=False)
    severity: Mapped[str] = mapped_column(String(50), nullable=False)
    tags: Mapped[str] = mapped_column(Text, nullable=False, default="[]")  # JSON array as text

    # Vector embedding (Amazon Titan Embeddings v2 = 1024 dimensions)
    embedding: Mapped[list] = mapped_column(Vector(1024), nullable=True)

    # Timestamps
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )

    __table_args__ = (
        UniqueConstraint("doc_id", "chunk_index", name="uq_doc_chunk"),
    )

    def __repr__(self) -> str:
        return (
            f"<DocumentChunk(id={self.id}, doc_id={self.doc_id!r}, "
            f"chunk_index={self.chunk_index}, category={self.category!r})>"
        )
