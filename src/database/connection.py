"""Database connection management for the disaster recovery RAG system."""

import logging
from contextlib import contextmanager
from typing import Generator

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session, sessionmaker

from src.database.models import Base
from src.utils.config import Settings

logger = logging.getLogger(__name__)


class DatabaseManager:
    """Manages PostgreSQL database connections and schema initialization."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.engine: Engine = create_engine(
            settings.database_url,
            pool_size=5,
            max_overflow=10,
            pool_pre_ping=True,
            echo=False,
        )
        self._session_factory = sessionmaker(bind=self.engine, expire_on_commit=False)

    @contextmanager
    def session(self) -> Generator[Session, None, None]:
        """Provide a transactional database session context manager."""
        sess = self._session_factory()
        try:
            yield sess
            sess.commit()
        except Exception:
            sess.rollback()
            raise
        finally:
            sess.close()

    def init_db(self) -> None:
        """Initialize the database: enable pgvector, create tables, add indexes."""
        logger.info("Initializing database schema...")

        with self.engine.begin() as conn:
            # Enable pgvector extension
            conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
            logger.info("pgvector extension enabled.")

        # Create tables (without ORM-defined indexes to avoid duplicate errors)
        Base.metadata.create_all(self.engine, checkfirst=True)
        logger.info("All tables created (or already exist).")

        # Create all indexes idempotently via raw SQL
        index_ddl = [
            "CREATE INDEX IF NOT EXISTS ix_document_chunks_doc_id ON document_chunks (doc_id)",
            "CREATE INDEX IF NOT EXISTS ix_document_chunks_category ON document_chunks (category)",
            """
            DO $$
            BEGIN
                IF NOT EXISTS (
                    SELECT 1 FROM pg_indexes
                    WHERE tablename = 'document_chunks'
                      AND indexname = 'ix_document_chunks_embedding'
                ) THEN
                    CREATE INDEX ix_document_chunks_embedding
                    ON document_chunks
                    USING ivfflat (embedding vector_cosine_ops)
                    WITH (lists = 100);
                END IF;
            END
            $$;
            """,
        ]
        with self.engine.begin() as conn:
            for ddl in index_ddl:
                conn.execute(text(ddl))
        logger.info("All indexes ensured.")

    def health_check(self) -> bool:
        """Return True if the database is reachable, False otherwise."""
        try:
            with self.engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            return True
        except OperationalError as exc:
            logger.warning("Database health check failed: %s", exc)
            return False
