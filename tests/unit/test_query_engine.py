"""Unit tests for the disaster recovery RAG query engine."""

import pytest
from unittest.mock import MagicMock, patch

from src.rag.query_engine import DisasterRecoveryQueryEngine, _build_rag_prompt
from src.utils.config import Settings


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def settings(mock_settings: Settings) -> Settings:
    return mock_settings


@pytest.fixture
def mock_db_manager() -> MagicMock:
    return MagicMock()


@pytest.fixture
def mock_embeddings_client() -> MagicMock:
    client = MagicMock()
    client.embed_text.return_value = [0.0] * 1024
    return client


@pytest.fixture
def mock_llm_client(mock_llm_response: str) -> MagicMock:
    client = MagicMock()
    client.generate.return_value = mock_llm_response
    return client


@pytest.fixture
def mock_semantic_search() -> MagicMock:
    search = MagicMock()
    search.search.return_value = [
        {
            "doc_id": "database_replication_lag",
            "doc_title": "Database: Replication Lag",
            "content": "Check pg_stat_replication for lag details.",
            "category": "database",
            "severity": "critical",
            "tags": '["replication", "postgresql"]',
            "similarity": 0.92,
        },
        {
            "doc_id": "database_slow_queries_spike",
            "doc_title": "Database: Slow Queries Spike",
            "content": "Use pg_stat_statements to identify slow queries.",
            "category": "database",
            "severity": "high",
            "tags": '["slow-queries", "postgresql"]',
            "similarity": 0.78,
        },
    ]
    return search


@pytest.fixture
def engine(
    mock_db_manager: MagicMock,
    mock_embeddings_client: MagicMock,
    mock_llm_client: MagicMock,
    settings: Settings,
) -> DisasterRecoveryQueryEngine:
    return DisasterRecoveryQueryEngine(
        db_manager=mock_db_manager,
        embeddings_client=mock_embeddings_client,
        llm_client=mock_llm_client,
        settings=settings,
    )


# ---------------------------------------------------------------------------
# _build_rag_prompt tests
# ---------------------------------------------------------------------------


class TestBuildRagPrompt:
    def test_no_context_chunks_includes_fallback_note(self):
        prompt = _build_rag_prompt("What do I do?", [], 6000)
        assert "No relevant documentation" in prompt
        assert "What do I do?" in prompt

    def test_with_context_includes_system_prompt(self):
        chunks = [
            {
                "doc_title": "DB Lag",
                "category": "database",
                "severity": "critical",
                "similarity": 0.9,
                "content": "Run pg_stat_replication.",
            }
        ]
        prompt = _build_rag_prompt("DB is lagging", chunks, 6000)
        assert "Site Reliability Engineer" in prompt
        assert "DB Lag" in prompt
        assert "Run pg_stat_replication." in prompt
        assert "DB is lagging" in prompt

    def test_prompt_contains_structured_response_instructions(self):
        chunks = [
            {
                "doc_title": "Test Doc",
                "category": "application",
                "severity": "high",
                "similarity": 0.8,
                "content": "Some content.",
            }
        ]
        prompt = _build_rag_prompt("Test question", chunks, 6000)
        assert "Immediate actions" in prompt or "immediate" in prompt.lower()
        assert "Investigation" in prompt or "investigation" in prompt.lower()
        assert "Recovery" in prompt or "recovery" in prompt.lower()

    def test_context_truncated_when_exceeds_max_length(self):
        big_content = "X" * 5000
        chunks = [
            {
                "doc_title": "Big Doc",
                "category": "database",
                "severity": "critical",
                "similarity": 0.95,
                "content": big_content,
            }
        ]
        prompt = _build_rag_prompt("Question", chunks, max_context_length=1000)
        # The prompt should exist but the content should be truncated
        assert len(prompt) < len(big_content) + 2000

    def test_multiple_sources_numbered_sequentially(self):
        chunks = [
            {
                "doc_title": f"Doc {i}",
                "category": "database",
                "severity": "high",
                "similarity": 0.9 - i * 0.1,
                "content": f"Content for doc {i}.",
            }
            for i in range(3)
        ]
        prompt = _build_rag_prompt("Question", chunks, 6000)
        assert "[Source 1]" in prompt
        assert "[Source 2]" in prompt
        assert "[Source 3]" in prompt


# ---------------------------------------------------------------------------
# DisasterRecoveryQueryEngine.query tests
# ---------------------------------------------------------------------------


class TestDisasterRecoveryQueryEngine:
    def test_query_returns_expected_keys(
        self, engine: DisasterRecoveryQueryEngine, mock_semantic_search: MagicMock
    ):
        with patch.object(engine, "search", mock_semantic_search):
            result = engine.query("Replication lag increasing on main DB")

        assert set(result.keys()) == {"answer", "sources", "category", "chunks_found"}

    def test_query_calls_search_with_correct_params(
        self, engine: DisasterRecoveryQueryEngine, mock_semantic_search: MagicMock
    ):
        with patch.object(engine, "search", mock_semantic_search):
            engine.query("test query", category="database", top_k=2)

        mock_semantic_search.search.assert_called_once_with(
            query="test query", top_k=2, category="database"
        )

    def test_query_uses_settings_top_k_when_not_specified(
        self, engine: DisasterRecoveryQueryEngine, mock_semantic_search: MagicMock, settings: Settings
    ):
        with patch.object(engine, "search", mock_semantic_search):
            engine.query("test query")

        mock_semantic_search.search.assert_called_once_with(
            query="test query", top_k=settings.top_k_results, category=None
        )

    def test_query_calls_llm(
        self,
        engine: DisasterRecoveryQueryEngine,
        mock_semantic_search: MagicMock,
        mock_llm_client: MagicMock,
    ):
        with patch.object(engine, "search", mock_semantic_search):
            engine.query("test query")

        mock_llm_client.generate.assert_called_once()

    def test_query_answer_comes_from_llm(
        self,
        engine: DisasterRecoveryQueryEngine,
        mock_semantic_search: MagicMock,
        mock_llm_response: str,
    ):
        with patch.object(engine, "search", mock_semantic_search):
            result = engine.query("test query")

        assert result["answer"] == mock_llm_response

    def test_query_chunks_found_reflects_search_results(
        self, engine: DisasterRecoveryQueryEngine, mock_semantic_search: MagicMock
    ):
        with patch.object(engine, "search", mock_semantic_search):
            result = engine.query("test query")

        assert result["chunks_found"] == 2

    def test_query_sources_deduped_by_doc_id(
        self, engine: DisasterRecoveryQueryEngine
    ):
        # Return duplicate doc_ids from search
        dup_search = MagicMock()
        dup_search.search.return_value = [
            {
                "doc_id": "database_replication_lag",
                "doc_title": "DB Lag",
                "content": "chunk 1",
                "category": "database",
                "severity": "critical",
                "tags": "[]",
                "similarity": 0.95,
            },
            {
                "doc_id": "database_replication_lag",  # duplicate
                "doc_title": "DB Lag",
                "content": "chunk 2",
                "category": "database",
                "severity": "critical",
                "tags": "[]",
                "similarity": 0.88,
            },
        ]

        with patch.object(engine, "search", dup_search):
            result = engine.query("replication lag")

        # Should be deduplicated to 1 source
        assert len(result["sources"]) == 1
        # Should keep the highest similarity
        assert result["sources"][0]["similarity"] == 0.95

    def test_query_with_no_results_still_calls_llm(
        self, engine: DisasterRecoveryQueryEngine, mock_llm_client: MagicMock
    ):
        empty_search = MagicMock()
        empty_search.search.return_value = []

        with patch.object(engine, "search", empty_search):
            result = engine.query("completely unknown scenario")

        mock_llm_client.generate.assert_called_once()
        assert result["chunks_found"] == 0
        assert result["sources"] == []

    def test_query_category_passthrough(
        self, engine: DisasterRecoveryQueryEngine, mock_semantic_search: MagicMock
    ):
        with patch.object(engine, "search", mock_semantic_search):
            result = engine.query("disk full", category="infrastructure")

        assert result["category"] == "infrastructure"

    def test_sources_have_required_fields(
        self, engine: DisasterRecoveryQueryEngine, mock_semantic_search: MagicMock
    ):
        with patch.object(engine, "search", mock_semantic_search):
            result = engine.query("test query")

        for source in result["sources"]:
            assert "doc_id" in source
            assert "doc_title" in source
            assert "category" in source
            assert "severity" in source
            assert "similarity" in source
