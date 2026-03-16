"""Unit tests for the disaster recovery scenario generator."""

import json
import pytest

from src.generation.scenario_generator import (
    SCENARIOS,
    DisasterRecoveryScenarioGenerator,
    chunk_document,
)


# ---------------------------------------------------------------------------
# SCENARIOS registry tests
# ---------------------------------------------------------------------------


class TestScenariosRegistry:
    def test_all_required_categories_present(self):
        required_categories = {
            "database",
            "load_balancer",
            "application",
            "infrastructure",
            "cache",
            "queue",
        }
        assert required_categories.issubset(set(SCENARIOS.keys()))

    def test_each_category_has_at_least_one_scenario(self):
        for category, scenarios in SCENARIOS.items():
            assert len(scenarios) >= 1, f"Category '{category}' has no scenarios."

    def test_scenario_tuple_structure(self):
        """Each scenario entry must be a 3-tuple: (name, severity, tags)."""
        valid_severities = {"critical", "high", "medium", "low"}
        for category, scenarios in SCENARIOS.items():
            for entry in scenarios:
                assert len(entry) == 3, (
                    f"Scenario entry in '{category}' must have exactly 3 elements, got {entry}"
                )
                name, severity, tags = entry
                assert isinstance(name, str) and name, f"Scenario name must be non-empty string in '{category}'"
                assert severity in valid_severities, (
                    f"Severity '{severity}' for '{category}/{name}' is not valid."
                )
                assert isinstance(tags, list) and len(tags) >= 1, (
                    f"Tags for '{category}/{name}' must be a non-empty list."
                )
                for tag in tags:
                    assert isinstance(tag, str), (
                        f"Each tag in '{category}/{name}' must be a string."
                    )

    def test_minimum_twenty_scenarios_total(self):
        total = sum(len(v) for v in SCENARIOS.values())
        assert total >= 20, f"Expected at least 20 scenarios, found {total}."

    def test_required_database_scenarios_present(self):
        db_names = {name for name, _, _ in SCENARIOS["database"]}
        required = {
            "replication_lag",
            "connection_pool_exhaustion",
            "disk_full",
            "deadlock_storm",
            "slow_queries_spike",
            "point_in_time_recovery",
        }
        assert required.issubset(db_names), f"Missing: {required - db_names}"

    def test_required_load_balancer_scenarios_present(self):
        lb_names = {name for name, _, _ in SCENARIOS["load_balancer"]}
        required = {"4xx_spike", "5xx_spike", "ssl_cert_expiry", "all_targets_unhealthy"}
        assert required.issubset(lb_names), f"Missing: {required - lb_names}"

    def test_scenario_names_are_unique_within_category(self):
        for category, scenarios in SCENARIOS.items():
            names = [name for name, _, _ in scenarios]
            assert len(names) == len(set(names)), (
                f"Duplicate scenario names in category '{category}': {names}"
            )

    def test_doc_ids_globally_unique(self):
        all_doc_ids = []
        for category, scenarios in SCENARIOS.items():
            for name, _, _ in scenarios:
                all_doc_ids.append(f"{category}_{name}")
        assert len(all_doc_ids) == len(set(all_doc_ids)), "Duplicate doc_ids found across categories."


# ---------------------------------------------------------------------------
# chunk_document tests
# ---------------------------------------------------------------------------


class TestChunkDocument:
    def test_empty_string_returns_empty_list(self):
        assert chunk_document("") == []

    def test_single_short_paragraph_returns_one_chunk(self):
        text = "This is a short paragraph."
        chunks = chunk_document(text)
        assert len(chunks) == 1
        assert chunks[0] == text

    def test_long_document_splits_into_multiple_chunks(self):
        # Create a document with 5 paragraphs of ~300 chars each (~1500 total)
        para = "A" * 300
        doc = "\n\n".join([para] * 5)
        chunks = chunk_document(doc, chunk_size=500, overlap_chars=100)
        assert len(chunks) > 1

    def test_chunks_cover_full_content(self):
        """Every paragraph should appear in at least one chunk."""
        paragraphs = [f"Paragraph {i}: " + "X" * 100 for i in range(10)]
        doc = "\n\n".join(paragraphs)
        chunks = chunk_document(doc, chunk_size=300, overlap_chars=100)

        all_chunk_text = " ".join(chunks)
        for i, para in enumerate(paragraphs):
            # Check the unique identifier is present
            assert f"Paragraph {i}:" in all_chunk_text, f"Paragraph {i} missing from chunks."

    def test_no_empty_chunks(self):
        paragraphs = ["Para one.", "", "Para two.", "Para three."]
        doc = "\n\n".join(paragraphs)
        chunks = chunk_document(doc)
        for chunk in chunks:
            assert chunk.strip(), "Found an empty chunk."

    def test_overlap_exists_between_consecutive_chunks(self):
        """The last paragraph of chunk N should appear at the start of chunk N+1."""
        # Create paragraphs of 250 chars each so they split at chunk_size=500
        para = lambda n: f"[P{n}] " + "W" * 244
        doc = "\n\n".join(para(i) for i in range(6))
        chunks = chunk_document(doc, chunk_size=500, overlap_chars=260)

        if len(chunks) >= 2:
            # The last line of chunk[0] should appear somewhere in chunk[1]
            last_para_of_first = chunks[0].split("\n\n")[-1]
            assert last_para_of_first in chunks[1], (
                "No overlap detected between chunk 0 and chunk 1."
            )

    def test_whitespace_only_document_returns_empty(self):
        assert chunk_document("   \n\n   \n\n   ") == []

    def test_single_very_long_paragraph_is_kept_as_one_chunk(self):
        """A paragraph longer than chunk_size should not be discarded."""
        long_para = "Z" * 5000
        chunks = chunk_document(long_para, chunk_size=1000)
        assert len(chunks) >= 1
        assert long_para in "".join(chunks)


# ---------------------------------------------------------------------------
# DisasterRecoveryScenarioGenerator tests
# ---------------------------------------------------------------------------


class TestDisasterRecoveryScenarioGenerator:
    def _make_generator(self, llm_response: str) -> DisasterRecoveryScenarioGenerator:
        from unittest.mock import MagicMock

        llm_client = MagicMock()
        llm_client.generate.return_value = llm_response
        return DisasterRecoveryScenarioGenerator(llm_client)

    def test_generate_scenario_returns_correct_keys(self):
        gen = self._make_generator("# Runbook content here\n\nDetails...")
        result = gen.generate_scenario("database", "replication_lag")

        assert set(result.keys()) == {"doc_id", "doc_title", "content", "category", "severity", "tags"}

    def test_generate_scenario_doc_id_format(self):
        gen = self._make_generator("content")
        result = gen.generate_scenario("database", "replication_lag")
        assert result["doc_id"] == "database_replication_lag"

    def test_generate_scenario_uses_llm(self):
        from unittest.mock import MagicMock

        llm_client = MagicMock()
        llm_client.generate.return_value = "Generated runbook"
        gen = DisasterRecoveryScenarioGenerator(llm_client)
        gen.generate_scenario("cache", "redis_down")
        llm_client.generate.assert_called_once()

    def test_generate_scenario_severity_matches_registry(self):
        gen = self._make_generator("content")
        result = gen.generate_scenario("database", "replication_lag")
        assert result["severity"] == "critical"

    def test_generate_scenario_tags_match_registry(self):
        gen = self._make_generator("content")
        result = gen.generate_scenario("database", "replication_lag")
        assert "replication" in result["tags"]
        assert "postgresql" in result["tags"]

    def test_generate_scenario_content_is_llm_output(self):
        gen = self._make_generator("My custom runbook text")
        result = gen.generate_scenario("application", "memory_leak")
        assert result["content"] == "My custom runbook text"

    def test_generate_all_scenarios_calls_llm_for_each(self):
        from unittest.mock import MagicMock

        llm_client = MagicMock()
        llm_client.generate.return_value = "runbook"
        gen = DisasterRecoveryScenarioGenerator(llm_client)

        total_scenarios = sum(len(v) for v in SCENARIOS.values())
        results = gen.generate_all_scenarios()

        assert len(results) == total_scenarios
        assert llm_client.generate.call_count == total_scenarios

    def test_generate_all_scenarios_with_category_filter(self):
        from unittest.mock import MagicMock

        llm_client = MagicMock()
        llm_client.generate.return_value = "runbook"
        gen = DisasterRecoveryScenarioGenerator(llm_client)

        results = gen.generate_all_scenarios(category_filter="cache")
        assert all(r["category"] == "cache" for r in results)
        assert len(results) == len(SCENARIOS["cache"])

    def test_generate_all_scenarios_handles_llm_error_gracefully(self):
        from unittest.mock import MagicMock

        llm_client = MagicMock()
        llm_client.generate.side_effect = RuntimeError("Bedrock throttled")
        gen = DisasterRecoveryScenarioGenerator(llm_client)

        # Should not raise — errors are caught per scenario
        results = gen.generate_all_scenarios(category_filter="cache")
        assert results == []

    def test_generate_scenario_unknown_scenario_uses_defaults(self):
        """An unknown scenario name should fall back to default severity/tags."""
        gen = self._make_generator("content")
        result = gen.generate_scenario("database", "unknown_scenario_xyz")
        assert result["severity"] == "high"  # Default fallback
        assert "database" in result["tags"]
