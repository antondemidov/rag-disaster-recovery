"""Shared pytest fixtures."""

from unittest.mock import MagicMock, patch

import pytest

from src.utils.config import Settings


@pytest.fixture
def mock_settings() -> Settings:
    """Return a Settings instance with safe test defaults (no real AWS/DB needed)."""
    return Settings(
        aws_region="us-east-1",
        aws_access_key_id="AKIAIOSFODNN7EXAMPLE",
        aws_secret_access_key="test_secret",
        bedrock_embedding_model="amazon.titan-embed-text-v2:0",
        bedrock_llm_model="us.anthropic.claude-sonnet-4-5-20250929-v1:0",
        database_host="localhost",
        database_port=5432,
        database_name="test_db",
        database_user="postgres",
        database_password="postgres",
        api_keys="test_key_1,test_key_2",
        log_level="DEBUG",
        top_k_results=3,
        max_context_length=4000,
    )


@pytest.fixture
def mock_boto3_client() -> MagicMock:
    """Return a MagicMock that mimics a boto3 bedrock-runtime client."""
    client = MagicMock()

    # Default embedding response (1024 zeros)
    embedding_body = MagicMock()
    embedding_body.read.return_value = b'{"embedding": ' + b"[0.0]" * 1 + b"}"

    import json

    embedding_response_data = json.dumps({"embedding": [0.0] * 1024}).encode()
    embedding_body.read.return_value = embedding_response_data
    client.invoke_model.return_value = {"body": embedding_body}

    return client


@pytest.fixture
def mock_llm_response() -> str:
    """Return a canned LLM response text for testing."""
    return (
        "## Immediate Actions\n"
        "1. Check replication status: `SELECT * FROM pg_stat_replication;`\n"
        "2. Monitor lag metric in CloudWatch.\n\n"
        "## Investigation\n"
        "Run: `SELECT now() - pg_last_xact_replay_timestamp() AS replication_delay;`\n"
    )
