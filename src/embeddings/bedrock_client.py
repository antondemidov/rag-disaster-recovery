"""AWS Bedrock embeddings client using Amazon Titan Embeddings v2."""

import json
import logging
from typing import Any

import boto3
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from src.utils.config import Settings

logger = logging.getLogger(__name__)

# Amazon Titan Embeddings v2 accepts up to ~8192 tokens; ~25 000 chars is a safe char limit.
_MAX_TEXT_CHARS = 25_000


class BedrockEmbeddingsClient:
    """Client for generating text embeddings via Amazon Titan Embeddings v2 on Bedrock."""

    def __init__(self, settings: Settings) -> None:
        self.model_id = settings.bedrock_embedding_model
        boto_kwargs = settings.get_boto3_kwargs()
        self.client: Any = boto3.client("bedrock-runtime", **boto_kwargs)
        logger.info(
            "BedrockEmbeddingsClient initialised (model=%s, region=%s)",
            self.model_id,
            settings.aws_region,
        )

    def embed_text(self, text: str) -> list[float]:
        """Generate a 1024-dimensional embedding for the given text.

        Args:
            text: Input text to embed.

        Returns:
            List of 1024 floats representing the embedding.
        """
        truncated = text[:_MAX_TEXT_CHARS]
        return self._call_titan(truncated)

    @retry(
        retry=retry_if_exception_type(Exception),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=30),
        reraise=True,
    )
    def _call_titan(self, text: str) -> list[float]:
        body = json.dumps({"inputText": text})
        response = self.client.invoke_model(
            modelId=self.model_id,
            body=body,
            contentType="application/json",
            accept="application/json",
        )
        result = json.loads(response["body"].read())
        return result["embedding"]

    def embed_batch(
        self, texts: list[str], batch_size: int = 20
    ) -> list[list[float]]:
        """Generate embeddings for a list of texts, processing in batches.

        Args:
            texts: List of input texts.
            batch_size: Number of texts to process per batch (Titan is called one at a time).

        Returns:
            List of embeddings in the same order as the input texts.
        """
        embeddings: list[list[float]] = []
        total = len(texts)
        for i in range(0, total, batch_size):
            batch = texts[i : i + batch_size]
            logger.debug(
                "Embedding batch %d-%d of %d", i + 1, min(i + batch_size, total), total
            )
            for text in batch:
                embedding = self.embed_text(text)
                embeddings.append(embedding)
        return embeddings
