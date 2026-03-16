"""AWS Bedrock LLM client for Claude models."""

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


class BedrockLLMClient:
    """Client for text generation via Claude models on AWS Bedrock."""

    def __init__(self, settings: Settings) -> None:
        self.model_id = settings.bedrock_llm_model
        boto_kwargs = settings.get_boto3_kwargs()
        self.client: Any = boto3.client("bedrock-runtime", **boto_kwargs)
        logger.info(
            "BedrockLLMClient initialised (model=%s, region=%s)",
            self.model_id,
            settings.aws_region,
        )

    @retry(
        retry=retry_if_exception_type(Exception),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=30),
        reraise=True,
    )
    def generate(
        self,
        prompt: str,
        max_tokens: int = 2048,
        temperature: float = 0.3,
    ) -> str:
        """Generate a text response from Claude via the Bedrock Messages API.

        Args:
            prompt: User prompt text.
            max_tokens: Maximum tokens to generate.
            temperature: Sampling temperature (0.0–1.0).

        Returns:
            Generated text string.
        """
        body = json.dumps(
            {
                "anthropic_version": "bedrock-2023-05-31",
                "max_tokens": max_tokens,
                "temperature": temperature,
                "messages": [{"role": "user", "content": prompt}],
            }
        )

        response = self.client.invoke_model(
            modelId=self.model_id,
            body=body,
            contentType="application/json",
            accept="application/json",
        )

        result = json.loads(response["body"].read())
        return result["content"][0]["text"]
