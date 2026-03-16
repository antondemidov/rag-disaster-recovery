"""Simple API key authentication for the FastAPI chatbot."""

import logging

from fastapi import HTTPException, Security, status
from fastapi.security import APIKeyHeader

from src.utils.config import Settings

logger = logging.getLogger(__name__)

_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def verify_api_key(
    api_key: str = Security(_api_key_header),
    settings: Settings = None,  # type: ignore[assignment]
) -> str:
    """Validate the X-API-Key header against the configured allowed keys.

    Args:
        api_key: Value extracted from the X-API-Key request header.
        settings: Application settings containing the allowed key list.

    Returns:
        The validated API key string.

    Raises:
        HTTPException(401): If the key is missing or not recognised.
    """
    if not api_key:
        logger.warning("Request received without X-API-Key header.")
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing API key. Provide it via the X-API-Key header.",
        )

    if api_key not in settings.api_key_list:
        logger.warning("Invalid API key attempted: %r", api_key[:8] + "...")
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid API key.",
        )

    return api_key
