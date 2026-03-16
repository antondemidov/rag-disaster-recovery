"""FastAPI application entry point for the disaster recovery chatbot."""

import logging
from contextlib import asynccontextmanager
from typing import Annotated, AsyncGenerator, Optional

from fastapi import Depends, FastAPI, Header, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from src.api.models import (
    FailoverRequest,
    FailoverResponse,
    HealthResponse,
    QueryRequest,
    QueryResponse,
    SourceDoc,
)
from src.database.connection import DatabaseManager
from src.embeddings.bedrock_client import BedrockEmbeddingsClient
from src.generation.llm_client import BedrockLLMClient
from src.multi_region.region_manager import RegionManager
from src.rag.query_engine import DisasterRecoveryQueryEngine
from src.utils.config import Settings, get_settings
from src.utils.logging import setup_logging

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Application-level singletons (initialised in lifespan)
# ---------------------------------------------------------------------------
_db_manager: Optional[DatabaseManager] = None
_query_engine: Optional[DisasterRecoveryQueryEngine] = None
_embeddings_client: Optional[BedrockEmbeddingsClient] = None
_settings: Optional[Settings] = None
_region_manager: Optional[RegionManager] = None


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Initialise and tear down application-level resources."""
    global _db_manager, _query_engine, _embeddings_client, _settings, _region_manager

    settings = get_settings()
    _settings = settings
    setup_logging(settings.log_level)

    logger.info("Starting Disaster Recovery Chatbot API...")

    # Multi-region manager — start background health polling
    _region_manager = RegionManager(settings)
    _region_manager.start_health_polling()
    logger.info(
        "RegionManager started. Active region: %s. DR regions: %s.",
        _region_manager.active_region,
        settings.dr_regions or "none configured",
    )

    # Database
    _db_manager = DatabaseManager(settings)
    _db_manager.init_db()
    logger.info("Database initialised.")

    # Bedrock clients
    _embeddings_client = BedrockEmbeddingsClient(settings)
    llm_client = BedrockLLMClient(settings)
    logger.info("Bedrock clients initialised.")

    # Query engine
    _query_engine = DisasterRecoveryQueryEngine(
        db_manager=_db_manager,
        embeddings_client=_embeddings_client,
        llm_client=llm_client,
        settings=settings,
    )
    logger.info("Query engine ready. API is live.")

    yield

    logger.info("Shutting down Disaster Recovery Chatbot API.")
    if _region_manager:
        _region_manager.stop_health_polling()


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Disaster Recovery Chatbot API",
    description=(
        "RAG-powered chatbot that provides actionable guidance during infrastructure incidents. "
        "Backed by AWS Bedrock (Claude + Titan Embeddings) and PostgreSQL/pgvector."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://localhost:8000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Exception handlers
# ---------------------------------------------------------------------------


@app.exception_handler(Exception)
async def generic_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.exception("Unhandled exception for %s %s: %s", request.method, request.url, exc)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"detail": "An internal server error occurred. Please try again later."},
    )


# ---------------------------------------------------------------------------
# Dependency helpers
# ---------------------------------------------------------------------------


def get_app_settings() -> Settings:
    if _settings is None:
        raise RuntimeError("Settings not initialised.")
    return _settings


def get_region_manager_dep() -> RegionManager:
    if _region_manager is None:
        raise RuntimeError("RegionManager not initialised.")
    return _region_manager


def get_query_engine_dep() -> DisasterRecoveryQueryEngine:
    if _query_engine is None:
        raise RuntimeError("Query engine not initialised.")
    return _query_engine


def require_api_key(
    x_api_key: Annotated[Optional[str], Header()] = None,
) -> str:
    """FastAPI dependency that validates the X-API-Key header."""
    settings = get_app_settings()

    if not x_api_key:
        logger.warning("Request received without X-API-Key header.")
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing API key. Provide it via the X-API-Key header.",
        )

    if x_api_key not in settings.api_key_list:
        logger.warning("Invalid API key attempted.")
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid API key.",
        )

    return x_api_key


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


@app.get("/health", response_model=HealthResponse, tags=["Operations"])
async def health_check() -> HealthResponse:
    """Return the health status of all system components."""
    db_ok = _db_manager.health_check() if _db_manager else False
    bedrock_ok = _embeddings_client is not None

    region_summary = _region_manager.status_summary() if _region_manager else {}
    overall = "ok" if (db_ok and bedrock_ok) else "degraded"

    return HealthResponse(
        status=overall,
        database=db_ok,
        bedrock=bedrock_ok,
        active_region=region_summary.get("active_region"),
        regions=region_summary.get("regions"),
    )


@app.get("/regions", tags=["Multi-Region"])
async def list_regions(
    rm: Annotated[RegionManager, Depends(get_region_manager_dep)],
    _api_key: Annotated[str, Depends(require_api_key)],
) -> dict:
    """Return the current health status of all configured AWS regions."""
    return rm.status_summary()


@app.post("/failover", response_model=FailoverResponse, tags=["Multi-Region"])
async def trigger_failover(
    request: FailoverRequest,
    rm: Annotated[RegionManager, Depends(get_region_manager_dep)],
    _api_key: Annotated[str, Depends(require_api_key)],
) -> FailoverResponse:
    """Manually trigger a regional failover.

    Switches the active region to *target_region*. The region manager will
    start routing health checks and new Bedrock calls against the new region.
    Note: database connection failover requires restarting the service with an
    updated ``DATABASE_HOSTS`` env var pointing to the DR database endpoint.

    Requires a valid API key in the **X-API-Key** header.
    """
    try:
        event = rm.failover(
            target_region=request.target_region,
            reason=request.reason,
        )
    except (ValueError, KeyError) as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    return FailoverResponse(
        from_region=event.from_region,
        to_region=event.to_region,
        reason=event.reason,
        triggered_by=event.triggered_by,
        timestamp=event.timestamp,
    )


@app.post("/query", response_model=QueryResponse, tags=["Chatbot"])
async def query_endpoint(
    request: QueryRequest,
    engine: Annotated[DisasterRecoveryQueryEngine, Depends(get_query_engine_dep)],
    _api_key: Annotated[str, Depends(require_api_key)],
) -> QueryResponse:
    """Answer an incident question using the RAG pipeline.

    Requires a valid API key in the **X-API-Key** header.
    """
    try:
        result = engine.query(
            user_question=request.query,
            category=request.category,
            top_k=request.top_k,
        )
    except Exception as exc:
        logger.exception("Error during RAG query: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to process query. Please try again.",
        ) from exc

    sources = [
        SourceDoc(
            doc_id=src["doc_id"],
            doc_title=src["doc_title"],
            category=src["category"],
            severity=src["severity"],
            similarity=src["similarity"],
        )
        for src in result["sources"]
    ]

    return QueryResponse(
        answer=result["answer"],
        sources=sources,
        chunks_found=result["chunks_found"],
        category_filter=result["category"],
    )
