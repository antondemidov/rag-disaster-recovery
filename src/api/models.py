"""Pydantic request/response models for the FastAPI chatbot API."""

from typing import Optional

from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    """Request body for the /query endpoint."""

    query: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="The incident question or description to answer.",
        examples=["Replication lag is increasing on main DB, what do I do?"],
    )
    category: Optional[str] = Field(
        default=None,
        description=(
            "Optional category filter for the vector search. "
            "One of: database, load_balancer, application, infrastructure, cache, queue."
        ),
        examples=["database"],
    )
    top_k: Optional[int] = Field(
        default=None,
        ge=1,
        le=20,
        description="Number of context chunks to retrieve (default from server config).",
    )


class SourceDoc(BaseModel):
    """A single source document cited in the response."""

    doc_id: str
    doc_title: str
    category: str
    severity: str
    similarity: float = Field(ge=0.0, le=1.0)


class QueryResponse(BaseModel):
    """Response body for the /query endpoint."""

    answer: str = Field(description="The generated disaster recovery guidance.")
    sources: list[SourceDoc] = Field(
        default_factory=list,
        description="Source documents used to build the answer.",
    )
    chunks_found: int = Field(
        description="Total number of relevant chunks retrieved from the knowledge base."
    )
    category_filter: Optional[str] = Field(
        default=None,
        description="The category filter that was applied (if any).",
    )


class HealthResponse(BaseModel):
    """Response body for the /health endpoint."""

    status: str = Field(description="Overall service status ('ok' or 'degraded').")
    database: bool = Field(description="Whether the PostgreSQL database is reachable.")
    bedrock: bool = Field(description="Whether AWS Bedrock is reachable.")
    active_region: Optional[str] = Field(default=None, description="Currently active AWS region.")
    regions: Optional[list[dict]] = Field(default=None, description="Per-region health states.")


class FailoverRequest(BaseModel):
    """Request body for the POST /failover endpoint."""

    target_region: str = Field(
        description="AWS region to failover to, e.g. 'eu-west-1'."
    )
    reason: str = Field(
        default="manual operator request",
        description="Human-readable reason for the failover.",
    )


class FailoverResponse(BaseModel):
    """Response body for the POST /failover endpoint."""

    from_region: str
    to_region: str
    reason: str
    triggered_by: str
    timestamp: float
