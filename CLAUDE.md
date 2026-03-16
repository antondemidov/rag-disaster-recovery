# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

A research/science project: a RAG chatbot that helps engineers during disaster recovery by suggesting actionable steps for critical infrastructure incidents.

**Two-phase system:**
1. **Scenario Generator** — uses Claude (via AWS Bedrock) to generate detailed DR runbooks for 75 predefined incident types and seeds them into PostgreSQL/pgvector
2. **RAG Query Engine** — embeds incoming questions, retrieves relevant runbook chunks, uses Claude to synthesize actionable guidance

**Stack:** Python 3.12, AWS Bedrock (Titan Embeddings v2 + Claude Sonnet 4.5), PostgreSQL/pgvector, FastAPI

## Setup

```bash
python3.12 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # fill in AWS credentials — see notes below
docker-compose up -d        # PostgreSQL 15 with pgvector on port 5432
```

**Critical `.env` notes:**
- Use `BEDROCK_REGION=us-east-1` — **not** `AWS_REGION`. aws-vault sets `AWS_REGION` in the shell and pydantic-settings would pick it up over `.env`, pointing Bedrock at the wrong region and breaking the `us.anthropic.*` cross-region inference profile.
- The `us.anthropic.claude-sonnet-4-5-20250929-v1:0` cross-region inference profile only works when calling from `us-east-1`.
- When using aws-vault, all three STS credentials (`AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_SESSION_TOKEN`) are injected automatically — the app passes them to boto3 via `get_boto3_kwargs()`.

No Alembic migration needed — `init_db()` calls `create_all()` + idempotent `CREATE INDEX IF NOT EXISTS` DDL automatically on first seed/startup.

## Common Commands

```bash
# Seed the database with all 75 generated DR scenarios (~60–70 min)
python -m src.cli.seed

# With aws-vault (recommended)
aws-vault exec <profile> --duration=8h -- python -m src.cli.seed

# Seed options
python -m src.cli.seed --list                  # list available scenarios
python -m src.cli.seed --category database     # only database scenarios (~5–12 min)
python -m src.cli.seed --dry-run               # generate content, don't save
python -m src.cli.seed --force                 # re-generate existing docs

# API server
python -m uvicorn src.api.main:app --reload --port 8000

# With aws-vault
aws-vault exec <profile> -- python -m uvicorn src.api.main:app --reload --port 8000

# Query the chatbot
curl -s -X POST http://localhost:8000/query \
  -H "X-API-Key: dev_key_1" \
  -H "Content-Type: application/json" \
  -d '{"query": "replication lag is increasing on main DB, what do I do?"}' | python3 -m json.tool

# Category-filtered query (more precise, same latency)
curl -s -X POST http://localhost:8000/query \
  -H "X-API-Key: dev_key_1" \
  -H "Content-Type: application/json" \
  -d '{"query": "4xx errors spiking", "category": "load_balancer"}' | python3 -m json.tool

# Health check (no auth)
curl http://localhost:8000/health

# Tests
pytest tests/unit/ -v
pytest tests/ --cov=src --cov-report=html
```

## Architecture

### Data Flow
```
Seed phase:
  SCENARIOS registry → Claude generates runbook text → chunk_document() →
  Titan Embeddings v2 (1024-dim) → PostgreSQL/pgvector (document_chunks table)

Query phase:
  User question → Titan embed → pgvector cosine search → top-K chunks →
  RAG prompt → Claude Sonnet → answer + sources
```

### Module Map
```
src/
├── utils/
│   ├── config.py          # Pydantic Settings v2, get_settings(), get_boto3_kwargs()
│   └── logging.py         # setup_logging()
├── database/
│   ├── models.py           # DocumentChunk ORM (Vector 1024), unique(doc_id, chunk_index)
│   └── connection.py       # DatabaseManager: session(), init_db(), health_check()
├── embeddings/
│   └── bedrock_client.py   # BedrockEmbeddingsClient: embed_text(), embed_batch()
├── generation/
│   ├── llm_client.py       # BedrockLLMClient: generate() — Claude Messages API
│   └── scenario_generator.py  # DisasterRecoveryScenarioGenerator + chunk_document()
├── retrieval/
│   └── semantic_search.py  # SemanticSearch: embed query → pgvector cosine SQL
├── rag/
│   └── query_engine.py     # DisasterRecoveryQueryEngine: search → prompt → LLM → response
├── api/
│   ├── models.py           # QueryRequest, QueryResponse, SourceDoc, HealthResponse
│   ├── auth.py             # verify_api_key() FastAPI dependency (X-API-Key header)
│   └── main.py             # FastAPI app, lifespan init, POST /query, GET /health
└── cli/
    └── seed.py             # CLI seeder: generate → chunk → embed → upsert
```

### Scenario Registry (`src/generation/scenario_generator.py`)
75 scenarios across 10 categories:
- **database** (12): replication_lag, connection_pool_exhaustion, disk_full, deadlock_storm, slow_queries_spike, point_in_time_recovery, + 6 more
- **application** (10): memory_leak, oom_kill, cpu_spike, failed_deployment_rollback, + 6 more
- **infrastructure** (10): disk_full_server, network_partition, dns_failure, + 7 more
- **multi_region** (10): regional failover, cross-region replication lag, + 8 more
- **load_balancer** (8): 4xx_spike, 5xx_spike, ssl_cert_expiry, all_targets_unhealthy, connection_timeout_spike, + 3 more
- **kubernetes** (7): pod crash loops, node pressure, eviction, + 4 more
- **cache** (3): redis_down, cache_stampede, + 1 more
- **queue** (3): consumer_lag_spike, + 2 more
- **security** (6): credential rotation, IAM policy lockout, + 4 more
- **monitoring** (6): alert storm, metrics gap, log pipeline failure, + 3 more

Each entry in `SCENARIOS` is `(scenario_name, severity, tags)`. To add new scenarios, extend the dict — the seeder picks them up automatically.

### Database Schema
- `document_chunks`: doc_id (indexed), doc_title, content, chunk_index, category (indexed), severity, tags (JSON string), embedding (Vector 1024), created_at
- Unique constraint on `(doc_id, chunk_index)`
- IVFFlat index on embedding column (cosine ops, lists=100)
- All indexes created via `CREATE INDEX IF NOT EXISTS` in `init_db()` — safe to call repeatedly

### Key Config (`src/utils/config.py`)
| Variable | Default |
|---|---|
| `BEDROCK_REGION` | `us-east-1` |
| `BEDROCK_LLM_MODEL` | `us.anthropic.claude-sonnet-4-5-20250929-v1:0` |
| `BEDROCK_EMBEDDING_MODEL` | `amazon.titan-embed-text-v2:0` |
| `TOP_K_RESULTS` | 5 |
| `MAX_CONTEXT_LENGTH` | 6000 |

### pgvector SQL gotcha
The `::vector` cast in pgvector queries conflicts with psycopg's named-parameter syntax (`:name`). The embedding literal and all other values are inlined directly as f-strings in `semantic_search.py` — do not switch to SQLAlchemy bind params for that query.
