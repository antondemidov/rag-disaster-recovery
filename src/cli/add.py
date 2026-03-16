#!/usr/bin/env python3
"""
CLI tool to add custom DR scenarios to the knowledge base.

Scenarios can be provided in three ways:

1. From a YAML file (recommended for multiple scenarios):
   python -m src.cli.add --file scenarios/my_runbooks.yaml

2. From a single raw Markdown/text file (the content itself, no generation):
   python -m src.cli.add --content-file runbooks/redis_oom.md \\
       --title "Redis OOM on primary" --category cache --severity critical

3. By describing a new scenario and letting Claude generate the runbook:
   python -m src.cli.add --generate \\
       --category database --name aurora_failover \\
       --severity critical \\
       --tags "aurora,failover,rds,postgresql"

YAML file format:
  See scenarios/custom_example.yaml for a full annotated example.
  Each scenario must have: category, name, severity, tags (list), and either:
    - content: (raw runbook text / Markdown — no LLM generation)
    - generate: true  (ask Claude to generate the runbook)
    - title + description: used as extra context for generation (optional)
"""

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Optional

import yaml

from src.database.connection import DatabaseManager
from src.database.models import DocumentChunk
from src.embeddings.bedrock_client import BedrockEmbeddingsClient
from src.generation.llm_client import BedrockLLMClient
from src.generation.scenario_generator import (
    DisasterRecoveryScenarioGenerator,
    chunk_document,
)
from src.utils.config import get_settings
from src.utils.logging import setup_logging

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# YAML schema helpers
# ---------------------------------------------------------------------------

def _validate_scenario_entry(entry: dict, index: int) -> None:
    """Raise ValueError if a scenario dict is missing required fields."""
    required = {"category", "name", "severity"}
    missing = required - entry.keys()
    if missing:
        raise ValueError(
            f"Scenario #{index + 1} is missing required fields: {missing}. "
            f"Got: {list(entry.keys())}"
        )
    valid_severities = {"critical", "high", "medium", "low"}
    if entry["severity"] not in valid_severities:
        raise ValueError(
            f"Scenario #{index + 1} has invalid severity {entry['severity']!r}. "
            f"Must be one of: {valid_severities}"
        )
    if "content" not in entry and not entry.get("generate"):
        raise ValueError(
            f"Scenario #{index + 1} ({entry['name']!r}) must have either "
            "'content' (raw text) or 'generate: true'."
        )


def load_yaml_scenarios(path: Path) -> list[dict]:
    """Load and validate scenarios from a YAML file."""
    with open(path, "r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)

    if not isinstance(data, list):
        # Support top-level key 'scenarios:' as well
        if isinstance(data, dict) and "scenarios" in data:
            data = data["scenarios"]
        else:
            raise ValueError(
                "YAML file must be a list of scenario objects, or a dict with "
                "a top-level 'scenarios' key."
            )

    for i, entry in enumerate(data):
        _validate_scenario_entry(entry, i)

    return data


# ---------------------------------------------------------------------------
# Core ingestion helper (shared across all three input modes)
# ---------------------------------------------------------------------------

def ingest_document(
    db: DatabaseManager,
    embeddings_client: BedrockEmbeddingsClient,
    doc: dict,
    force: bool,
) -> int:
    """Chunk, embed, and upsert a document into the database.

    Args:
        db: Active DatabaseManager.
        embeddings_client: Bedrock embeddings client.
        doc: Document dict with keys: doc_id, doc_title, content,
             category, severity, tags (list[str]).
        force: If True, delete existing chunks before inserting.

    Returns:
        Number of chunks written.
    """
    from sqlalchemy import delete, select

    doc_id = doc["doc_id"]

    if force:
        with db.session() as sess:
            deleted = sess.execute(
                delete(DocumentChunk).where(DocumentChunk.doc_id == doc_id)
            ).rowcount
            if deleted:
                logger.info("Deleted %d existing chunks for %s", deleted, doc_id)

    chunks = chunk_document(doc["content"], chunk_size=1000, overlap_chars=200)
    logger.info("  Embedding %d chunks for %s ...", len(chunks), doc_id)
    embeddings = embeddings_client.embed_batch(chunks)

    tags_json = json.dumps(doc["tags"])
    with db.session() as sess:
        for idx, (text, emb) in enumerate(zip(chunks, embeddings)):
            sess.merge(
                DocumentChunk(
                    doc_id=doc_id,
                    doc_title=doc["doc_title"],
                    content=text,
                    chunk_index=idx,
                    category=doc["category"],
                    severity=doc["severity"],
                    tags=tags_json,
                    embedding=emb,
                )
            )

    logger.info("  Saved %d chunks for %s.", len(chunks), doc_id)
    return len(chunks)


def doc_exists(db: DatabaseManager, doc_id: str) -> bool:
    from sqlalchemy import select

    with db.session() as sess:
        return (
            sess.execute(
                select(DocumentChunk.id)
                .where(DocumentChunk.doc_id == doc_id)
                .limit(1)
            ).first()
            is not None
        )


# ---------------------------------------------------------------------------
# CLI argument parsing
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Add custom DR scenarios to the knowledge base.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    # --- Input source (mutually exclusive) ---
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--file",
        type=Path,
        metavar="PATH",
        help="Path to a YAML file containing one or more scenario definitions.",
    )
    source.add_argument(
        "--content-file",
        type=Path,
        metavar="PATH",
        help="Path to a plain-text or Markdown file to use as runbook content directly.",
    )
    source.add_argument(
        "--generate",
        action="store_true",
        default=False,
        help="Generate runbook content via Claude (requires --category and --name).",
    )

    # --- Metadata for --content-file and --generate ---
    meta = parser.add_argument_group("scenario metadata (for --content-file / --generate)")
    meta.add_argument("--category", type=str, help="Category, e.g. database, load_balancer.")
    meta.add_argument("--name", type=str, help="Scenario identifier, e.g. aurora_failover.")
    meta.add_argument("--title", type=str, help="Human-readable title (optional).")
    meta.add_argument(
        "--severity",
        type=str,
        choices=["critical", "high", "medium", "low"],
        default="high",
    )
    meta.add_argument(
        "--tags",
        type=str,
        default="",
        help="Comma-separated list of tags, e.g. 'aurora,failover,rds'.",
    )
    meta.add_argument(
        "--description",
        type=str,
        default="",
        help="Extra context for Claude when using --generate.",
    )

    # --- Behaviour flags ---
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="Process scenarios but do NOT write to the database.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        default=False,
        help="Overwrite existing entries with the same doc_id.",
    )

    return parser.parse_args()


# ---------------------------------------------------------------------------
# Scenario builders
# ---------------------------------------------------------------------------

def _build_doc_from_content_file(args: argparse.Namespace) -> dict:
    """Build a document dict from a raw content file + CLI metadata."""
    for field in ("category", "name"):
        if not getattr(args, field):
            raise SystemExit(f"--{field} is required when using --content-file.")

    content = args.content_file.read_text(encoding="utf-8")
    name = args.name
    category = args.category
    title = args.title or f"{category.replace('_', ' ').title()}: {name.replace('_', ' ').title()}"
    tags = [t.strip() for t in args.tags.split(",") if t.strip()] or [category, name]

    return {
        "doc_id": f"{category}_{name}",
        "doc_title": title,
        "content": content,
        "category": category,
        "severity": args.severity,
        "tags": tags,
    }


def _build_doc_from_generation(
    args: argparse.Namespace,
    generator: DisasterRecoveryScenarioGenerator,
) -> dict:
    """Generate runbook content via Claude and return a document dict."""
    for field in ("category", "name"):
        if not getattr(args, field):
            raise SystemExit(f"--{field} is required when using --generate.")

    category = args.category
    name = args.name
    tags = [t.strip() for t in args.tags.split(",") if t.strip()] or [category, name]
    title = args.title or f"{category.replace('_', ' ').title()}: {name.replace('_', ' ').title()}"

    # Build a custom generation prompt that incorporates the user's description
    from src.generation.scenario_generator import _build_generation_prompt
    base_prompt = _build_generation_prompt(category, name, args.severity)
    if args.description:
        base_prompt = (
            f"{base_prompt}\n\nAdditional context from the operator:\n{args.description}"
        )

    logger.info("Generating runbook via Claude for %s/%s ...", category, name)
    content = generator.llm.generate(base_prompt, max_tokens=4096, temperature=0.4)

    return {
        "doc_id": f"{category}_{name}",
        "doc_title": title,
        "content": content,
        "category": category,
        "severity": args.severity,
        "tags": tags,
    }


def _build_doc_from_yaml_entry(
    entry: dict,
    generator: Optional[DisasterRecoveryScenarioGenerator],
) -> dict:
    """Convert a validated YAML scenario entry into a document dict."""
    category = entry["category"]
    name = entry["name"]
    title = entry.get("title") or f"{category.replace('_', ' ').title()}: {name.replace('_', ' ').title()}"
    tags = entry.get("tags") or [category, name]
    severity = entry["severity"]
    doc_id = entry.get("doc_id") or f"{category}_{name}"

    if entry.get("generate"):
        if generator is None:
            raise RuntimeError("LLM generator is required for 'generate: true' entries.")
        from src.generation.scenario_generator import _build_generation_prompt
        base_prompt = _build_generation_prompt(category, name, severity)
        if entry.get("description"):
            base_prompt += f"\n\nAdditional context:\n{entry['description']}"
        logger.info("  Generating runbook via Claude for %s/%s ...", category, name)
        content = generator.llm.generate(base_prompt, max_tokens=4096, temperature=0.4)
    else:
        content = entry["content"]

    return {
        "doc_id": doc_id,
        "doc_title": title,
        "content": content,
        "category": category,
        "severity": severity,
        "tags": tags if isinstance(tags, list) else [t.strip() for t in tags.split(",")],
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()
    settings = get_settings()
    setup_logging(settings.log_level)

    # Initialise DB
    db: Optional[DatabaseManager] = None
    if not args.dry_run:
        logger.info("Initialising database...")
        db = DatabaseManager(settings)
        db.init_db()

    # Initialise Bedrock clients
    embeddings_client = BedrockEmbeddingsClient(settings)

    # LLM client only needed when generating content
    needs_llm = args.generate or (
        args.file and any(
            e.get("generate") for e in (
                load_yaml_scenarios(args.file) if args.file and args.file.exists() else []
            )
        )
    )
    generator: Optional[DisasterRecoveryScenarioGenerator] = None
    if needs_llm or args.generate:
        llm_client = BedrockLLMClient(settings)
        generator = DisasterRecoveryScenarioGenerator(llm_client)

    # ------------------------------------------------------------------ #
    # Build the list of documents to ingest
    # ------------------------------------------------------------------ #
    docs: list[dict] = []

    if args.file:
        logger.info("Loading scenarios from %s ...", args.file)
        entries = load_yaml_scenarios(args.file)
        logger.info("Found %d scenario(s) in YAML file.", len(entries))

        # We need the LLM if any entry requires generation
        if any(e.get("generate") for e in entries) and generator is None:
            llm_client = BedrockLLMClient(settings)
            generator = DisasterRecoveryScenarioGenerator(llm_client)

        for entry in entries:
            docs.append(_build_doc_from_yaml_entry(entry, generator))

    elif args.content_file:
        docs.append(_build_doc_from_content_file(args))

    elif args.generate:
        if generator is None:
            llm_client = BedrockLLMClient(settings)
            generator = DisasterRecoveryScenarioGenerator(llm_client)
        docs.append(_build_doc_from_generation(args, generator))

    # ------------------------------------------------------------------ #
    # Ingest
    # ------------------------------------------------------------------ #
    success = 0
    skipped = 0
    errors = 0
    total = len(docs)

    for i, doc in enumerate(docs, start=1):
        doc_id = doc["doc_id"]
        prefix = f"[{i}/{total}] {doc_id}"

        if args.dry_run:
            print(f"\n{'='*60}")
            print(f"DRY RUN — would ingest: {doc['doc_title']}")
            print(f"  doc_id   : {doc_id}")
            print(f"  category : {doc['category']}")
            print(f"  severity : {doc['severity']}")
            print(f"  tags     : {doc['tags']}")
            chunks = chunk_document(doc["content"])
            print(f"  chunks   : {len(chunks)}")
            print(f"  content preview:\n{doc['content'][:400]}\n  ...")
            success += 1
            continue

        assert db is not None

        if not args.force and doc_exists(db, doc_id):
            logger.info("%s — already exists, skipping (use --force to overwrite).", prefix)
            skipped += 1
            continue

        try:
            written = ingest_document(db, embeddings_client, doc, args.force)
            logger.info("%s — ingested %d chunks.", prefix, written)
            success += 1
        except Exception as exc:
            logger.error("%s — ERROR: %s", prefix, exc, exc_info=True)
            errors += 1

    print("\n" + "=" * 60)
    print("Ingestion Summary")
    print("=" * 60)
    print(f"  Total     : {total}")
    print(f"  Succeeded : {success}")
    print(f"  Skipped   : {skipped}")
    print(f"  Errors    : {errors}")
    if args.dry_run:
        print("  (dry-run — nothing written to database)")
    print("=" * 60)

    if errors > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
