#!/usr/bin/env python3
"""
CLI tool to generate DR scenarios and seed them into the database.

Usage:
  python -m src.cli.seed                       # Generate all scenarios
  python -m src.cli.seed --category database   # Only database scenarios
  python -m src.cli.seed --list                # List available scenarios
  python -m src.cli.seed --dry-run             # Generate without saving to DB
  python -m src.cli.seed --force               # Re-generate even if already seeded
"""

import argparse
import json
import logging
import sys
from typing import Optional

from src.database.connection import DatabaseManager
from src.database.models import DocumentChunk
from src.embeddings.bedrock_client import BedrockEmbeddingsClient
from src.generation.llm_client import BedrockLLMClient
from src.generation.scenario_generator import (
    SCENARIOS,
    DisasterRecoveryScenarioGenerator,
    chunk_document,
)
from src.utils.config import get_settings
from src.utils.logging import setup_logging

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate DR scenarios and seed them into the vector database.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--category",
        type=str,
        default=None,
        help="Only generate scenarios for this category (e.g. database, load_balancer).",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        default=False,
        help="List all available scenarios and exit.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="Generate scenarios but do NOT save them to the database.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        default=False,
        help="Re-generate and overwrite scenarios that already exist in the database.",
    )
    return parser.parse_args()


def list_scenarios(category_filter: Optional[str] = None) -> None:
    """Print the table of all defined scenarios."""
    print("\nAvailable DR Scenarios")
    print("=" * 60)
    total = 0
    for cat, scenarios in SCENARIOS.items():
        if category_filter and cat != category_filter:
            continue
        print(f"\n[{cat}]")
        for name, severity, tags in scenarios:
            tags_str = ", ".join(tags[:4])
            print(f"  {name:<35} severity={severity:<8} tags=[{tags_str}]")
            total += 1
    print(f"\nTotal: {total} scenario(s)")


def doc_exists(db: DatabaseManager, doc_id: str) -> bool:
    """Return True if at least one chunk with this doc_id already exists."""
    from sqlalchemy import select

    with db.session() as sess:
        result = sess.execute(
            select(DocumentChunk.id).where(DocumentChunk.doc_id == doc_id).limit(1)
        ).first()
        return result is not None


def upsert_chunks(
    db: DatabaseManager,
    embeddings_client: BedrockEmbeddingsClient,
    doc: dict,
    chunks: list[str],
    force: bool,
) -> int:
    """Embed and upsert all chunks for a document.

    Returns the number of chunks written.
    """
    doc_id = doc["doc_id"]

    # Delete existing chunks when --force is specified
    if force:
        from sqlalchemy import delete

        with db.session() as sess:
            deleted = sess.execute(
                delete(DocumentChunk).where(DocumentChunk.doc_id == doc_id)
            ).rowcount
            if deleted:
                logger.info("Deleted %d existing chunks for doc_id=%s", deleted, doc_id)

    logger.info("Embedding %d chunks for doc_id=%s ...", len(chunks), doc_id)
    embeddings = embeddings_client.embed_batch(chunks)

    tags_json = json.dumps(doc["tags"])

    with db.session() as sess:
        for idx, (chunk_text, embedding) in enumerate(zip(chunks, embeddings)):
            chunk_obj = DocumentChunk(
                doc_id=doc_id,
                doc_title=doc["doc_title"],
                content=chunk_text,
                chunk_index=idx,
                category=doc["category"],
                severity=doc["severity"],
                tags=tags_json,
                embedding=embedding,
            )
            sess.merge(chunk_obj)

    return len(chunks)


def main() -> None:
    args = parse_args()
    settings = get_settings()
    setup_logging(settings.log_level)

    if args.list:
        list_scenarios(args.category)
        sys.exit(0)

    # Initialise database
    if not args.dry_run:
        logger.info("Initialising database...")
        db = DatabaseManager(settings)
        db.init_db()
        logger.info("Database ready.")
    else:
        db = None  # type: ignore[assignment]

    # Initialise Bedrock clients
    logger.info("Initialising AWS Bedrock clients...")
    embeddings_client = BedrockEmbeddingsClient(settings)
    llm_client = BedrockLLMClient(settings)
    generator = DisasterRecoveryScenarioGenerator(llm_client)

    # Collect scenarios to process
    scenarios_to_run: list[tuple[str, str]] = []
    for cat, scenarios in SCENARIOS.items():
        if args.category and cat != args.category:
            continue
        for name, _sev, _tags in scenarios:
            scenarios_to_run.append((cat, name))

    total = len(scenarios_to_run)
    logger.info("Will process %d scenario(s).", total)

    success_count = 0
    skip_count = 0
    error_count = 0

    for i, (category, scenario_name) in enumerate(scenarios_to_run, start=1):
        doc_id = f"{category}_{scenario_name}"
        prefix = f"[{i}/{total}] {doc_id}"

        # Skip if already exists and --force not set
        if not args.dry_run and not args.force and doc_exists(db, doc_id):
            logger.info("%s — already exists, skipping (use --force to overwrite).", prefix)
            skip_count += 1
            continue

        try:
            # Generate content via Claude
            logger.info("%s — generating content via Claude...", prefix)
            doc = generator.generate_scenario(category, scenario_name)
            char_count = len(doc["content"])
            logger.info("%s — generated %d characters.", prefix, char_count)

            # Chunk the document
            chunks = chunk_document(doc["content"], chunk_size=1000, overlap_chars=200)
            logger.info("%s — split into %d chunks.", prefix, len(chunks))

            if args.dry_run:
                print(f"\n{'='*60}")
                print(f"DRY RUN: {doc['doc_title']}")
                print(f"Category: {doc['category']} | Severity: {doc['severity']}")
                print(f"Tags: {doc['tags']}")
                print(f"Chunks: {len(chunks)}")
                print(f"\n--- Content preview (first 500 chars) ---")
                print(doc["content"][:500])
                print("...")
                success_count += 1
                continue

            # Embed and upsert chunks
            written = upsert_chunks(db, embeddings_client, doc, chunks, args.force)
            logger.info("%s — saved %d chunks to database.", prefix, written)
            success_count += 1

        except Exception as exc:
            logger.error("%s — ERROR: %s", prefix, exc, exc_info=True)
            error_count += 1

    # Summary
    print("\n" + "=" * 60)
    print("Seeding Summary")
    print("=" * 60)
    print(f"  Total scenarios : {total}")
    print(f"  Succeeded       : {success_count}")
    print(f"  Skipped         : {skip_count}")
    print(f"  Errors          : {error_count}")
    if args.dry_run:
        print("  (dry-run mode — nothing was written to the database)")
    print("=" * 60)

    if error_count > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
