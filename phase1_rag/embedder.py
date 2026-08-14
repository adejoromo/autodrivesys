"""
Phase 1 — Week 1-2
Vectorise rule chunks with OpenAI text-embedding-3-small and store in ChromaDB.

Features:
  - Batch upsert with configurable batch size (avoids OpenAI rate limits)
  - Filtered retrieval by ODD tag
  - Collection stats helper
  - Graceful handling of empty collection on first query
"""



from __future__ import annotations
import sys as _sys, os as _os
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), ".."))

import os
from pathlib import Path
from typing import List, Optional

import chromadb
from chromadb.utils import embedding_functions
from dotenv import load_dotenv
from loguru import logger

from phase1_rag.document_parser import RuleChunk

load_dotenv()

COLLECTION_NAME = "traffic_rules"
EMBED_BATCH_SIZE = 100   # OpenAI allows up to 2048 inputs per request; keep low for safety


def get_chroma_client(db_path: Optional[str] = None) -> chromadb.PersistentClient:
    path = db_path or os.getenv("CHROMA_DB_PATH", "./data/chromadb")
    Path(path).mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=path)


def get_collection(client: chromadb.PersistentClient) -> chromadb.Collection:
    openai_ef = embedding_functions.OpenAIEmbeddingFunction(
        api_key=os.getenv("OPENAI_API_KEY"),
        model_name="text-embedding-3-small",
    )
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=openai_ef,
        metadata={"hnsw:space": "cosine"},
    )


def embed_chunks(
    chunks: List[RuleChunk],
    db_path: Optional[str] = None,
    batch_size: int = EMBED_BATCH_SIZE,
) -> None:
    """
    Upsert all rule chunks into ChromaDB in batches.
    Batching prevents hitting OpenAI token-per-minute limits on large corpora.
    """
    if not chunks:
        logger.warning("embed_chunks called with empty list — nothing to do")
        return

    client = get_chroma_client(db_path)
    collection = get_collection(client)

    total = len(chunks)
    upserted = 0

    for start in range(0, total, batch_size):
        batch = chunks[start : start + batch_size]
        collection.upsert(
            ids       =[c.rule_id  for c in batch],
            documents =[c.rule_text for c in batch],
            metadatas =[
                {"source": c.source, "odd_tags": ",".join(c.odd_tags)}
                for c in batch
            ],
        )
        upserted += len(batch)
        logger.debug(f"Embedded {upserted}/{total} chunks")

    logger.info(
        f"Upserted {total} chunks into ChromaDB collection '{COLLECTION_NAME}'"
    )


def retrieve_top_k(
    query: str,
    k: int = 5,
    db_path: Optional[str] = None,
    odd_tag_filter: Optional[str] = None,
) -> List[dict]:
    """
    Embed the query and return the top-k most semantically relevant rule chunks.

    Args:
        query:          Natural language query string.
        k:              Number of results to return.
        db_path:        Override ChromaDB path.
        odd_tag_filter: If set, restrict results to chunks tagged with this ODD tag.

    Returns:
        List of dicts: {rule_id, rule_text, odd_tags, distance, source}
    """
    client = get_chroma_client(db_path)
    collection = get_collection(client)

    # Guard: if collection is empty return empty list instead of crashing
    if collection.count() == 0:
        logger.warning(
            "ChromaDB collection is empty. Run phase1_rag/ingest.py first."
        )
        return []

    where = {"odd_tags": {"$contains": odd_tag_filter}} if odd_tag_filter else None

    query_kwargs: dict = dict(query_texts=[query], n_results=min(k, collection.count()))
    if where:
        query_kwargs["where"] = where

    results = collection.query(**query_kwargs)

    chunks = []
    for i in range(len(results["ids"][0])):
        chunks.append({
            "rule_id":   results["ids"][0][i],
            "rule_text": results["documents"][0][i],
            "odd_tags":  results["metadatas"][0][i].get("odd_tags", ""),
            "source":    results["metadatas"][0][i].get("source", ""),
            "distance":  results["distances"][0][i],
        })

    logger.debug(
        f"Retrieved {len(chunks)} chunks for query: '{query[:60]}'"
        + (f" [tag_filter={odd_tag_filter}]" if odd_tag_filter else "")
    )
    return chunks


def collection_stats(db_path: Optional[str] = None) -> dict:
    """Return basic stats about the current ChromaDB collection."""
    client = get_chroma_client(db_path)
    collection = get_collection(client)
    count = collection.count()
    sources: dict = {}
    if count > 0:
        # Peek at metadata to summarise sources
        peek = collection.peek(min(count, 500))
        for meta in peek["metadatas"]:
            src = meta.get("source", "unknown")
            sources[src] = sources.get(src, 0) + 1
    return {"total_chunks": count, "sources": sources}


if __name__ == "__main__":
    """
    Embed all chunks from SQLite into ChromaDB, then run a test query.
    Usage: python -m phase1_rag.embedder [query]
    """
    import sys
    import os
    from dotenv import load_dotenv
    from phase1_rag.document_parser import load_chunks_from_sqlite

    load_dotenv()
    db_path = Path(os.getenv("SQLITE_DB_PATH", "./data/rules.db"))

    print("Loading chunks from SQLite...")
    chunks = load_chunks_from_sqlite(db_path)
    print(f"Loaded {len(chunks)} chunks")

    print("Embedding into ChromaDB...")
    embed_chunks(chunks)
    stats = collection_stats()
    print(f"\nChromaDB stats: {stats}")

    # Test query
    query = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else \
        "vehicle approaching red traffic light at intersection"
    print(f"\nTest query: '{query}'")
    results = retrieve_top_k(query, k=3)
    print(f"\nTop {len(results)} results:")
    for r in results:
        print(f"  [{r['rule_id']}] dist={r['distance']:.4f} | {r['rule_text'][:80]}...")
