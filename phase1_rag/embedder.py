"""
Phase 1 — Week 1-2
Vectorize rule chunks using OpenAI text-embedding-3-small and store in ChromaDB.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import List

import chromadb
from chromadb.utils import embedding_functions
from dotenv import load_dotenv
from loguru import logger

from phase1_rag.document_parser import RuleChunk

load_dotenv()

COLLECTION_NAME = "traffic_rules"


def get_chroma_client(db_path: str | None = None) -> chromadb.PersistentClient:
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


def embed_chunks(chunks: List[RuleChunk], db_path: str | None = None) -> None:
    """Upsert all rule chunks into ChromaDB."""
    client = get_chroma_client(db_path)
    collection = get_collection(client)

    ids = [c.rule_id for c in chunks]
    documents = [c.rule_text for c in chunks]
    metadatas = [{"source": c.source, "odd_tags": ",".join(c.odd_tags)} for c in chunks]

    # ChromaDB upsert handles duplicates gracefully
    collection.upsert(ids=ids, documents=documents, metadatas=metadatas)
    logger.info(f"Upserted {len(chunks)} chunks into ChromaDB collection '{COLLECTION_NAME}'")


def retrieve_top_k(query: str, k: int = 5, db_path: str | None = None) -> List[dict]:
    """
    Embed the query and return the top-k most relevant rule chunks.
    Returns list of dicts with keys: rule_id, rule_text, odd_tags, distance.
    """
    client = get_chroma_client(db_path)
    collection = get_collection(client)

    results = collection.query(query_texts=[query], n_results=k)

    chunks = []
    for i in range(len(results["ids"][0])):
        chunks.append(
            {
                "rule_id": results["ids"][0][i],
                "rule_text": results["documents"][0][i],
                "odd_tags": results["metadatas"][0][i].get("odd_tags", ""),
                "distance": results["distances"][0][i],
            }
        )

    logger.debug(f"Retrieved {len(chunks)} chunks for query: '{query[:60]}...'")
    return chunks


if __name__ == "__main__":
    # Smoke test — requires chunks already parsed and saved
    from phase1_rag.document_parser import load_chunks_from_sqlite

    db_path = Path(os.getenv("SQLITE_DB_PATH", "./data/rules.db"))
    chunks = load_chunks_from_sqlite(db_path)
    embed_chunks(chunks)

    results = retrieve_top_k("vehicle approaching red traffic light at intersection")
    for r in results:
        print(f"[{r['rule_id']}] dist={r['distance']:.4f} — {r['rule_text'][:80]}")
