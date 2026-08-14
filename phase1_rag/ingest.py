"""
Phase 1 — Master ingestion script.
Runs the full Phase 1 pipeline in one command:
  1. Parse Vienna Convention + MUTCD plain-text files
  2. Parse OpenSCENARIO .xosc files
  3. Parse nuScenes scenes (if devkit installed and data present)
  4. Save all chunks to SQLite
  5. Embed all chunks into ChromaDB
  6. Seed few-shot examples to data/few_shot_examples.json
  7. Print a collection summary

Usage:
  source .venv/bin/activate
  python -m phase1_rag.ingest

Options:
  --docs-dir      PATH   Directory containing .txt regulatory docs
                         (default: ./data/docs)
  --nuscenes-dir  PATH   nuScenes dataset root
                         (default: ./data/nuscenes)
  --nuscenes-ver  VER    nuScenes version string
                         (default: v1.0-mini)
  --max-scenes    N      Cap nuScenes scenes (0 = all)
  --skip-nuscenes        Skip nuScenes even if data is present
  --skip-embed           Parse and save to SQLite only, skip ChromaDB embedding
"""



from __future__ import annotations
import sys as _sys, os as _os
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), ".."))

import argparse
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from loguru import logger

load_dotenv()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="AutoDriveSys Phase 1 — Knowledge Ingestion Pipeline"
    )
    parser.add_argument("--docs-dir",      default="./data/docs",     type=Path)
    parser.add_argument("--nuscenes-dir",  default="./data/nuscenes", type=Path)
    parser.add_argument("--nuscenes-ver",  default="v1.0-mini")
    parser.add_argument("--max-scenes",    default=0, type=int,
                        help="Max nuScenes scenes to parse (0 = all)")
    parser.add_argument("--skip-nuscenes", action="store_true")
    parser.add_argument("--skip-embed",    action="store_true")
    args = parser.parse_args()

    db_path     = Path(os.getenv("SQLITE_DB_PATH",  "./data/rules.db"))
    chroma_path = os.getenv("CHROMA_DB_PATH", "./data/chromadb")

    # --- Imports after env is loaded ---
    from phase1_rag.document_parser import (
        parse_plain_text, save_chunks_to_sqlite, RuleChunk
    )
    from phase1_rag.openscenario_parser import parse_all_xosc
    from phase1_rag.nuscenes_parser import parse_nuscenes
    from phase1_rag.embedder import embed_chunks, collection_stats
    from phase1_rag.few_shot_builder import load_few_shot_examples

    all_chunks: list[RuleChunk] = []

    # -----------------------------------------------------------------------
    # Step 1: Plain-text regulatory documents
    # -----------------------------------------------------------------------
    logger.info("Step 1/4 — Parsing regulatory documents (.txt / .md)")
    docs_dir: Path = args.docs_dir
    txt_files = list(docs_dir.glob("*.txt")) + list(docs_dir.glob("*.md"))

    if not txt_files:
        logger.warning(
            f"No .txt files found in {docs_dir}. "
            "Convert your PDF documents first:\n"
            "  sudo apt install poppler-utils\n"
            "  pdftotext vienna_convention.pdf data/docs/vienna_convention.txt\n"
            "  pdftotext mutcd_part4.pdf data/docs/mutcd_part4.txt"
        )
    else:
        for doc_file in txt_files:
            prefix = doc_file.stem.upper().replace(" ", "_").replace("-", "_")
            chunks = parse_plain_text(doc_file, prefix)
            all_chunks.extend(chunks)
            logger.info(f"  {doc_file.name}: {len(chunks)} chunks")

    # -----------------------------------------------------------------------
    # Step 2: OpenSCENARIO .xosc files
    # -----------------------------------------------------------------------
    logger.info("Step 2/4 — Parsing OpenSCENARIO files (.xosc)")
    xosc_dir = docs_dir / "openscenario"
    if xosc_dir.exists():
        xosc_chunks = parse_all_xosc(xosc_dir)
        all_chunks.extend(xosc_chunks)
        logger.info(f"  OpenSCENARIO: {len(xosc_chunks)} chunks")
    else:
        logger.warning(
            f"OpenSCENARIO directory not found: {xosc_dir}\n"
            "Download examples:\n"
            "  git clone --depth 1 https://github.com/carla-simulator/scenario_runner.git /tmp/sr\n"
            "  cp /tmp/sr/srunner/examples/*.xosc data/docs/openscenario/"
        )

    # -----------------------------------------------------------------------
    # Step 3: nuScenes Motion Dataset
    # -----------------------------------------------------------------------
    logger.info("Step 3/4 — Parsing nuScenes dataset")
    if args.skip_nuscenes:
        logger.info("  Skipped (--skip-nuscenes flag set)")
    else:
        from phase1_rag.nuscenes_parser import parse_nuscenes, parse_nuscenes_json

        # Check for flat JSON layout first (data/docs/nuscene/)
        flat_json_dir = args.docs_dir / "nuscene"
        nuscenes_dir: Path = args.nuscenes_dir
        version_dir = nuscenes_dir / args.nuscenes_ver

        if flat_json_dir.exists() and (flat_json_dir / "scene.json").exists():
            logger.info(f"  Using direct JSON parser from {flat_json_dir}")
            ns_chunks = parse_nuscenes_json(flat_json_dir)
            all_chunks.extend(ns_chunks)
            logger.info(f"  nuScenes JSON: {len(ns_chunks)} chunks")
        elif nuscenes_dir.exists() and version_dir.exists():
            max_s = args.max_scenes if args.max_scenes > 0 else None
            ns_chunks = parse_nuscenes(
                dataroot=str(nuscenes_dir),
                version=args.nuscenes_ver,
                max_scenes=max_s,
            )
            all_chunks.extend(ns_chunks)
            logger.info(f"  nuScenes devkit [{args.nuscenes_ver}]: {len(ns_chunks)} chunks")
        else:
            logger.warning(
                "nuScenes data not found. Skipping.\n"
                "Place scene.json files under data/docs/nuscene/ or\n"
                "download full dataset to data/nuscenes/"
            )

    # -----------------------------------------------------------------------
    # Step 4: Persist to SQLite
    # -----------------------------------------------------------------------
    logger.info(f"Step 4/5 — Saving {len(all_chunks)} chunks to SQLite → {db_path}")
    if all_chunks:
        save_chunks_to_sqlite(all_chunks, db_path)
    else:
        logger.warning("No chunks to save — check your data sources above")

    # -----------------------------------------------------------------------
    # Step 5: Embed into ChromaDB
    # -----------------------------------------------------------------------
    if args.skip_embed:
        logger.info("Step 5/5 — Embedding skipped (--skip-embed flag set)")
    elif not os.getenv("OPENAI_API_KEY"):
        logger.warning(
            "Step 5/5 — Embedding skipped: OPENAI_API_KEY not set in .env"
        )
    elif all_chunks:
        logger.info(f"Step 5/5 — Embedding {len(all_chunks)} chunks into ChromaDB")
        embed_chunks(all_chunks, db_path=chroma_path)
        stats = collection_stats(db_path=chroma_path)
        logger.info(f"ChromaDB stats: {stats}")
    else:
        logger.warning("Step 5/5 — No chunks to embed")

    # -----------------------------------------------------------------------
    # Seed few-shot examples
    # -----------------------------------------------------------------------
    examples = load_few_shot_examples()
    logger.info(f"Few-shot examples ready: {len(examples)} examples")

    # -----------------------------------------------------------------------
    # Summary
    # -----------------------------------------------------------------------
    print("\n" + "=" * 55)
    print("Phase 1 Ingestion Complete")
    print("=" * 55)
    print(f"  Total chunks parsed : {len(all_chunks)}")
    print(f"  SQLite DB           : {db_path}")
    print(f"  ChromaDB            : {chroma_path}")
    print(f"  Few-shot examples   : {len(examples)}")
    print("=" * 55)

    if len(all_chunks) == 0:
        print("\nNO DATA WAS INGESTED. Add documents to data/docs/ and re-run.")
        sys.exit(1)


if __name__ == "__main__":
    main()
