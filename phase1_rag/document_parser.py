"""
Phase 1 — Week 1
Parse regulatory documents (Vienna Convention, MUTCD) into structured chunks.
Each chunk: (rule_id, rule_text, odd_tags)
"""

from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import List

from loguru import logger


@dataclass
class RuleChunk:
    rule_id: str          # e.g. "MUTCD-R1.1", "VIENNA-ART23"
    rule_text: str        # The raw regulation text
    odd_tags: List[str]   # Operational Design Domain tags, e.g. ["intersection", "red_light"]
    source: str           # Document source identifier


def parse_plain_text(filepath: Path, source_prefix: str) -> List[RuleChunk]:
    """
    Minimal parser for plain-text regulatory documents.
    Splits on double newlines and assigns sequential rule IDs.

    TODO (Week 1): Replace with a proper PDF/HTML parser once documents
    are sourced (e.g. using pdfminer or BeautifulSoup).
    """
    text = filepath.read_text(encoding="utf-8")
    raw_chunks = [c.strip() for c in re.split(r"\n{2,}", text) if c.strip()]

    chunks: List[RuleChunk] = []
    for idx, chunk_text in enumerate(raw_chunks):
        rule_id = f"{source_prefix}-{idx + 1:04d}"
        odd_tags = _extract_odd_tags(chunk_text)
        chunks.append(
            RuleChunk(
                rule_id=rule_id,
                rule_text=chunk_text,
                odd_tags=odd_tags,
                source=source_prefix,
            )
        )

    logger.info(f"Parsed {len(chunks)} chunks from {filepath.name}")
    return chunks


def _extract_odd_tags(text: str) -> List[str]:
    """
    Keyword-based ODD tag extractor.
    TODO (Week 1): Extend with a proper NLP tagger or taxonomy lookup.
    """
    tag_keywords = {
        "intersection": ["intersection", "crossroad", "junction"],
        "red_light": ["red light", "stop signal", "traffic signal"],
        "speed_limit": ["speed limit", "maximum speed", "mph", "km/h"],
        "pedestrian": ["pedestrian", "crosswalk", "zebra crossing"],
        "overtaking": ["overtaking", "passing", "lane change"],
        "right_of_way": ["right of way", "yield", "priority"],
        "highway": ["highway", "motorway", "freeway", "expressway"],
        "school_zone": ["school zone", "school area", "children"],
        "adverse_weather": ["rain", "fog", "snow", "ice", "visibility"],
    }
    text_lower = text.lower()
    return [
        tag
        for tag, keywords in tag_keywords.items()
        if any(kw in text_lower for kw in keywords)
    ]


def save_chunks_to_sqlite(chunks: List[RuleChunk], db_path: Path) -> None:
    """Persist parsed chunks to SQLite for rule-based validation in Phase 3."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(db_path)
    cur = con.cursor()
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS rules (
            rule_id   TEXT PRIMARY KEY,
            rule_text TEXT NOT NULL,
            odd_tags  TEXT NOT NULL,
            source    TEXT NOT NULL
        )
        """
    )
    for chunk in chunks:
        cur.execute(
            "INSERT OR REPLACE INTO rules VALUES (?, ?, ?, ?)",
            (chunk.rule_id, chunk.rule_text, json.dumps(chunk.odd_tags), chunk.source),
        )
    con.commit()
    con.close()
    logger.info(f"Saved {len(chunks)} rules to {db_path}")


def load_chunks_from_sqlite(db_path: Path) -> List[RuleChunk]:
    """Reload chunks from SQLite."""
    con = sqlite3.connect(db_path)
    cur = con.cursor()
    cur.execute("SELECT rule_id, rule_text, odd_tags, source FROM rules")
    rows = cur.fetchall()
    con.close()
    return [
        RuleChunk(
            rule_id=r[0],
            rule_text=r[1],
            odd_tags=json.loads(r[2]),
            source=r[3],
        )
        for r in rows
    ]


if __name__ == "__main__":
    # Quick smoke test — place sample .txt files under data/docs/
    import os
    from dotenv import load_dotenv
    from phase1_rag.openscenario_parser import parse_all_xosc

    load_dotenv()
    db_path = Path(os.getenv("SQLITE_DB_PATH", "./data/rules.db"))
    docs_dir = Path("./data/docs")

    all_chunks: List[RuleChunk] = []

    # Parse plain text docs (Vienna, MUTCD)
    for doc_file in docs_dir.glob("*.txt"):
        prefix = doc_file.stem.upper().replace(" ", "_")
        all_chunks.extend(parse_plain_text(doc_file, prefix))

    # Parse OpenSCENARIO .xosc files
    xosc_dir = docs_dir / "openscenario"
    if xosc_dir.exists():
        all_chunks.extend(parse_all_xosc(xosc_dir))

    save_chunks_to_sqlite(all_chunks, db_path)
    print(f"Total chunks stored: {len(all_chunks)}")
