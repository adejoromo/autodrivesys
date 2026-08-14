"""
Phase 1 — Week 1
Parse regulatory documents (Vienna Convention, MUTCD) into structured chunks.
Each chunk: (rule_id, rule_text, odd_tags)

Supports:
  - Plain text (.txt) converted from PDF via pdftotext
  - Sliding window chunking with configurable size and overlap
  - ODD tag extraction via keyword taxonomy
  - SQLite persistence for Phase 3 rules validation
"""



from __future__ import annotations
import sys as _sys, os as _os
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), ".."))

import json
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import List

from loguru import logger


# ---------------------------------------------------------------------------
# Chunking configuration
# ---------------------------------------------------------------------------
CHUNK_SIZE    = 400   # target characters per chunk
CHUNK_OVERLAP = 80    # overlap between consecutive chunks to preserve context


@dataclass
class RuleChunk:
    rule_id:   str         # e.g. "MUTCD_PART4-0042", "VIENNA_CONVENTION-0017"
    rule_text: str         # the regulation text
    odd_tags:  List[str]   # ODD tags e.g. ["intersection", "red_light"]
    source:    str         # document source prefix


# ---------------------------------------------------------------------------
# ODD Tag taxonomy
# ---------------------------------------------------------------------------
_TAG_KEYWORDS = {
    "intersection":    ["intersection", "crossroad", "junction", "cross-road"],
    "red_light":       ["red light", "red signal", "stop signal", "traffic signal",
                        "traffic light", "red phase"],
    "speed_limit":     ["speed limit", "maximum speed", "speed restriction",
                        "mph", "km/h", "kph"],
    "pedestrian":      ["pedestrian", "crosswalk", "zebra crossing", "footpath",
                        "crossing guard"],
    "overtaking":      ["overtaking", "passing", "lane change", "lane changing",
                        "pass a vehicle"],
    "right_of_way":    ["right of way", "right-of-way", "yield", "give way",
                        "priority road"],
    "highway":         ["highway", "motorway", "freeway", "expressway",
                        "dual carriageway"],
    "school_zone":     ["school zone", "school area", "children crossing",
                        "school crossing"],
    "adverse_weather": ["rain", "fog", "snow", "ice", "slippery",
                        "reduced visibility", "low visibility"],
    "stop_sign":       ["stop sign", "mandatory stop", "full stop"],
    "roundabout":      ["roundabout", "traffic circle", "rotary"],
    "parking":         ["parking", "no parking", "standing", "stopping"],
    "overtaking_ban":  ["no overtaking", "overtaking prohibited", "passing prohibited"],
    "emergency":       ["emergency vehicle", "ambulance", "fire truck",
                        "police vehicle", "blue light"],
    "bicycle":         ["bicycle", "cyclist", "cycle lane", "bike lane"],
    "night_driving":   ["night", "darkness", "dusk", "dawn", "headlight",
                        "low beam", "high beam"],
}


def extract_odd_tags(text: str) -> List[str]:
    """Return all ODD tags whose keywords appear in the text."""
    text_lower = text.lower()
    return [
        tag
        for tag, keywords in _TAG_KEYWORDS.items()
        if any(kw in text_lower for kw in keywords)
    ]

# keep private alias for backward-compat with openscenario_parser.py
_extract_odd_tags = extract_odd_tags


# ---------------------------------------------------------------------------
# Sliding-window chunker
# ---------------------------------------------------------------------------
def _sliding_chunks(text: str, size: int = CHUNK_SIZE,
                    overlap: int = CHUNK_OVERLAP) -> List[str]:
    """
    Split text into overlapping character-level windows.
    Tries to break at sentence boundaries ('. ') within ±50 chars of the
    target boundary to avoid splitting mid-sentence.
    """
    chunks: List[str] = []
    start = 0
    length = len(text)

    while start < length:
        end = min(start + size, length)

        # Try to snap to a sentence boundary near `end`
        if end < length:
            snap = text.rfind(". ", start, end + 50)
            if snap != -1 and snap > start + size // 2:
                end = snap + 1  # include the period

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        start = end - overlap if end < length else length

    return chunks


# ---------------------------------------------------------------------------
# Plain-text document parser
# ---------------------------------------------------------------------------
def parse_plain_text(filepath: Path, source_prefix: str) -> List[RuleChunk]:
    """
    Parse a plain-text or markdown regulatory document into RuleChunks.
    Uses sliding-window chunking rather than splitting on blank lines,
    which produces more uniform and context-rich chunks.
    """
    raw = filepath.read_text(encoding="utf-8", errors="replace")

    # Strip markdown headings and formatting if .md file
    if filepath.suffix.lower() == ".md":
        raw = re.sub(r"^#{1,6}\s+", "", raw, flags=re.MULTILINE)  # headings
        raw = re.sub(r"\*{1,2}(.+?)\*{1,2}", r"\1", raw)           # bold/italic
        raw = re.sub(r"`(.+?)`", r"\1", raw)                        # inline code
        raw = re.sub(r"^\s*[-*+]\s+", "", raw, flags=re.MULTILINE)  # list bullets

    # Normalise whitespace
    raw = re.sub(r"\r\n", "\n", raw)
    raw = re.sub(r"\n{3,}", "\n\n", raw)
    raw = re.sub(r"[ \t]{2,}", " ", raw)

    # Remove page headers/footers — lines that are just digits or short caps
    raw = re.sub(r"(?m)^\s*\d+\s*$", "", raw)
    raw = re.sub(r"(?m)^[A-Z\s\-]{1,60}$\n", "", raw)

    text = raw.strip()
    raw_windows = _sliding_chunks(text)

    chunks: List[RuleChunk] = []
    for idx, chunk_text in enumerate(raw_windows):
        if len(chunk_text) < 30:   # skip degenerate tiny chunks
            continue
        chunks.append(RuleChunk(
            rule_id=f"{source_prefix}-{idx + 1:04d}",
            rule_text=chunk_text,
            odd_tags=extract_odd_tags(chunk_text),
            source=source_prefix,
        ))

    logger.info(f"Parsed {len(chunks)} chunks from {filepath.name}")
    return chunks


# ---------------------------------------------------------------------------
# SQLite persistence
# ---------------------------------------------------------------------------
def save_chunks_to_sqlite(chunks: List[RuleChunk], db_path: Path) -> None:
    """Persist chunks to SQLite. Used by Phase 3 Layer C rules validator."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(db_path)
    cur = con.cursor()
    cur.executescript("""
        CREATE TABLE IF NOT EXISTS rules (
            rule_id   TEXT PRIMARY KEY,
            rule_text TEXT NOT NULL,
            odd_tags  TEXT NOT NULL,
            source    TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_source  ON rules(source);
        CREATE INDEX IF NOT EXISTS idx_odd_tags ON rules(odd_tags);
    """)
    cur.executemany(
        "INSERT OR REPLACE INTO rules VALUES (?, ?, ?, ?)",
        [
            (c.rule_id, c.rule_text, json.dumps(c.odd_tags), c.source)
            for c in chunks
        ],
    )
    con.commit()
    con.close()
    logger.info(f"Saved {len(chunks)} rules to {db_path}")


def load_chunks_from_sqlite(db_path: Path) -> List[RuleChunk]:
    """Load all chunks from SQLite."""
    con = sqlite3.connect(db_path)
    cur = con.cursor()
    cur.execute("SELECT rule_id, rule_text, odd_tags, source FROM rules")
    rows = cur.fetchall()
    con.close()
    return [
        RuleChunk(rule_id=r[0], rule_text=r[1],
                  odd_tags=json.loads(r[2]), source=r[3])
        for r in rows
    ]


def query_rules_by_tag(tag: str, db_path: Path) -> List[RuleChunk]:
    """Fetch all rules whose odd_tags JSON contains the given tag."""
    con = sqlite3.connect(db_path)
    cur = con.cursor()
    cur.execute(
        "SELECT rule_id, rule_text, odd_tags, source FROM rules "
        "WHERE odd_tags LIKE ?",
        (f'%"{tag}"%',),
    )
    rows = cur.fetchall()
    con.close()
    return [
        RuleChunk(rule_id=r[0], rule_text=r[1],
                  odd_tags=json.loads(r[2]), source=r[3])
        for r in rows
    ]


if __name__ == "__main__":
    """
    Parse all regulatory documents and save to SQLite.
    Usage: python -m phase1_rag.document_parser
    """
    import os
    from dotenv import load_dotenv
    from phase1_rag.openscenario_parser import parse_all_xosc

    load_dotenv()
    db_path  = Path(os.getenv("SQLITE_DB_PATH", "./data/rules.db"))
    docs_dir = Path("./data/docs")

    all_chunks: list = []

    # Plain text docs
    for doc_file in sorted(docs_dir.glob("*.txt")) + sorted(docs_dir.glob("*.md")):
        prefix = doc_file.stem.upper().replace(" ", "_").replace("-", "_")
        chunks = parse_plain_text(doc_file, prefix)
        all_chunks.extend(chunks)
        print(f"  {doc_file.name}: {len(chunks)} chunks")

    # OpenSCENARIO
    xosc_dir = docs_dir / "openscenario"
    if xosc_dir.exists():
        xosc_chunks = parse_all_xosc(xosc_dir)
        all_chunks.extend(xosc_chunks)
        print(f"  OpenSCENARIO: {len(xosc_chunks)} chunks")

    save_chunks_to_sqlite(all_chunks, db_path)
    print(f"\nTotal: {len(all_chunks)} chunks → {db_path}")

    # Quick tag summary
    from collections import Counter
    tag_counts: Counter = Counter()
    for c in all_chunks:
        for t in c.odd_tags:
            tag_counts[t] += 1
    print("\nTop ODD tags:")
    for tag, count in tag_counts.most_common(10):
        print(f"  {tag}: {count}")
