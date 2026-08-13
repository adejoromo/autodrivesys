"""Tests for Phase 1: document parser, few-shot builder, ODD tags."""
import json
import tempfile
from pathlib import Path

import pytest

from phase1_rag.document_parser import (
    RuleChunk,
    extract_odd_tags,
    parse_plain_text,
    save_chunks_to_sqlite,
    load_chunks_from_sqlite,
    query_rules_by_tag,
    _sliding_chunks,
)
from phase1_rag.few_shot_builder import (
    load_few_shot_examples,
    format_few_shot_block,
    _CURATED_EXAMPLES,
)


# ---------------------------------------------------------------------------
# ODD tag extraction
# ---------------------------------------------------------------------------

def test_extract_odd_tags_intersection():
    tags = extract_odd_tags("Vehicles must stop at a red light at the intersection.")
    assert "intersection" in tags
    assert "red_light" in tags


def test_extract_odd_tags_speed_limit():
    tags = extract_odd_tags("The maximum speed limit is 50 km/h in urban areas.")
    assert "speed_limit" in tags


def test_extract_odd_tags_pedestrian():
    tags = extract_odd_tags("Drivers must yield to pedestrians at every crosswalk.")
    assert "pedestrian" in tags
    assert "right_of_way" in tags


def test_extract_odd_tags_adverse_weather():
    tags = extract_odd_tags("Reduced speed is required in rain, fog, or snow.")
    assert "adverse_weather" in tags


def test_extract_odd_tags_empty():
    tags = extract_odd_tags("The administrative committee met on Tuesday.")
    assert tags == []


# ---------------------------------------------------------------------------
# Sliding-window chunker
# ---------------------------------------------------------------------------

def test_sliding_chunks_basic():
    text = "A" * 500
    chunks = _sliding_chunks(text, size=200, overlap=40)
    assert len(chunks) > 1
    # All chunks should be non-empty
    assert all(c for c in chunks)


def test_sliding_chunks_short_text():
    text = "Short text."
    chunks = _sliding_chunks(text, size=200, overlap=40)
    assert len(chunks) == 1
    assert chunks[0] == "Short text."


def test_sliding_chunks_overlap():
    text = "word " * 200   # 1000 chars
    chunks = _sliding_chunks(text, size=100, overlap=20)
    # With overlap, adjacent chunks should share content
    assert len(chunks) > 1


# ---------------------------------------------------------------------------
# Plain-text parser
# ---------------------------------------------------------------------------

def test_parse_plain_text():
    with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
        f.write(
            "Vehicles must stop at a red traffic light at intersections.\n\n"
            "The speed limit on motorways is 120 km/h unless otherwise indicated.\n\n"
            "Pedestrians have right of way at marked crosswalks.\n"
        )
        tmp = Path(f.name)

    chunks = parse_plain_text(tmp, "TEST_DOC")
    assert len(chunks) >= 1
    assert all(c.source == "TEST_DOC" for c in chunks)
    assert all(c.rule_id.startswith("TEST_DOC-") for c in chunks)
    tmp.unlink()


def test_parse_plain_text_odd_tags_assigned():
    with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
        f.write("Drivers must yield to pedestrians at every crosswalk and intersection.")
        tmp = Path(f.name)

    chunks = parse_plain_text(tmp, "TEST")
    assert any("pedestrian" in c.odd_tags for c in chunks)
    tmp.unlink()


# ---------------------------------------------------------------------------
# SQLite persistence
# ---------------------------------------------------------------------------

def test_sqlite_round_trip():
    chunks = [
        RuleChunk(
            rule_id="T-0001",
            rule_text="Test rule about red lights at intersections.",
            odd_tags=["red_light", "intersection"],
            source="TEST",
        ),
        RuleChunk(
            rule_id="T-0002",
            rule_text="Speed limit on highway is 55 mph.",
            odd_tags=["speed_limit", "highway"],
            source="TEST",
        ),
    ]
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        db = Path(f.name)

    save_chunks_to_sqlite(chunks, db)
    loaded = load_chunks_from_sqlite(db)

    assert len(loaded) == 2
    ids = {c.rule_id for c in loaded}
    assert "T-0001" in ids
    assert "T-0002" in ids
    db.unlink()


def test_sqlite_query_by_tag():
    chunks = [
        RuleChunk("T-0001", "Red light rule", ["red_light"], "TEST"),
        RuleChunk("T-0002", "Speed limit rule", ["speed_limit"], "TEST"),
    ]
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        db = Path(f.name)

    save_chunks_to_sqlite(chunks, db)
    results = query_rules_by_tag("red_light", db)

    assert len(results) == 1
    assert results[0].rule_id == "T-0001"
    db.unlink()


def test_sqlite_upsert_no_duplicate():
    chunk = RuleChunk("T-0001", "Original text", ["red_light"], "TEST")
    updated = RuleChunk("T-0001", "Updated text", ["red_light", "intersection"], "TEST")

    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        db = Path(f.name)

    save_chunks_to_sqlite([chunk], db)
    save_chunks_to_sqlite([updated], db)   # should upsert, not duplicate
    loaded = load_chunks_from_sqlite(db)

    assert len(loaded) == 1
    assert loaded[0].rule_text == "Updated text"
    db.unlink()


# ---------------------------------------------------------------------------
# Few-shot builder
# ---------------------------------------------------------------------------

def test_curated_examples_not_empty():
    assert len(_CURATED_EXAMPLES) >= 10


def test_curated_examples_have_scenic_keywords():
    keywords = ["ego", "Car", "behavior", "param", "Pedestrian"]
    for ex in _CURATED_EXAMPLES:
        code = ex.get("scenic_code", "")
        assert any(kw in code for kw in keywords), \
            f"Example missing Scenic keyword: {ex['nl_prompt']}"


def test_load_few_shot_from_temp_file():
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".json", delete=False
    ) as f:
        json.dump(_CURATED_EXAMPLES[:3], f)
        tmp = Path(f.name)

    examples = load_few_shot_examples(tmp)
    assert len(examples) == 3
    tmp.unlink()


def test_format_few_shot_block():
    examples = _CURATED_EXAMPLES[:2]
    block = format_few_shot_block(examples)
    assert "Example 1" in block
    assert "Example 2" in block
    assert _CURATED_EXAMPLES[0]["nl_prompt"] in block


def test_load_few_shot_seeds_empty_file():
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".json", delete=False
    ) as f:
        f.write("")   # empty file
        tmp = Path(f.name)

    examples = load_few_shot_examples(tmp)
    assert len(examples) >= 10   # should seed from _CURATED_EXAMPLES
    tmp.unlink()
