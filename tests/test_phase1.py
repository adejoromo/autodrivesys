"""Tests for Phase 1: document parser and RAG retrieval."""
import pytest
from phase1_rag.document_parser import _extract_odd_tags, RuleChunk


def test_extract_odd_tags_intersection():
    text = "Vehicles must stop at a red light at the intersection."
    tags = _extract_odd_tags(text)
    assert "intersection" in tags
    assert "red_light" in tags


def test_extract_odd_tags_speed_limit():
    tags = _extract_odd_tags("The maximum speed limit is 50 km/h in urban areas.")
    assert "speed_limit" in tags


def test_rule_chunk_creation():
    chunk = RuleChunk(
        rule_id="TEST-0001",
        rule_text="Vehicles must yield to pedestrians at crosswalks.",
        odd_tags=["pedestrian"],
        source="TEST",
    )
    assert chunk.rule_id == "TEST-0001"
    assert "pedestrian" in chunk.odd_tags
