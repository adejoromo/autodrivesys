"""Tests for Phase 2: prompt builder and schema validation."""
import pytest
from pydantic import ValidationError
from phase2_generator.schemas import ScenicResponse
from phase2_generator.prompt_builder import build_mega_prompt, build_retry_prompt


def test_scenic_response_valid():
    r = ScenicResponse(scenic_code="ego = Car\nbehavior FollowLane: pass")
    assert "ego" in r.scenic_code


def test_scenic_response_empty_raises():
    with pytest.raises(ValidationError):
        ScenicResponse(scenic_code="   ")


def test_scenic_response_no_keyword_raises():
    with pytest.raises(ValidationError):
        ScenicResponse(scenic_code="x = 1 + 2")


def test_mega_prompt_contains_prompt():
    prompt = "A car runs a red light"
    ctx = "=== RELEVANT TRAFFIC LAWS ===\n[MUTCD-001] Stop at red."
    result = build_mega_prompt(prompt, ctx)
    assert prompt in result
    assert "MUTCD-001" in result


def test_retry_prompt_contains_error():
    result = build_retry_prompt("prompt", "context", "SyntaxError at line 3", attempt=1)
    assert "SyntaxError at line 3" in result
    assert "Attempt 1" in result
