"""
Phase 2 — Week 3
Pydantic schemas for strict API output validation.
Forces Claude to return only the scenic_code string.
"""

from __future__ import annotations

from pydantic import BaseModel, field_validator


class ScenicResponse(BaseModel):
    scenic_code: str

    @field_validator("scenic_code")
    @classmethod
    def must_not_be_empty(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("scenic_code must not be empty")
        return v

    @field_validator("scenic_code")
    @classmethod
    def must_contain_scenic_keyword(cls, v: str) -> str:
        """
        Basic sanity check: valid Scenic files typically contain
        at least one of these keywords.
        TODO (Week 3): Tighten this once few-shot examples are in place.
        """
        keywords = ["ego", "Car", "Pedestrian", "behavior", "scenario", "param"]
        if not any(kw in v for kw in keywords):
            raise ValueError(
                f"scenic_code does not look like a Scenic scenario — "
                f"missing one of: {keywords}"
            )
        return v
