"""
Phase 2 — Week 3
Pydantic schemas for strict Claude API output validation.
"""

from __future__ import annotations

from pydantic import BaseModel, field_validator

# Scenic 2.x keywords — at least one must appear in valid output
_SCENIC_KEYWORDS = [
    "ego", "Car", "Pedestrian", "Bicycle", "Truck",
    "behavior", "scenario", "param", "model", "take",
    "FollowLaneAction", "SetBrakeAction",
]

# Keywords that indicate Claude returned prose instead of code
_PROSE_INDICATORS = [
    "I cannot", "I'm sorry", "I apologize", "As an AI",
    "Here is", "Here's", "certainly", "Sure,",
]


class ScenicResponse(BaseModel):
    scenic_code: str

    @field_validator("scenic_code")
    @classmethod
    def strip_whitespace(cls, v: str) -> str:
        return v.strip()

    @field_validator("scenic_code")
    @classmethod
    def must_not_be_empty(cls, v: str) -> str:
        if not v:
            raise ValueError("scenic_code is empty")
        return v

    @field_validator("scenic_code")
    @classmethod
    def must_not_be_prose(cls, v: str) -> str:
        """Reject responses where Claude returned an explanation instead of code."""
        for indicator in _PROSE_INDICATORS:
            if indicator.lower() in v.lower():
                raise ValueError(
                    f"scenic_code looks like prose, not Scenic code "
                    f"(found '{indicator}'). Claude did not follow the JSON format."
                )
        return v

    @field_validator("scenic_code")
    @classmethod
    def must_contain_scenic_keyword(cls, v: str) -> str:
        """Require at least one Scenic 2.x keyword in the output."""
        if not any(kw in v for kw in _SCENIC_KEYWORDS):
            raise ValueError(
                f"scenic_code does not contain any Scenic 2.x keywords. "
                f"Expected one of: {_SCENIC_KEYWORDS[:6]}..."
            )
        return v

    @field_validator("scenic_code")
    @classmethod
    def must_have_ego(cls, v: str) -> str:
        """Every valid Scenic scenario must define an ego agent."""
        if "ego" not in v:
            raise ValueError(
                "scenic_code must define an 'ego' agent. "
                "Add: ego = Car with behavior <BehaviorName>()"
            )
        return v
