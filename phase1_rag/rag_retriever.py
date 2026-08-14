"""
Phase 1 — Week 2
RAG retrieval entry point.
Embeds the user prompt, retrieves top-k relevant traffic laws from ChromaDB,
and formats the full Context Block injected into the Phase 2 mega-prompt.
"""



from __future__ import annotations
import sys as _sys, os as _os
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), ".."))

from pathlib import Path
from typing import List, Optional

from loguru import logger

from phase1_rag.embedder import retrieve_top_k
from phase1_rag.few_shot_builder import load_few_shot_examples, format_few_shot_block

_FEW_SHOT_EXAMPLES: Optional[List[dict]] = None


def _get_examples() -> List[dict]:
    """Lazy-load few-shot examples once."""
    global _FEW_SHOT_EXAMPLES
    if _FEW_SHOT_EXAMPLES is None:
        _FEW_SHOT_EXAMPLES = load_few_shot_examples()
    return _FEW_SHOT_EXAMPLES


def build_context_block(
    prompt: str,
    k: int = 5,
    odd_tag_filter: Optional[str] = None,
    include_few_shot: bool = True,
) -> str:
    """
    Build the full context block for a given user prompt.

    Steps:
      1. Embed the prompt via OpenAI text-embedding-3-small
      2. Retrieve top-k relevant rule chunks from ChromaDB
      3. Optionally filter by ODD tag
      4. Append curated few-shot Scenic examples
      5. Return formatted context string

    Args:
        prompt:          User's natural language scenario description.
        k:               Number of rule chunks to retrieve.
        odd_tag_filter:  Optional ODD tag to narrow the search scope.
        include_few_shot: Whether to append few-shot examples.

    Returns:
        Formatted multi-section string ready for injection into the mega-prompt.
    """
    retrieved = retrieve_top_k(prompt, k=k, odd_tag_filter=odd_tag_filter)

    sections: List[str] = []

    # --- Section 1: Retrieved traffic laws ---
    sections.append("=== RELEVANT TRAFFIC LAWS ===")
    if not retrieved:
        sections.append(
            "[WARNING: No rules retrieved — ChromaDB may be empty. "
            "Run ingest.py to populate it.]"
        )
    else:
        for chunk in retrieved:
            tag_str = chunk["odd_tags"] or "none"
            src_str = chunk["source"]
            sections.append(
                f"\n[{chunk['rule_id']}] source={src_str} | tags={tag_str}"
            )
            sections.append(chunk["rule_text"])

    # --- Section 2: Few-shot Scenic examples ---
    if include_few_shot:
        examples = _get_examples()
        if examples:
            sections.append("\n=== FEW-SHOT SCENIC EXAMPLES ===")
            sections.append(format_few_shot_block(examples))

    context_block = "\n".join(sections)
    logger.debug(
        f"Context block: {len(context_block)} chars | "
        f"{len(retrieved)} rules | "
        f"{len(_get_examples()) if include_few_shot else 0} examples"
    )
    return context_block


if __name__ == "__main__":
    import sys
    prompt = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else \
        "A car runs a red light at a busy urban intersection during rain"
    block = build_context_block(prompt)
    print(block)
