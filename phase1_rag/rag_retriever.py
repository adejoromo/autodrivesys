"""
Phase 1 — Week 2
RAG retrieval entry point.
Takes a user prompt, retrieves top-k rules, formats the Context Block
that will be injected into the Phase 2 mega-prompt.
"""

from __future__ import annotations

from typing import List

from loguru import logger

from phase1_rag.embedder import retrieve_top_k

# TODO (Week 2): Load and store few-shot examples here
FEW_SHOT_EXAMPLES: List[dict] = [
    # Structure: {"nl_prompt": "...", "scenic_code": "..."}
    # Add 10-15 curated examples
]


def build_context_block(prompt: str, k: int = 5) -> str:
    """
    Retrieve the top-k relevant traffic laws and format them as a
    structured context block for injection into the LLM prompt.
    """
    retrieved = retrieve_top_k(prompt, k=k)

    lines = ["=== RELEVANT TRAFFIC LAWS ==="]
    for chunk in retrieved:
        lines.append(f"\n[{chunk['rule_id']}] (tags: {chunk['odd_tags']})")
        lines.append(chunk["rule_text"])

    if FEW_SHOT_EXAMPLES:
        lines.append("\n=== FEW-SHOT SCENIC EXAMPLES ===")
        for ex in FEW_SHOT_EXAMPLES:
            lines.append(f"\n# Prompt: {ex['nl_prompt']}")
            lines.append(ex["scenic_code"])

    context_block = "\n".join(lines)
    logger.debug(f"Context block built: {len(context_block)} chars, {len(retrieved)} rules")
    return context_block


if __name__ == "__main__":
    prompt = "A car runs a red light at a busy urban intersection during rain"
    block = build_context_block(prompt)
    print(block)
