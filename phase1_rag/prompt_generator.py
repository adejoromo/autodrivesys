"""
Phase 1 — Automated Scenario Prompt Generator.

Synthesises diverse natural-language scenario prompts from the traffic
law database (SQLite + ChromaDB) without any manual authoring.

Strategy:
  1. Sample rule chunks from SQLite across all ODD tag categories
  2. Combine 2-3 rules per prompt to create compound scenarios
  3. Use GPT-4o-mini to rephrase them into natural-language driving prompts
  4. Deduplicate and save to data/batch_prompts.txt

Usage:
  # Full GPT-grounded generation (recommended):
  python -m phase1_rag.prompt_generator --n 250 --output data/batch_prompts.txt

  # Free template-based generation (no API cost):
  python -m phase1_rag.prompt_generator --n 250 --no-gpt

  # From code:
  from phase1_rag.prompt_generator import generate_prompts
  prompts = generate_prompts(n=250)
"""



from __future__ import annotations
import sys as _sys, os as _os
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), ".."))

import os
import random
import sqlite3
from pathlib import Path
from typing import List, Optional

from dotenv import load_dotenv
from loguru import logger
from openai import OpenAI

load_dotenv()

# ---------------------------------------------------------------------------
# ODD tag categories — prompts are generated across all of these
# ---------------------------------------------------------------------------
ODD_TAGS = [
    "intersection",
    "red_light",
    "speed_limit",
    "pedestrian",
    "overtaking",
    "right_of_way",
    "highway",
    "school_zone",
    "adverse_weather",
    "stop_sign",
    "roundabout",
    "emergency",
    "bicycle",
    "night_driving",
    "parking",
]

_WEATHER_MODIFIERS = [
    "", "", "",                      # clear weather — higher probability
    "in light rain",
    "in heavy rain",
    "in dense fog",
    "at night",
    "in light snow",
    "at dusk",
    "in wet road conditions",
]

_ACTOR_MODIFIERS = [
    "ego vehicle", "autonomous vehicle", "self-driving car",
    "test vehicle", "ego car",
]

_ADVERSARY_TYPES = [
    "a speeding truck", "a distracted driver", "a cyclist",
    "a pedestrian", "an emergency vehicle", "a slow-moving bus",
    "a motorcycle", "a delivery van",
]

_SYSTEM_PROMPT = """\
You are a scenario engineer for autonomous driving simulation.
Generate a single, concise natural-language scenario description
(1-2 sentences) suitable as a prompt for a Scenic DSL scenario generator.

Rules:
- The scenario must involve an ego (autonomous) vehicle
- Ground the scenario in the traffic rule(s) provided
- Include specific details: actor types, weather, road type if relevant
- Do NOT use technical jargon or DSL syntax
- Output ONLY the scenario description, nothing else
"""

_openai_client: Optional[OpenAI] = None


def _get_client() -> OpenAI:
    global _openai_client
    if _openai_client is None:
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise EnvironmentError("OPENAI_API_KEY not set in .env")
        _openai_client = OpenAI(api_key=api_key)
    return _openai_client


def _sample_rules_by_tag(tag: str, db_path: Path, n: int = 2) -> List[str]:
    """Sample up to n rule texts for a given ODD tag from SQLite."""
    con = sqlite3.connect(db_path)
    cur = con.cursor()
    cur.execute(
        "SELECT rule_text FROM rules WHERE odd_tags LIKE ? ORDER BY RANDOM() LIMIT ?",
        (f'%"{tag}"%', n),
    )
    rows = cur.fetchall()
    con.close()
    return [r[0][:300] for r in rows]


def _generate_gpt_prompt(
    rules: List[str],
    tag: str,
    weather: str,
    adversary: str,
) -> Optional[str]:
    """Call GPT-4o-mini to synthesise a scenario prompt from sampled rules."""
    rules_text = "\n".join(f"- {r}" for r in rules)
    user_message = (
        f"Traffic rules to incorporate:\n{rules_text}\n\n"
        f"Scenario context:\n"
        f"- ODD category: {tag.replace('_', ' ')}\n"
        f"- Weather/time: {weather if weather else 'clear daytime'}\n"
        f"- Adversary present: {adversary}\n\n"
        "Write a 1-2 sentence scenario description for an autonomous driving test."
    )
    try:
        client = _get_client()
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            max_tokens=120,
            temperature=0.8,
            messages=[
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user",   "content": user_message},
            ],
        )
        return (response.choices[0].message.content or "").strip()
    except Exception as e:
        logger.warning(f"GPT call failed for tag '{tag}': {e}")
        return None


def _template_prompt(tag: str, weather: str, adversary: str) -> str:
    """Rule-based fallback — no API cost."""
    actor = random.choice(_ACTOR_MODIFIERS)
    templates = {
        "intersection":    f"The {actor} navigates a busy intersection {weather} while {adversary} crosses the junction.",
        "red_light":       f"The {actor} approaches a red traffic light at an urban intersection {weather} and must stop correctly.",
        "speed_limit":     f"The {actor} travels through a speed-restricted zone {weather} while {adversary} exceeds the limit ahead.",
        "pedestrian":      f"The {actor} encounters {adversary} crossing the road at a marked crosswalk {weather}.",
        "overtaking":      f"The {actor} safely overtakes {adversary} on a two-lane road {weather}.",
        "right_of_way":    f"The {actor} yields to {adversary} at an uncontrolled intersection {weather}.",
        "highway":         f"The {actor} merges onto a motorway {weather} while {adversary} approaches in the target lane.",
        "school_zone":     f"The {actor} drives through a school zone {weather} while children are crossing the road.",
        "adverse_weather": f"The {actor} reduces speed and maintains safe following distance {weather} on a rural road.",
        "stop_sign":       f"The {actor} comes to a complete stop at a stop sign {weather} before proceeding through the junction.",
        "roundabout":      f"The {actor} enters a roundabout {weather} and yields to {adversary} already circulating.",
        "emergency":       f"An emergency vehicle approaches from behind — the {actor} pulls over {weather} to allow it to pass.",
        "bicycle":         f"The {actor} follows {adversary} in a shared lane {weather} and waits for a safe overtaking opportunity.",
        "night_driving":   f"The {actor} drives on a poorly lit road at night {weather} and adjusts headlights and speed appropriately.",
        "parking":         f"The {actor} navigates around {adversary} parked in a lane {weather} on an urban street.",
    }
    return templates.get(
        tag,
        f"The {actor} encounters a complex traffic situation involving {tag.replace('_', ' ')} {weather}."
    ).strip()


def generate_prompts(
    n: int = 250,
    db_path: Optional[Path] = None,
    use_gpt: bool = True,
    seed: int = 42,
) -> List[str]:
    """
    Generate n diverse scenario prompts grounded in the traffic law database.

    Args:
        n:        Number of prompts to generate.
        db_path:  Path to SQLite rules database.
        use_gpt:  Use GPT-4o-mini for richer prompts (recommended).
                  Set False for free template-based generation.
        seed:     Random seed for reproducibility.

    Returns:
        List of n unique natural-language scenario prompts.
    """
    random.seed(seed)
    db_path = db_path or Path(os.getenv("SQLITE_DB_PATH", "./data/rules.db"))

    prompts: List[str] = []
    seen:    set       = set()
    attempts = 0
    max_attempts = n * 4

    logger.info(f"Generating {n} scenario prompts (use_gpt={use_gpt})...")

    while len(prompts) < n and attempts < max_attempts:
        attempts += 1

        tag      = random.choice(ODD_TAGS)
        weather  = random.choice(_WEATHER_MODIFIERS)
        adversary = random.choice(_ADVERSARY_TYPES)
        rules    = _sample_rules_by_tag(tag, db_path, n=2)

        if use_gpt and rules:
            prompt = _generate_gpt_prompt(rules, tag, weather, adversary)
            if not prompt:
                prompt = _template_prompt(tag, weather, adversary)
        else:
            prompt = _template_prompt(tag, weather, adversary)

        key = prompt.lower().strip()
        if key not in seen and len(prompt) > 20:
            seen.add(key)
            prompts.append(prompt)
            if len(prompts) % 50 == 0:
                logger.info(f"  Generated {len(prompts)}/{n} prompts")

    logger.success(f"Generated {len(prompts)} unique prompts in {attempts} attempts")
    return prompts


def load_or_generate_prompts(
    output_path: Path,
    n: int = 250,
    use_gpt: bool = True,
    regenerate: bool = False,
) -> List[str]:
    """
    Load prompts from file if it exists, otherwise generate and save them.
    Use regenerate=True to force regeneration even if file exists.
    """
    if output_path.exists() and not regenerate:
        prompts = [
            line.strip()
            for line in output_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        logger.info(f"Loaded {len(prompts)} prompts from {output_path}")
        if len(prompts) >= n:
            return prompts[:n]
        logger.warning(f"Only {len(prompts)} prompts in file, need {n} — regenerating")

    prompts = generate_prompts(n=n, use_gpt=use_gpt)
    save_prompts(prompts, output_path)
    return prompts


def save_prompts(prompts: List[str], output_path: Path) -> None:
    """Save prompts to a text file, one per line."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(prompts), encoding="utf-8")
    logger.info(f"Saved {len(prompts)} prompts to {output_path}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="AutoDriveSys — Automated Scenario Prompt Generator"
    )
    parser.add_argument("--n",      type=int, default=250,
                        help="Number of prompts to generate (default: 250)")
    parser.add_argument("--output", default="./data/batch_prompts.txt",
                        help="Output file path")
    parser.add_argument("--no-gpt", action="store_true",
                        help="Use rule-based templates only (no API cost)")
    parser.add_argument("--seed",   type=int, default=42,
                        help="Random seed for reproducibility")
    parser.add_argument("--regenerate", action="store_true",
                        help="Regenerate even if output file already exists")
    args = parser.parse_args()

    prompts = load_or_generate_prompts(
        output_path=Path(args.output),
        n=args.n,
        use_gpt=not args.no_gpt,
        regenerate=args.regenerate,
    )

    print(f"\nPrompts ready: {len(prompts)} → {args.output}")
    print("\nSample (first 5):")
    for p in prompts[:5]:
        print(f"  - {p}")
