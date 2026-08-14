"""
Phase 1 — nuScenes Motion Dataset parser.
Converts nuScenes scene descriptions and annotations into RuleChunks
for the ChromaDB / SQLite stores.

Requirements:
  pip install nuscenes-devkit==1.1.11

Dataset download:
  https://www.nuscenes.org/sign-up  (free registration)
  Download v1.0-mini for development, v1.0-trainval for full pipeline.
  Place extracted files under:  data/nuscenes/

Directory structure expected:
  data/nuscenes/
  ├── v1.0-mini/          ← or v1.0-trainval
  │   ├── scene.json
  │   ├── sample.json
  │   ├── sample_annotation.json
  │   ├── map/
  │   └── ...

Usage:
  from phase1_rag.nuscenes_parser import parse_nuscenes
  chunks = parse_nuscenes(dataroot="./data/nuscenes", version="v1.0-mini")
"""



from __future__ import annotations
import sys as _sys, os as _os
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), ".."))

import json
from pathlib import Path
from typing import List, Optional

from loguru import logger

from phase1_rag.document_parser import RuleChunk, extract_odd_tags

SOURCE_PREFIX = "NUSCENES"

# nuScenes category → plain-English actor description
_CATEGORY_MAP = {
    "vehicle.car":              "car",
    "vehicle.truck":            "truck",
    "vehicle.bus.bendy":        "articulated bus",
    "vehicle.bus.rigid":        "bus",
    "vehicle.motorcycle":       "motorcycle",
    "vehicle.bicycle":          "bicycle",
    "human.pedestrian.adult":   "adult pedestrian",
    "human.pedestrian.child":   "child pedestrian",
    "vehicle.emergency.ambulance": "ambulance",
    "vehicle.emergency.police": "police vehicle",
    "movable_object.trafficcone": "traffic cone",
    "movable_object.barrier":   "road barrier",
}

# nuScenes attribute tokens that indicate behavioural state
_BEHAVIOUR_ATTRS = {
    "vehicle.moving":          "moving",
    "vehicle.stopped":         "stopped",
    "vehicle.parked":          "parked",
    "pedestrian.moving":       "moving",
    "pedestrian.standing":     "standing",
    "pedestrian.sitting_lying_down": "sitting or lying",
    "cycle.with_rider":        "ridden bicycle",
    "cycle.without_rider":     "unridden bicycle",
}


def _load_nuscenes(dataroot: str, version: str):
    """Import and initialise NuScenes — fails gracefully if devkit not installed."""
    try:
        from nuscenes.nuscenes import NuScenes  # type: ignore
        return NuScenes(version=version, dataroot=dataroot, verbose=False)
    except ImportError:
        logger.warning(
            "nuscenes-devkit not installed — falling back to direct JSON parser."
        )
        return None


def parse_nuscenes_json(json_dir: Path) -> List[RuleChunk]:
    """
    Direct JSON parser — works WITHOUT the nuscenes-devkit.
    Reads scene.json and sample_annotation.json directly.
    Use this when the data is stored as flat JSON files (e.g. data/docs/nuscene/).
    """
    scene_file = json_dir / "scene.json"
    annotation_file = json_dir / "sample_annotation.json"
    category_file = json_dir / "category.json"

    if not scene_file.exists():
        logger.warning(f"scene.json not found in {json_dir}")
        return []

    scenes = json.load(scene_file.open())

    # Build category token → name lookup
    cat_map: dict = {}
    if category_file.exists():
        for cat in json.load(category_file.open()):
            cat_map[cat["token"]] = cat["name"]

    chunks: List[RuleChunk] = []
    for idx, scene in enumerate(scenes):
        description = scene.get("description", "").strip()
        name = scene.get("name", f"scene_{idx}")
        nbr_samples = scene.get("nbr_samples", 0)

        if not description:
            continue

        text = (
            f"Scene '{name}': {description} "
            f"Duration: {nbr_samples} samples (~{nbr_samples * 0.5:.1f}s)."
        )
        chunks.append(RuleChunk(
            rule_id=f"{SOURCE_PREFIX}-{idx:05d}",
            rule_text=text,
            odd_tags=extract_odd_tags(text),
            source=SOURCE_PREFIX,
        ))

    logger.info(f"nuScenes JSON: parsed {len(chunks)} scene chunks from {json_dir}")
    return chunks


def _describe_sample(nusc, sample_token: str) -> str:
    """
    Build a natural-language description of one 0.5 s sample frame.
    Lists all annotated actors and their behavioural states.
    """
    sample = nusc.get("sample", sample_token)
    annotations = [
        nusc.get("sample_annotation", tok)
        for tok in sample["anns"]
    ]

    actor_phrases: List[str] = []
    for ann in annotations:
        category = ann["category_name"]
        actor = _CATEGORY_MAP.get(category, category.split(".")[-1])

        attrs = [
            _BEHAVIOUR_ATTRS.get(a, "")
            for a in ann.get("attribute_tokens", [])
        ]
        attrs = [a for a in attrs if a]
        state = f" ({', '.join(attrs)})" if attrs else ""
        actor_phrases.append(f"{actor}{state}")

    if not actor_phrases:
        return ""

    return "Scene contains: " + ", ".join(actor_phrases) + "."


def _build_scene_chunk(nusc, scene: dict, chunk_idx: int) -> Optional[RuleChunk]:
    """
    Build one RuleChunk per nuScenes scene.
    Combines: scene description + actor summary from first & last sample.
    """
    description = scene.get("description", "").strip()
    nbr_samples  = scene.get("nbr_samples", 0)
    scene_token  = scene["token"]
    scene_name   = scene.get("name", scene_token[:8])

    # Sample descriptions from first and last frame
    first_token = scene["first_sample_token"]
    last_token  = scene["last_sample_token"]

    first_desc = _describe_sample(nusc, first_token)
    last_desc  = _describe_sample(nusc, last_token)

    parts = []
    if description:
        parts.append(f"Scene '{scene_name}': {description}")
    if first_desc:
        parts.append(f"Start of scene — {first_desc}")
    if last_desc:
        parts.append(f"End of scene — {last_desc}")
    parts.append(f"Duration: {nbr_samples} samples (~{nbr_samples * 0.5:.1f}s).")

    text = " ".join(parts)
    if not text.strip():
        return None

    return RuleChunk(
        rule_id=f"{SOURCE_PREFIX}-{chunk_idx:05d}",
        rule_text=text,
        odd_tags=extract_odd_tags(text),
        source=SOURCE_PREFIX,
    )


def parse_nuscenes(
    dataroot: str = "./data/nuscenes",
    version:  str = "v1.0-mini",
    max_scenes: Optional[int] = None,
) -> List[RuleChunk]:
    """
    Parse nuScenes scenes into RuleChunks.

    Args:
        dataroot:   Path to the nuScenes dataset root directory.
        version:    Dataset version — 'v1.0-mini' or 'v1.0-trainval'.
        max_scenes: Cap the number of scenes processed (useful for testing).

    Returns:
        List of RuleChunk objects ready for ChromaDB and SQLite ingestion.
    """
    nusc = _load_nuscenes(dataroot, version)
    if nusc is None:
        return []

    scenes = nusc.scene
    if max_scenes:
        scenes = scenes[:max_scenes]

    chunks: List[RuleChunk] = []
    for idx, scene in enumerate(scenes):
        chunk = _build_scene_chunk(nusc, scene, idx)
        if chunk:
            chunks.append(chunk)

    logger.info(
        f"nuScenes [{version}]: parsed {len(chunks)} scene chunks "
        f"from {len(scenes)} scenes"
    )
    return chunks


if __name__ == "__main__":
    import sys
    dataroot = sys.argv[1] if len(sys.argv) > 1 else "./data/nuscenes"
    version  = sys.argv[2] if len(sys.argv) > 2 else "v1.0-mini"

    chunks = parse_nuscenes(dataroot=dataroot, version=version)
    print(f"Total chunks: {len(chunks)}")
    for c in chunks[:5]:
        print(f"  [{c.rule_id}] tags={c.odd_tags} | {c.rule_text[:100]}")
