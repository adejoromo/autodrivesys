"""
Phase 1 — OpenSCENARIO XML parser.
Reads .xosc files and extracts rule chunks for the ChromaDB/SQLite stores.

Download example .xosc files from:
  https://github.com/asam-ev/OpenSCENARIO-API/tree/master/examples
  https://github.com/carla-simulator/scenario_runner/tree/master/srunner/examples

Place them under data/docs/openscenario/

Install dependency:
  pip install scenariogeneration==2.9.0
"""



from __future__ import annotations
import sys as _sys, os as _os
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), ".."))

import xml.etree.ElementTree as ET
from pathlib import Path
from typing import List

from loguru import logger

from phase1_rag.document_parser import RuleChunk, _extract_odd_tags


def parse_xosc_file(filepath: Path) -> List[RuleChunk]:
    """
    Parse a single OpenSCENARIO .xosc XML file into RuleChunks.
    Extracts: scenario description, maneuver actions, conditions, and entities.
    Each meaningful XML element becomes one chunk.
    """
    chunks: List[RuleChunk] = []
    source_prefix = "OPENSCENARIO_" + filepath.stem.upper().replace("-", "_")

    try:
        tree = ET.parse(filepath)
        root = tree.getroot()
    except ET.ParseError as e:
        logger.error(f"Failed to parse {filepath.name}: {e}")
        return chunks

    idx = 0

    # Extract file-level description
    file_header = root.find(".//FileHeader")
    if file_header is not None:
        desc = file_header.get("description", "").strip()
        if desc:
            chunks.append(RuleChunk(
                rule_id=f"{source_prefix}-{idx:04d}",
                rule_text=f"Scenario description: {desc}",
                odd_tags=_extract_odd_tags(desc),
                source=source_prefix,
            ))
            idx += 1

    # Extract all Act/ManeuverGroup/Maneuver/Event descriptions
    for event in root.iter("Event"):
        name = event.get("name", "")
        text = f"Traffic event: {name}"

        # Pull action details
        for action in event.iter("Action"):
            for child in action:
                text += f" | {child.tag}: {dict(child.attrib)}"

        # Pull trigger/condition details
        for condition in event.iter("Condition"):
            cname = condition.get("name", "")
            text += f" | Condition: {cname} {dict(condition.attrib)}"

        if text.strip():
            chunks.append(RuleChunk(
                rule_id=f"{source_prefix}-{idx:04d}",
                rule_text=text[:800],   # cap chunk size
                odd_tags=_extract_odd_tags(text),
                source=source_prefix,
            ))
            idx += 1

    # Extract EntityCondition blocks (speed, TTC, distance constraints)
    for ec in root.iter("EntityCondition"):
        for child in ec:
            text = f"Entity constraint — {child.tag}: {dict(child.attrib)}"
            chunks.append(RuleChunk(
                rule_id=f"{source_prefix}-{idx:04d}",
                rule_text=text,
                odd_tags=_extract_odd_tags(text),
                source=source_prefix,
            ))
            idx += 1

    logger.info(f"Parsed {len(chunks)} chunks from {filepath.name}")
    return chunks


def parse_all_xosc(directory: Path) -> List[RuleChunk]:
    """Parse all .xosc files in a directory."""
    all_chunks: List[RuleChunk] = []
    xosc_files = list(directory.glob("**/*.xosc"))

    if not xosc_files:
        logger.warning(f"No .xosc files found in {directory}")
        return all_chunks

    for filepath in xosc_files:
        all_chunks.extend(parse_xosc_file(filepath))

    logger.info(f"Total OpenSCENARIO chunks: {len(all_chunks)} from {len(xosc_files)} files")
    return all_chunks


def generate_xosc_from_scenic(scenic_code: str, output_path: Path) -> bool:
    """
    Convert a validated Scenic scenario to OpenSCENARIO XML format.
    Uses scenariogeneration library.
    This allows CARLA scenario_runner to execute it natively.

    TODO (Week 9): Implement full AST → OpenSCENARIO mapping.
    Currently generates a minimal valid .xosc skeleton.
    """
    try:
        from scenariogeneration import xosc  # type: ignore
    except ImportError:
        logger.error("scenariogeneration not installed — run: pip install scenariogeneration==2.9.0")
        return False

    # Minimal skeleton — replace with full Scenic AST extraction in Week 9
    init = xosc.Init()
    story = xosc.Story("AutoDriveSys_Story")
    storyboard = xosc.Storyboard(init, stoptrigger=xosc.EmptyAction())
    storyboard.add_story(story)

    scenario = xosc.Scenario(
        name="AutoDriveSys_Generated",
        author="AutoDriveSys",
        parameters=xosc.ParameterDeclarations(),
        entities=xosc.Entities(),
        storyboard=storyboard,
        roadnetwork=xosc.RoadNetwork(roadfile="Town03.xodr"),
        catalog=xosc.Catalogs(),
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    scenario.write_xml(str(output_path))
    logger.info(f"OpenSCENARIO XML written to {output_path}")
    return True


if __name__ == "__main__":
    # Smoke test
    xosc_dir = Path("./data/docs/openscenario")
    chunks = parse_all_xosc(xosc_dir)
    print(f"Parsed {len(chunks)} chunks from OpenSCENARIO files")
    for c in chunks[:3]:
        print(f"  [{c.rule_id}] {c.rule_text[:80]}")
