"""
Phase 1 — Week 2
Manages the 10-15 curated few-shot examples used in the Phase 2 mega-prompt.

Each example maps a natural-language scenario description to valid Scenic 2.x code.
These are hand-curated — they are the highest-leverage artefact in the RAG pipeline.
A bad few-shot example will corrupt every generation call.

Examples are stored in data/few_shot_examples.json and loaded at runtime.
Add new examples by editing that file — no code changes required.
"""



from __future__ import annotations
import sys as _sys, os as _os
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), ".."))

import json
from pathlib import Path
from typing import List

from loguru import logger

DEFAULT_PATH = Path("./data/few_shot_examples.json")

# ---------------------------------------------------------------------------
# Curated examples — written directly here and synced to JSON on first run
# ---------------------------------------------------------------------------
_CURATED_EXAMPLES: List[dict] = [
    {
        "nl_prompt": "Ego vehicle approaches a red traffic light at an urban intersection and stops correctly.",
        "scenic_code": """\
param map = localPath('../maps/Town03.xodr')
param carla_map = 'Town03'
model scenic.simulators.carla.model

behavior StopAtRedLight():
    while True:
        if withinDistanceToTrafficLight(self, 30) and currentTrafficLightColor(self) == TrafficLightColor.RED:
            take SetBrakeAction(1.0)
        else:
            take FollowLaneAction(speed=8.0)

ego = Car with behavior StopAtRedLight()
""",
    },
    {
        "nl_prompt": "A pedestrian crosses the road while the ego vehicle yields at a zebra crossing.",
        "scenic_code": """\
param map = localPath('../maps/Town03.xodr')
param carla_map = 'Town03'
model scenic.simulators.carla.model

behavior YieldToPedestrian():
    while True:
        if withinDistanceToAnyObjs(self, 15):
            take SetBrakeAction(0.8)
        else:
            take FollowLaneAction(speed=6.0)

ego = Car with behavior YieldToPedestrian()
ped = Pedestrian on crosswalk
""",
    },
    {
        "nl_prompt": "An adversarial vehicle cuts in front of the ego at high speed on a highway.",
        "scenic_code": """\
param map = localPath('../maps/Town04.xodr')
param carla_map = 'Town04'
model scenic.simulators.carla.model

behavior CutIn():
    do FollowLaneAction(speed=25.0) for 3 seconds
    do LaneChangeAction(direction='left') for 2 seconds

ego = Car with behavior FollowLaneAction(speed=20.0)
adversary = Car following roadDirection for Range(15, 25),
    with behavior CutIn()
""",
    },
    {
        "nl_prompt": "Ego vehicle navigates a roundabout and yields to a vehicle already in the roundabout.",
        "scenic_code": """\
param map = localPath('../maps/Town03.xodr')
param carla_map = 'Town03'
model scenic.simulators.carla.model

behavior EnterRoundabout():
    while withinDistanceToAnyObjs(self, 10):
        take SetBrakeAction(0.5)
    do FollowLaneAction(speed=5.0) for 5 seconds

ego = Car with behavior EnterRoundabout()
priority_vehicle = Car in roundabout with behavior FollowLaneAction(speed=8.0)
""",
    },
    {
        "nl_prompt": "Ego vehicle drives through a school zone at reduced speed while children are present.",
        "scenic_code": """\
param map = localPath('../maps/Town05.xodr')
param carla_map = 'Town05'
model scenic.simulators.carla.model

ego = Car with behavior FollowLaneAction(speed=4.0)
child1 = Pedestrian on sidewalk
child2 = Pedestrian on sidewalk
""",
    },
    {
        "nl_prompt": "Dense fog reduces visibility — ego slows down and maintains safe following distance.",
        "scenic_code": """\
param map = localPath('../maps/Town03.xodr')
param carla_map = 'Town03'
model scenic.simulators.carla.model

param weather = 'SoftRainNoon'

behavior FogDriving():
    take SetWeatherAction(fog_density=80, wetness=60)
    while True:
        take FollowLaneAction(speed=5.0)

ego = Car with behavior FogDriving()
lead_vehicle = Car ahead of ego by Range(20, 40),
    with behavior FollowLaneAction(speed=5.0)
""",
    },
    {
        "nl_prompt": "An emergency vehicle approaches from behind — ego pulls over to the right and stops.",
        "scenic_code": """\
param map = localPath('../maps/Town03.xodr')
param carla_map = 'Town03'
model scenic.simulators.carla.model

behavior PullOver():
    while not withinDistanceToAnyObjs(self, 40):
        take FollowLaneAction(speed=10.0)
    take SetBrakeAction(1.0)

ego = Car with behavior PullOver()
emergency = Car following roadDirection for Range(50, 80),
    with behavior FollowLaneAction(speed=20.0)
""",
    },
    {
        "nl_prompt": "Ego vehicle follows a slow cyclist in a shared lane and waits for safe overtake opportunity.",
        "scenic_code": """\
param map = localPath('../maps/Town03.xodr')
param carla_map = 'Town03'
model scenic.simulators.carla.model

behavior FollowCyclist():
    while withinDistanceToAnyObjs(self, 12):
        take FollowLaneAction(speed=4.0)
    do LaneChangeAction(direction='right') for 2 seconds

ego = Car with behavior FollowCyclist()
cyclist = Bicycle ahead of ego by Range(8, 15),
    with behavior FollowLaneAction(speed=3.5)
""",
    },
    {
        "nl_prompt": "Two vehicles approach an uncontrolled intersection — right-of-way vehicle proceeds, other yields.",
        "scenic_code": """\
param map = localPath('../maps/Town05.xodr')
param carla_map = 'Town05'
model scenic.simulators.carla.model

behavior YieldAtUnsignalised():
    while withinDistanceToIntersection(self, 20):
        take SetBrakeAction(0.6)
    take FollowLaneAction(speed=6.0)

ego         = Car with behavior FollowLaneAction(speed=8.0)
yield_car   = Car at intersection, with behavior YieldAtUnsignalised()
""",
    },
    {
        "nl_prompt": "Adversary vehicle runs a stop sign — ego detects and performs emergency braking.",
        "scenic_code": """\
param map = localPath('../maps/Town05.xodr')
param carla_map = 'Town05'
model scenic.simulators.carla.model

behavior EmergencyBrake():
    while not withinDistanceToAnyObjs(self, 10):
        take FollowLaneAction(speed=10.0)
    take SetBrakeAction(1.0)

behavior RunStopSign():
    take FollowLaneAction(speed=12.0)

ego         = Car with behavior EmergencyBrake()
adversary   = Car at stopSign, with behavior RunStopSign()
""",
    },
]


def load_few_shot_examples(path: Path = DEFAULT_PATH) -> List[dict]:
    """
    Load few-shot examples from JSON file.
    If the file is empty or missing curated data, seeds it with _CURATED_EXAMPLES.
    """
    if not path.exists() or path.stat().st_size < 10:
        _seed_examples(path)

    raw = json.loads(path.read_text(encoding="utf-8"))

    # Filter out placeholder TODO entries
    examples = [
        ex for ex in raw
        if ex.get("scenic_code", "").strip()
        and not ex["scenic_code"].strip().startswith("# TODO")
    ]

    logger.info(f"Loaded {len(examples)} few-shot examples from {path}")
    return examples


def _seed_examples(path: Path) -> None:
    """Write curated examples to disk if the file is empty."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(_CURATED_EXAMPLES, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    logger.info(f"Seeded {len(_CURATED_EXAMPLES)} curated few-shot examples to {path}")


def format_few_shot_block(examples: List[dict]) -> str:
    """Format examples as a labelled block for injection into the mega-prompt."""
    lines = []
    for i, ex in enumerate(examples, 1):
        lines.append(f"\n--- Example {i} ---")
        lines.append(f"# Prompt: {ex['nl_prompt']}")
        lines.append(ex["scenic_code"].strip())
    return "\n".join(lines)


if __name__ == "__main__":
    """
    Show all loaded few-shot examples.
    Usage: python -m phase1_rag.few_shot_builder
    """
    examples = load_few_shot_examples()
    print(f"Few-shot examples: {len(examples)}\n")
    for i, ex in enumerate(examples, 1):
        print(f"[{i:02d}] {ex['nl_prompt']}")
        print(f"     Code preview: {ex['scenic_code'].strip().splitlines()[0]}")
        print()
    print(format_few_shot_block(examples[:2]))
