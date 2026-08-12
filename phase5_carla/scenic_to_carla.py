"""
Phase 5 — Week 9
Translates validated Scenic code into CARLA spawn points and waypoints.
Parses the Scenic AST to extract actor definitions, positions, speeds,
and behaviours, then maps them to CARLA API calls.

NOTE: Requires CARLA 0.9.15 Python client installed in the environment.
      Run on the cloud GPU instance — not local.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from loguru import logger


@dataclass
class ActorSpec:
    """Intermediate representation for a single CARLA actor."""
    actor_type: str            # "vehicle.tesla.model3", "walker.pedestrian.*", etc.
    spawn_x: float = 0.0
    spawn_y: float = 0.0
    spawn_z: float = 0.5
    yaw: float = 0.0           # degrees
    speed: float = 0.0         # m/s initial speed
    is_ego: bool = False
    behaviour: Optional[str] = None   # e.g. "FollowLane", "RunRedLight"
    extra: Dict[str, Any] = field(default_factory=dict)


@dataclass
class CarlaScenarioSpec:
    """Full scenario spec ready to hand to carla_executor.py."""
    actors: List[ActorSpec]
    weather: str = "ClearNoon"        # CARLA WeatherPreset name
    map_name: str = "Town03"
    duration_seconds: float = 30.0
    raw_scenic: str = ""


# ---------------------------------------------------------------------------
# CARLA WeatherPreset mapping from Scenic weather keywords
# ---------------------------------------------------------------------------
_WEATHER_MAP = {
    "rain":          "WetNoon",
    "fog":           "SoftRainNoon",
    "snow":          "HardRainNoon",
    "clear":         "ClearNoon",
    "night":         "ClearNight",
    "cloudy":        "CloudyNoon",
    "overcast":      "OvercastNoon",
}

# Scenic actor type → CARLA blueprint pattern
_ACTOR_MAP = {
    "Car":           "vehicle.tesla.model3",
    "Truck":         "vehicle.carlamotors.carlacola",
    "Pedestrian":    "walker.pedestrian.0001",
    "Bicycle":       "vehicle.bh.crossbike",
    "Motorcycle":    "vehicle.kawasaki.ninja",
}


class _ScenicExtractor(ast.NodeVisitor):
    """
    Walks the Scenic AST and extracts actor and world parameter assignments.
    This is a best-effort extractor for the Scenic subset used in this project.

    TODO (Week 9): Extend to handle Scenic-specific syntax constructs
    (e.g., 'ego = Car at (x, y)') once the Scenic library is available.
    """

    def __init__(self) -> None:
        self.actors: List[ActorSpec] = []
        self.weather: str = "ClearNoon"
        self.map_name: str = "Town03"
        self.duration: float = 30.0

    def visit_Assign(self, node: ast.Assign) -> None:
        for target in node.targets:
            if isinstance(target, ast.Name):
                name = target.id.lower()
                # Detect ego assignment: ego = Car(...)
                if name == "ego":
                    actor = self._parse_actor_call(node.value, is_ego=True)
                    if actor:
                        self.actors.append(actor)
                # Detect weather
                elif "weather" in name:
                    val = self._extract_string(node.value)
                    if val:
                        self.weather = _WEATHER_MAP.get(val.lower(), "ClearNoon")
        self.generic_visit(node)

    def _parse_actor_call(self, node: ast.expr, is_ego: bool = False) -> Optional[ActorSpec]:
        if not isinstance(node, ast.Call):
            return None
        func_name = ""
        if isinstance(node.func, ast.Name):
            func_name = node.func.id
        elif isinstance(node.func, ast.Attribute):
            func_name = node.func.attr

        blueprint = _ACTOR_MAP.get(func_name, "vehicle.tesla.model3")
        actor = ActorSpec(actor_type=blueprint, is_ego=is_ego)

        # Parse keyword arguments: speed=, at=, facing=, etc.
        for kw in node.keywords:
            val = self._extract_number(kw.value)
            if kw.arg == "speed" and val is not None:
                actor.speed = val
            elif kw.arg == "facing" and val is not None:
                actor.yaw = val

        return actor

    def _extract_number(self, node: ast.expr) -> Optional[float]:
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        return None

    def _extract_string(self, node: ast.expr) -> Optional[str]:
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return node.value
        return None


def scenic_to_carla_spec(scenic_code: str) -> CarlaScenarioSpec:
    """
    Parse a Scenic scenario string and produce a CarlaScenarioSpec.
    Falls back to a default single-actor spec if parsing finds nothing.
    """
    try:
        tree = ast.parse(scenic_code)
        extractor = _ScenicExtractor()
        extractor.visit(tree)
    except SyntaxError as e:
        logger.error(f"AST parse error during Scenic→CARLA translation: {e}")
        extractor = _ScenicExtractor()

    if not extractor.actors:
        logger.warning("No actors extracted from Scenic code — using default ego vehicle")
        extractor.actors.append(ActorSpec(actor_type="vehicle.tesla.model3", is_ego=True))

    spec = CarlaScenarioSpec(
        actors=extractor.actors,
        weather=extractor.weather,
        map_name=extractor.map_name,
        duration_seconds=extractor.duration,
        raw_scenic=scenic_code,
    )
    logger.info(
        f"Translated Scenic → CARLA: {len(spec.actors)} actors, "
        f"weather={spec.weather}, map={spec.map_name}"
    )
    return spec
