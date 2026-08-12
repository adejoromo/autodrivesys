"""
Phase 5 — Week 9-10
Executes a CarlaScenarioSpec against a running CARLA 0.9.15 server.
Spawns actors, runs the scenario headlessly, extracts sensor data,
and saves results as JSON logs.

REQUIREMENTS:
  - CARLA 0.9.15 server running (Docker or bare metal)
  - carla Python egg/wheel installed in the environment
  - GPU cloud instance (AWS g4dn.xlarge or RunPod)

Run via:
  python -m phase5_carla.carla_executor --scenic path/to/scenario.scenic
"""

from __future__ import annotations

import json
import os
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from loguru import logger

from phase5_carla.scenic_to_carla import CarlaScenarioSpec, ActorSpec, scenic_to_carla_spec

load_dotenv()

# ---------------------------------------------------------------------------
# NOTE: carla is only importable on the GPU instance with CARLA installed.
# The try/except allows the module to be imported locally without crashing.
# ---------------------------------------------------------------------------
try:
    import carla  # type: ignore
    CARLA_AVAILABLE = True
except ImportError:
    CARLA_AVAILABLE = False
    logger.warning("carla package not found — executor will run in DRY-RUN mode")


# ---------------------------------------------------------------------------
# Data structures for execution logs
# ---------------------------------------------------------------------------

@dataclass
class CollisionEvent:
    tick: int
    actor_id: int
    other_actor: str
    impulse_magnitude: float


@dataclass
class SimulationFrame:
    tick: int
    ego_x: float
    ego_y: float
    ego_speed: float          # m/s
    ttc: Optional[float]      # time-to-collision, None if no lead vehicle


@dataclass
class ExecutionLog:
    scenario_id: str
    scenic_code: str
    map_name: str
    weather: str
    duration_seconds: float
    collisions: List[CollisionEvent] = field(default_factory=list)
    frames: List[SimulationFrame] = field(default_factory=list)
    completed: bool = False
    error: Optional[str] = None

    @property
    def collision_event_flag(self) -> int:
        """CEF — 1 if any collision occurred, 0 otherwise."""
        return 1 if self.collisions else 0

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["collision_event_flag"] = self.collision_event_flag
        return d


# ---------------------------------------------------------------------------
# CARLA weather preset name → carla.WeatherParameters
# ---------------------------------------------------------------------------
def _get_weather(preset_name: str) -> "carla.WeatherParameters":
    presets = {
        "ClearNoon":      carla.WeatherParameters.ClearNoon,
        "WetNoon":        carla.WeatherParameters.WetNoon,
        "SoftRainNoon":   carla.WeatherParameters.SoftRainNoon,
        "HardRainNoon":   carla.WeatherParameters.HardRainNoon,
        "ClearNight":     carla.WeatherParameters.ClearNight,
        "CloudyNoon":     carla.WeatherParameters.CloudyNoon,
        "OvercastNoon":   carla.WeatherParameters.OvercastNoon,
    }
    return presets.get(preset_name, carla.WeatherParameters.ClearNoon)


# ---------------------------------------------------------------------------
# Executor
# ---------------------------------------------------------------------------

class CarlaExecutor:
    """
    Connects to CARLA server, spawns the scenario, ticks the simulation,
    and collects sensor/telemetry data.
    """

    def __init__(
        self,
        host: str | None = None,
        port: int | None = None,
        timeout: float = 10.0,
    ) -> None:
        self.host = host or os.getenv("CARLA_HOST", "localhost")
        self.port = int(port or os.getenv("CARLA_PORT", "2000"))
        self.timeout = timeout
        self._client: Optional["carla.Client"] = None
        self._world: Optional["carla.World"] = None
        self._actors: List["carla.Actor"] = []

    def connect(self) -> None:
        if not CARLA_AVAILABLE:
            logger.warning("DRY-RUN: carla not available, skipping connect()")
            return
        self._client = carla.Client(self.host, self.port)
        self._client.set_timeout(self.timeout)
        logger.info(f"Connected to CARLA at {self.host}:{self.port}")

    def _load_map(self, map_name: str) -> None:
        available = [m.split("/")[-1] for m in self._client.get_available_maps()]
        if map_name not in available:
            logger.warning(f"Map '{map_name}' not found — defaulting to Town03")
            map_name = "Town03"
        self._world = self._client.load_world(map_name)
        logger.info(f"Loaded map: {map_name}")

    def _spawn_actors(self, actors: List[ActorSpec]) -> List["carla.Actor"]:
        """
        Spawn all actors at their specified positions.
        TODO (Week 9): Use CarlaScenarioSpec.actors[i].spawn_x/y for
        precise placement once Scenic position extraction is complete.
        Falls back to random spawn points for now.
        """
        blueprint_library = self._world.get_blueprint_library()
        spawn_points = self._world.get_map().get_spawn_points()
        spawned: List["carla.Actor"] = []

        for i, actor_spec in enumerate(actors):
            bp = blueprint_library.filter(actor_spec.actor_type)
            if not bp:
                logger.warning(f"Blueprint not found: {actor_spec.actor_type} — skipping")
                continue
            blueprint = bp[0]

            # Use spec spawn point if available, else cycle through map spawn points
            transform = spawn_points[i % len(spawn_points)]
            transform.rotation.yaw = actor_spec.yaw

            actor = self._world.try_spawn_actor(blueprint, transform)
            if actor:
                spawned.append(actor)
                logger.debug(f"Spawned {actor_spec.actor_type} (ego={actor_spec.is_ego})")
            else:
                logger.warning(f"Failed to spawn {actor_spec.actor_type} at point {i}")

        return spawned

    def _attach_collision_sensor(
        self, ego: "carla.Actor", log: ExecutionLog
    ) -> "carla.Actor":
        """Attach a collision sensor to the ego vehicle and wire up the callback."""
        bp = self._world.get_blueprint_library().find("sensor.other.collision")
        transform = carla.Transform()
        sensor = self._world.spawn_actor(bp, transform, attach_to=ego)

        def on_collision(event: "carla.CollisionEvent") -> None:
            log.collisions.append(
                CollisionEvent(
                    tick=event.frame,
                    actor_id=event.actor.id,
                    other_actor=event.other_actor.type_id,
                    impulse_magnitude=event.normal_impulse.length(),
                )
            )

        sensor.listen(on_collision)
        return sensor

    def run(self, spec: CarlaScenarioSpec) -> ExecutionLog:
        """
        Execute a single CarlaScenarioSpec and return the populated ExecutionLog.
        """
        scenario_id = str(uuid.uuid4())[:8]
        log = ExecutionLog(
            scenario_id=scenario_id,
            scenic_code=spec.raw_scenic,
            map_name=spec.map_name,
            weather=spec.weather,
            duration_seconds=spec.duration_seconds,
        )

        if not CARLA_AVAILABLE:
            logger.warning(f"DRY-RUN mode — returning empty log for scenario {scenario_id}")
            log.completed = True
            return log

        sensors: List["carla.Actor"] = []
        try:
            self._load_map(spec.map_name)
            self._world.set_weather(_get_weather(spec.weather))

            self._actors = self._spawn_actors(spec.actors)
            if not self._actors:
                raise RuntimeError("No actors spawned — aborting scenario")

            # Find ego actor (first one marked is_ego, or first spawned)
            ego_spec_idx = next(
                (i for i, a in enumerate(spec.actors) if a.is_ego), 0
            )
            ego = self._actors[min(ego_spec_idx, len(self._actors) - 1)]

            # Attach collision sensor
            sensors.append(self._attach_collision_sensor(ego, log))

            # Enable autopilot on all vehicle actors
            for actor in self._actors:
                if actor.type_id.startswith("vehicle"):
                    actor.set_autopilot(True)

            # Tick loop
            ticks = int(spec.duration_seconds * 20)   # 20 FPS
            for tick in range(ticks):
                self._world.tick()
                vel = ego.get_velocity()
                speed = (vel.x**2 + vel.y**2 + vel.z**2) ** 0.5
                loc = ego.get_location()
                log.frames.append(
                    SimulationFrame(
                        tick=tick,
                        ego_x=loc.x,
                        ego_y=loc.y,
                        ego_speed=speed,
                        ttc=None,   # TODO (Week 10): compute TTC from sensor data
                    )
                )

            log.completed = True
            logger.success(f"Scenario {scenario_id} completed — {len(log.collisions)} collision(s)")

        except Exception as e:
            log.error = str(e)
            logger.error(f"Scenario {scenario_id} failed: {e}")
        finally:
            for s in sensors:
                s.destroy()
            for a in self._actors:
                a.destroy()
            self._actors = []

        return log

    def disconnect(self) -> None:
        self._client = None
        self._world = None


def execute_scenario(scenic_code: str, output_dir: Path) -> ExecutionLog:
    """
    Convenience wrapper: translate scenic → spec → execute → save log.
    """
    spec = scenic_to_carla_spec(scenic_code)
    executor = CarlaExecutor()
    executor.connect()
    log = executor.run(spec)
    executor.disconnect()

    # Persist log
    output_dir.mkdir(parents=True, exist_ok=True)
    log_file = output_dir / f"scenario_{log.scenario_id}.json"
    log_file.write_text(json.dumps(log.to_dict(), indent=2))
    logger.info(f"Log saved to {log_file}")

    return log


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="CARLA Scenario Executor")
    parser.add_argument("--scenic", required=True, help="Path to .scenic file")
    parser.add_argument("--output", default="./logs/carla", help="Output directory for logs")
    args = parser.parse_args()

    scenic_code = Path(args.scenic).read_text()
    log = execute_scenario(scenic_code, Path(args.output))
    print(f"CEF={log.collision_event_flag} | Completed={log.completed} | Error={log.error}")
