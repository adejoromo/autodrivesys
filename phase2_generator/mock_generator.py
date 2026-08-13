"""
Phase 2 — Mock generator for offline / API-unavailable development.
Returns a realistic pre-written Scenic scenario without calling Claude.
Use this to test Phases 3–6 while API access is being set up.

Usage — set in .env:
    MOCK_GENERATION=true

The retry_loop.py checks this flag automatically.
"""

from __future__ import annotations

from phase2_generator.retry_loop import GenerationResult

_MOCK_SCENARIOS = {
    "default": """\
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
    "pedestrian": """\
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
    "fog": """\
param map = localPath('../maps/Town03.xodr')
param carla_map = 'Town03'
model scenic.simulators.carla.model

behavior FogDriving():
    take SetWeatherAction(fog_density=80, wetness=60)
    while True:
        take FollowLaneAction(speed=5.0)

ego = Car with behavior FogDriving()
lead_vehicle = Car ahead of ego by Range(20, 40),
    with behavior FollowLaneAction(speed=5.0)
""",
    "cut_in": """\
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
    "stop_sign": """\
param map = localPath('../maps/Town05.xodr')
param carla_map = 'Town05'
model scenic.simulators.carla.model

behavior EmergencyBrake():
    while not withinDistanceToAnyObjs(self, 10):
        take FollowLaneAction(speed=10.0)
    take SetBrakeAction(1.0)

behavior RunStopSign():
    take FollowLaneAction(speed=12.0)

ego = Car with behavior EmergencyBrake()
adversary = Car at stopSign, with behavior RunStopSign()
""",
}


def _pick_scenario(prompt: str) -> str:
    """Pick the most relevant mock scenario based on keywords in the prompt."""
    prompt_lower = prompt.lower()
    if any(w in prompt_lower for w in ["pedestrian", "crosswalk", "zebra"]):
        return _MOCK_SCENARIOS["pedestrian"]
    if any(w in prompt_lower for w in ["fog", "rain", "weather", "visibility"]):
        return _MOCK_SCENARIOS["fog"]
    if any(w in prompt_lower for w in ["cut in", "highway", "overtake", "lane change"]):
        return _MOCK_SCENARIOS["cut_in"]
    if any(w in prompt_lower for w in ["stop sign", "stop_sign"]):
        return _MOCK_SCENARIOS["stop_sign"]
    return _MOCK_SCENARIOS["default"]


def mock_generate(user_prompt: str) -> GenerationResult:
    """Return a mock GenerationResult without calling the API."""
    scenic_code = _pick_scenario(user_prompt)
    return GenerationResult(
        scenic_code=scenic_code,
        attempts=1,
        errors=[],
        success=True,
    )
