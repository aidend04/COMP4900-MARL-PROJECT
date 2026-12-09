from pathlib import Path
from typing import Any

import yaml

# The same limits as configs/env/heist.yaml. Shared by the tests; pytest finds this
# module through `pythonpath` in pyproject.toml.
#
# Typed dict[str, Any] because the values mix ints, tuples and floats: without it,
# Pylance types every value as the union and flags each **LIMITS call.
LIMITS: dict[str, Any] = dict(
    painting_min_distance=10,
    min_map_size=(10, 10),
    max_map_size=(16, 12),
    n_max_hall_alarms=2,
    alarm_radius_small=1,
    alarm_radius_large=2,
    alarm_radius_max_side=12,
    guard_spawn_min_distance=6,
)

# The keyword arguments generate_map takes: LIMITS plus the generator's own keys,
# with the same values as configs/env/heist.yaml.
GEN_KWARGS: dict[str, Any] = dict(
    LIMITS,
    hall_alarm_cap=None,
    unavoidable_alarm_share=None,
    unavoidable_alarm_min_entrance_distance=None,
    max_wall_density=0.2,
    map_generation_attempts=100,
)

# The guard's search pace, as in configs/env/heist.yaml: cells per step, repeated
# in order. Kept out of GEN_KWARGS because generate_map does not take it.
SEARCH_PACE = (1, 2)

# The guard's sight radius r, as in configs/env/heist.yaml: it sees the
# (2r+1) x (2r+1) square around it.
SIGHT_RADIUS = 1

# The chance a patrol step moves rather than stays, as in configs/env/heist.yaml.
PATROL_MOVE_PROBABILITY = 0.1

# The algorithm's discount, read from configs/algorithm/heist_ia2c.yaml (the
# MAA2C config must hold the same value; tests/test_algorithm_configs.py checks
# that). The codebase passes it to the environment as gamma (change 10.10), so
# tests that build the environment themselves pass this.
ALGORITHM_GAMMA: float = yaml.safe_load(
    (
        Path(__file__).resolve().parents[1]
        / "configs"
        / "algorithm"
        / "heist_ia2c.yaml"
    ).read_text(encoding="utf-8")
)["algorithm"]["gamma"]
