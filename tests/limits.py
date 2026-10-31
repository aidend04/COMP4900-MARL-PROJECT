# The same limits as configs/env/heist.yaml. Shared by the tests; pytest finds this
# module through `pythonpath` in pyproject.toml.
LIMITS = dict(
    painting_min_distance=10,
    min_map_size=(10, 10),
    max_map_size=(16, 12),
    n_max_hall_alarms=2,
)

# The keyword arguments generate_map takes: LIMITS plus the alarm radius and the
# generator's own keys, with the same values as configs/env/heist.yaml.
GEN_KWARGS = dict(
    LIMITS,
    alarm_radius_small=1,
    alarm_radius_large=2,
    alarm_radius_max_side=12,
    max_wall_density=0.2,
    map_generation_attempts=100,
)
