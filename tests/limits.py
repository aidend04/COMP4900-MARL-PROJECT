# The same limits as configs/env/heist.yaml. Shared by the tests; pytest finds this
# module through `pythonpath` in pyproject.toml.
LIMITS = dict(
    painting_min_distance=10,
    min_map_size=(10, 10),
    max_map_size=(16, 12),
    n_max_hall_alarms=2,
)
