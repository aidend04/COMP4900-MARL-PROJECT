"""
A small valid map, shared between test files.

This is a plain module, not conftest.py, so tests can use these values in
@pytest.mark.parametrize. Its name does not start with test_, so pytest does
not collect it. Like limits.py, pytest finds it through `pythonpath` in
pyproject.toml: import it with `from sample_map import ...`.
"""

# A valid 10x10 map: the entrance on the left border at (1, 0), a hall alarm at
# (3, 3) and the painting at (8, 8).
MAP = [
    "##########",
    "E........#",
    "#........#",
    "#..A.....#",
    "#........#",
    "#........#",
    "#........#",
    "#........#",
    "#.......P#",
    "##########",
]
ENTRANCE, HALL_ALARM, PAINTING = (1, 0), (3, 3), (8, 8)

# The review's example of a map with no guard spawn cell (review item 2.4.1). The
# entrance is at (0, 1) and the painting at (1, 8), 8 steps away, with walls
# across interior row 2. Everything below row 1 is wall too, so no floor is cut
# off. It passes every loader rule with painting_min_distance 8, but its furthest
# floor cell, (1, 7), is only 7 steps from the entrance: with
# guard_spawn_min_distance 8 the guard has nowhere to spawn.
NO_SPAWN_MAP = [
    "#E########",
    "#.......P#",
] + ["##########"] * 8
NO_SPAWN_ENTRANCE, NO_SPAWN_PAINTING = (0, 1), (1, 8)
NO_SPAWN_FURTHEST_FLOOR = 7
