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
