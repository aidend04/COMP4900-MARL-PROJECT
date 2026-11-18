from importlib import resources

import numpy as np
import pytest
from limits import LIMITS

from heist_env.alarms import (
    AlarmState,
    Alarms,
    alarm_radius,
    alarm_zone,
    check_zones_disjoint,
)
from heist_env.grid_map import GridMap, load_map
from heist_env.tiles import Tile

# Every map file shipped in heist_env/maps (the baseline, and the evaluation maps
# once they exist).
MAP_FILES = sorted(
    path.name
    for path in resources.files("heist_env.maps").iterdir()
    if path.name.endswith(".txt")
)

# The radius keys from configs/env/heist.yaml.
RADIUS_KEYS = dict(small=1, large=2, max_side=12)

# Two alarms on a 7x11 open grid, far enough apart that their r = 1 zones do not
# touch. The painting's alarm comes first, like grid_map.alarms.
PAINTING, HALL = (3, 2), (3, 8)


def open_grid(height: int = 7, width: int = 11) -> np.ndarray:
    """
    Return a grid of floor cells, so each test adds only the walls it needs.

    Returns:
        2D array of Tile values, all FLOOR.
    """
    return np.full((height, width), Tile.FLOOR, dtype=np.int8)


def two_alarms() -> Alarms:
    """
    Return Alarms for the painting's alarm at PAINTING and a hall alarm at HALL,
    with r = 1 on an open grid.
    """
    grid = open_grid()
    grid[PAINTING] = Tile.PAINTING
    grid[HALL] = Tile.ALARM
    grid_map = GridMap(grid, (0, 0), PAINTING, (PAINTING, HALL))
    return Alarms(grid_map, 1)


def square(centre: tuple[int, int], radius: int) -> set[tuple[int, int]]:
    """Return every cell of the (2r+1) x (2r+1) square around centre."""
    row, col = centre
    return {
        (row + d_row, col + d_col)
        for d_row in range(-radius, radius + 1)
        for d_col in range(-radius, radius + 1)
    }


# Alarm radius tests


@pytest.mark.parametrize("width, height", [(10, 10), (12, 12), (10, 12), (12, 10)])
def test_small_maps_get_the_small_radius(width, height):
    """
    Test that a map with both sides 12 or less gets r = 1.

    Parameters:
        width: Map width.
        height: Map height.
    """
    assert alarm_radius(width, height, **RADIUS_KEYS) == 1


@pytest.mark.parametrize("width, height", [(16, 12), (13, 10), (10, 13)])
def test_wider_maps_get_the_large_radius(width, height):
    """
    Test that a map with either side over 12 gets r = 2.

    Parameters:
        width: Map width.
        height: Map height.
    """
    assert alarm_radius(width, height, **RADIUS_KEYS) == 2


def test_radius_comes_from_the_config_values():
    """
    Test that the radius uses the values passed in, not numbers in the code.
    """
    assert alarm_radius(10, 10, small=3, large=4, max_side=12) == 3
    assert alarm_radius(10, 10, small=3, large=4, max_side=9) == 4


# Alarm zone tests


@pytest.mark.parametrize("radius, size", [(1, 9), (2, 25)])
def test_open_zone_is_the_full_square(radius, size):
    """
    Test that an alarm in the open watches the whole (2r+1) x (2r+1) square,
    including its own cell.

    Parameters:
        radius: The zone radius r.
        size: The number of cells in the square.
    """
    zone = alarm_zone(open_grid(), (3, 5), radius)

    assert zone == square((3, 5), radius)
    assert len(zone) == size
    assert (3, 5) in zone


def test_zone_cells_are_int_tuples():
    """
    Test that zone cells are plain (row, col) int tuples, so `position in zone`
    works with the positions the environment keeps.
    """
    zone = alarm_zone(open_grid(), np.array([3, 5]), 1)

    assert all(type(cell) is tuple for cell in zone)
    assert all(type(value) is int for cell in zone for value in cell)


@pytest.mark.parametrize(
    "alarm, expected",
    [
        ((0, 0), {(0, 0), (0, 1), (1, 0), (1, 1)}),  # corner
        ((0, 5), {(0, 4), (0, 5), (0, 6), (1, 4), (1, 5), (1, 6)}),  # top edge
    ],
)
def test_zone_is_cut_to_the_map(alarm, expected):
    """
    Test that a zone at the edge of the map holds only cells on the map.

    Parameters:
        alarm: (row, col) of the alarm.
        expected: The zone's cells.
    """
    assert alarm_zone(open_grid(), alarm, 1) == expected


@pytest.mark.parametrize("tile", [Tile.WALL, Tile.PADDING])
def test_walls_and_padding_are_not_in_a_zone(tile):
    """
    Test that a wall or padding cell next to the alarm is left out, even though
    line of sight reaches it.

    Parameters:
        tile: The blocking tile next to the alarm.
    """
    grid = open_grid()
    grid[3, 6] = tile

    assert alarm_zone(grid, (3, 5), 1) == square((3, 5), 1) - {(3, 6)}


def test_other_walkable_tiles_are_in_a_zone():
    """
    Test that the painting and a hall alarm cell are part of a zone, because
    agents can stand on them.
    """
    grid = open_grid()
    grid[2, 5] = Tile.PAINTING
    grid[2, 6] = Tile.ALARM

    assert alarm_zone(grid, (3, 5), 1) == square((3, 5), 1)


def test_entrance_is_not_in_a_zone():
    """
    Test that the entrance is left out of a zone even though agents can stand on
    it, so the agents never start inside a zone.
    """
    grid = open_grid()
    grid[2, 4] = Tile.ENTRANCE_EXIT

    assert alarm_zone(grid, (3, 5), 1) == square((3, 5), 1) - {(2, 4)}


def test_cell_behind_a_wall_is_not_in_a_zone():
    """
    Test that at r = 2 a wall next to the alarm hides the cell behind it.
    """
    grid = open_grid()
    grid[3, 6] = Tile.WALL

    zone = alarm_zone(grid, (3, 5), 2)

    # The lines to (2, 7) and (4, 7) run exactly between the wall at (3, 6) and
    # a floor cell (a tie), so the wall hides both, above and below alike.
    assert zone == square((3, 5), 2) - {(3, 6), (3, 7), (2, 7), (4, 7)}


def test_zone_of_an_alarm_in_a_wall_row_is_symmetric():
    """
    Test an alarm set in a row of walls at r = 2, as on the
    eval_1_unavoidable_large map. The tie cells two columns away and one row
    up or down are hidden on both sides, so the zone is the same above and
    below the wall row.
    """
    grid = open_grid()
    grid[3, :] = Tile.WALL
    grid[3, 5] = Tile.FLOOR

    zone = alarm_zone(grid, (3, 5), 2)

    hidden = {(2, 3), (2, 7), (4, 3), (4, 7)}
    walls = {(3, 3), (3, 4), (3, 6), (3, 7)}
    assert zone == square((3, 5), 2) - hidden - walls
    assert {(6 - row, col) for row, col in zone} == zone


def test_cell_past_a_corner_gap_is_not_in_a_zone():
    """
    Test that a diagonal neighbour is left out when two walls touch at the
    corner between it and the alarm.
    """
    grid = open_grid()
    grid[2, 5] = Tile.WALL
    grid[3, 6] = Tile.WALL

    zone = alarm_zone(grid, (3, 5), 1)

    assert (2, 6) not in zone
    assert zone == square((3, 5), 1) - {(2, 5), (3, 6), (2, 6)}


def test_painting_zone_on_the_baseline_map_is_centred_on_the_painting(baseline):
    """
    Test that the painting's alarm watches the 3x3 square around the painting
    on the baseline map, which has no walls next to the painting.

    Parameters:
        baseline: The baseline map fixture.
    """
    alarms = Alarms(baseline, 1)

    assert alarms.positions[0] == baseline.painting
    assert alarms.zones[0] == square(baseline.painting, 1)


def test_painting_zone_next_to_a_wall_is_cut_but_centred_on_the_painting():
    """
    Test that a wall row above the painting removes those cells from the
    painting's zone, and the rest of the zone is still the square around the
    painting.
    """
    grid = open_grid()
    grid[PAINTING] = Tile.PAINTING
    grid[2, 1:4] = Tile.WALL
    grid_map = GridMap(grid, (0, 0), PAINTING, (PAINTING,))

    alarms = Alarms(grid_map, 1)

    assert alarms.zone_at(PAINTING) == 0
    assert alarms.zones[0] == square(PAINTING, 1) - {(2, 1), (2, 2), (2, 3)}


# Building the alarms


def test_alarms_follow_the_map_alarm_order():
    """
    Test that positions and zones follow grid_map.alarms, the painting's alarm
    first, and that every alarm starts ARMED with no alerts.
    """
    alarms = two_alarms()

    assert alarms.positions == (PAINTING, HALL)
    assert alarms.zones == (frozenset(square(PAINTING, 1)), frozenset(square(HALL, 1)))
    assert list(alarms.states) == [AlarmState.ARMED, AlarmState.ARMED]
    assert alarms.alerts == []


def test_overlapping_zones_are_rejected():
    """
    Test that two alarms whose zones share a cell raise ValueError.
    """
    grid = open_grid()
    grid_map = GridMap(grid, (0, 0), (3, 2), ((3, 2), (3, 4)))

    with pytest.raises(ValueError):
        Alarms(grid_map, 1)


def test_touching_zones_are_accepted():
    """
    Test that two zones side by side, sharing no cell, are allowed.
    """
    grid = open_grid()
    grid_map = GridMap(grid, (0, 0), (3, 2), ((3, 2), (3, 5)))

    alarms = Alarms(grid_map, 1)

    assert not alarms.zones[0] & alarms.zones[1]


def test_check_zones_disjoint_rejects_a_shared_cell():
    """
    Test the shared overlap check on its own, so the map loader and generator
    can rely on it: any two zones sharing a cell raise, separate zones pass.
    """
    a, b, c = frozenset({(0, 0), (0, 1)}), frozenset({(5, 5)}), frozenset({(0, 1)})

    check_zones_disjoint([a, b])

    with pytest.raises(ValueError):
        check_zones_disjoint([a, b, c])


@pytest.mark.parametrize("name", MAP_FILES)
def test_every_map_file_has_separate_zones(name):
    """
    Test that every shipped map file loads and builds its alarms, so a map with
    overlapping zones fails here instead of at environment reset.

    Parameters:
        name: The map file name in heist_env/maps.
    """
    path = resources.files("heist_env.maps").joinpath(name)
    grid_map = load_map(path, **LIMITS)
    height, width = grid_map.grid.shape

    Alarms(grid_map, alarm_radius(width, height, **RADIUS_KEYS))


@pytest.mark.parametrize("name", MAP_FILES)
def test_every_map_file_has_one_painting_alarm_first(name):
    """
    Test that every shipped map file has exactly one alarm on the painting
    cell, listed first, and that the painting is in that alarm's zone.

    Parameters:
        name: The map file name in heist_env/maps.
    """
    path = resources.files("heist_env.maps").joinpath(name)
    grid_map = load_map(path, **LIMITS)
    height, width = grid_map.grid.shape

    alarms = Alarms(grid_map, alarm_radius(width, height, **RADIUS_KEYS))

    assert alarms.positions[0] == grid_map.painting
    assert alarms.positions.count(grid_map.painting) == 1
    assert alarms.zone_at(grid_map.painting) == 0


def test_zone_at_finds_the_alarm():
    """
    Test that zone_at returns the index of the zone holding a cell, or None
    outside every zone. Lists and numpy arrays work like tuples.
    """
    alarms = two_alarms()

    assert alarms.zone_at((2, 1)) == 0
    assert alarms.zone_at([4, 9]) == 1
    assert alarms.zone_at(np.array([3, 8])) == 1
    assert alarms.zone_at((3, 5)) is None


# Armed tests


def test_thief_entering_an_armed_zone_sets_it_off():
    """
    Test that the thief entering an ARMED zone gives one alert: the alarm goes
    to ALERT, its position is queued for the guard, and the count is 1.
    """
    alarms = two_alarms()
    alarms.begin_step()

    assert alarms.check_thief((3, 9)) == 1
    assert alarms.states[1] == AlarmState.ALERT
    assert alarms.states[0] == AlarmState.ARMED
    assert alarms.alerts == [HALL]


def test_thief_outside_every_zone_sets_nothing_off():
    """
    Test that a thief outside every zone leaves every alarm ARMED.
    """
    alarms = two_alarms()
    alarms.begin_step()

    assert alarms.check_thief((3, 5)) == 0
    assert list(alarms.states) == [AlarmState.ARMED, AlarmState.ARMED]
    assert alarms.alerts == []


def test_exited_thief_sets_nothing_off():
    """
    Test that None (the thief has exited) never sets an alarm off.
    """
    alarms = two_alarms()
    alarms.begin_step()

    assert alarms.check_thief(None) == 0
    assert alarms.alerts == []


def test_thief_position_can_be_a_list_or_array():
    """
    Test that the thief's position may be a list or a numpy array.
    """
    alarms = two_alarms()
    alarms.begin_step()
    assert alarms.check_thief([3, 2]) == 1

    alarms = two_alarms()
    alarms.begin_step()
    assert alarms.check_thief(np.array([3, 2])) == 1


# Alert tests


def test_alert_returns_to_armed_on_the_next_step():
    """
    Test that begin_step turns ALERT back to ARMED and clears the alerts.
    """
    alarms = two_alarms()
    alarms.begin_step()
    alarms.check_thief(HALL)

    alarms.begin_step()

    assert alarms.states[1] == AlarmState.ARMED
    assert alarms.alerts == []


def test_thief_staying_inside_does_not_set_it_off_again():
    """
    Test that there is no second alert while the thief stays in the zone, even
    after the alarm is ARMED again.
    """
    alarms = two_alarms()
    alarms.begin_step()
    assert alarms.check_thief(HALL) == 1

    for cell in [HALL, (2, 9), (4, 7)]:
        alarms.begin_step()
        assert alarms.check_thief(cell) == 0
        assert alarms.states[1] == AlarmState.ARMED


def test_thief_leaving_and_coming_back_sets_it_off_again():
    """
    Test that the thief leaving the zone and coming back gives a new alert.
    """
    alarms = two_alarms()
    alarms.begin_step()
    assert alarms.check_thief(HALL) == 1

    alarms.begin_step()
    assert alarms.check_thief((3, 6)) == 0

    alarms.begin_step()
    assert alarms.check_thief((3, 7)) == 1
    assert alarms.alerts == [HALL]


def test_trip_sets_it_off_without_a_thief_alert():
    """
    Test that a hacker TRIP gives ALERT and queues the alarm for the guard, but
    adds nothing to the thief's count (no -0.125).
    """
    alarms = two_alarms()
    alarms.begin_step()
    alarms.trip(1)

    assert alarms.states[1] == AlarmState.ALERT
    assert alarms.alerts == [HALL]
    assert alarms.check_thief((3, 5)) == 0
    assert alarms.alerts == [HALL]


def test_thief_entering_during_a_trip_pays_once_without_a_second_notification():
    """
    Test that a thief who walks in during a TRIP's ALERT still counts as a thief
    alert (-0.125), the guard is not notified a second time, and it is not set
    off again when the alarm is ARMED on the next step.
    """
    alarms = two_alarms()
    alarms.begin_step()
    alarms.trip(1)
    assert alarms.check_thief((3, 7)) == 1
    assert alarms.alerts == [HALL]

    alarms.begin_step()
    assert alarms.check_thief((3, 7)) == 0
    assert alarms.states[1] == AlarmState.ARMED
    assert alarms.alerts == []


def test_trip_while_an_alerted_thief_stays_inside_costs_nothing_more():
    """
    Test that a TRIP while the thief is still inside after its own alert adds
    no second -0.125: the thief was already caught on this visit.
    """
    alarms = two_alarms()
    alarms.begin_step()
    assert alarms.check_thief((3, 7)) == 1

    alarms.begin_step()
    alarms.trip(1)
    assert alarms.check_thief((3, 7)) == 0
    assert alarms.alerts == [HALL]


def test_alerts_are_listed_oldest_first():
    """
    Test that a TRIP (stage 4) comes before thief alerts (stage 5) in alerts.
    """
    alarms = two_alarms()
    alarms.begin_step()
    alarms.trip(1)
    alarms.check_thief(PAINTING)

    assert alarms.alerts == [HALL, PAINTING]


# Disabled tests


def test_held_is_none_when_the_alarms_are_built():
    """
    Test that no alarm is held at the start of an episode.
    """
    assert two_alarms().held is None


def test_held_follows_hack_and_release():
    """
    Test that held is the index of the hacked alarm, stays set while the hacker
    keeps holding across steps, and goes back to None on RELEASE.
    """
    alarms = two_alarms()
    alarms.begin_step()
    alarms.hack(1)
    assert alarms.held == 1

    alarms.begin_step()
    alarms.hack(1)
    assert alarms.held == 1

    alarms.release(1)
    assert alarms.held is None


def test_trip_is_not_held():
    """
    Test that an alarm in ALERT after a TRIP does not count as held.
    """
    alarms = two_alarms()
    alarms.begin_step()
    alarms.trip(1)

    assert alarms.held is None


def test_hack_on_a_second_alarm_while_holding_is_rejected():
    """
    Test that the hacker cannot hold two alarms: HACK on another alarm while one
    is DISABLED raises ValueError and leaves the held alarm as it was.
    """
    alarms = two_alarms()
    alarms.hack(1)

    with pytest.raises(ValueError):
        alarms.hack(0)

    assert alarms.held == 1
    assert alarms.states[0] == AlarmState.ARMED


def test_held_is_read_only():
    """
    Test that held cannot be assigned, so the environment cannot keep a holding
    value that disagrees with the alarm states.
    """
    alarms = two_alarms()

    with pytest.raises(AttributeError):
        alarms.held = 0


def test_hack_disables_and_holding_keeps_it_disabled():
    """
    Test that HACK disables the alarm and that repeating HACK on later steps
    keeps it DISABLED.
    """
    alarms = two_alarms()

    for _ in range(3):
        alarms.begin_step()
        alarms.hack(0)
        assert alarms.check_thief((3, 5)) == 0
        assert alarms.states[0] == AlarmState.DISABLED


def test_thief_crossing_a_disabled_zone_sets_nothing_off():
    """
    Test that the thief can cross a zone while the hacker holds it, and that the
    alarm is still ARMED and quiet after a RELEASE once the thief has left.
    """
    alarms = two_alarms()

    for cell in [(3, 0), (3, 1), (3, 2), (3, 3), (3, 4)]:
        alarms.begin_step()
        alarms.hack(0)
        assert alarms.check_thief(cell) == 0

    alarms.begin_step()
    alarms.release(0)
    assert alarms.check_thief((3, 5)) == 0
    assert alarms.states[0] == AlarmState.ARMED
    assert alarms.alerts == []


def test_release_with_the_thief_inside_sets_it_off_at_once():
    """
    Test that a RELEASE while the thief is in the zone sets the alarm off in the
    same step.
    """
    alarms = two_alarms()
    alarms.begin_step()
    alarms.hack(0)
    assert alarms.check_thief(PAINTING) == 0

    alarms.begin_step()
    alarms.release(0)
    assert alarms.check_thief(PAINTING) == 1
    assert alarms.states[0] == AlarmState.ALERT
    assert alarms.alerts == [PAINTING]


def test_release_after_an_earlier_alert_sets_it_off_again():
    """
    Test that the thief sets the alarm off, stays inside while the hacker holds
    it, and sets it off again when the hacker releases it.
    """
    alarms = two_alarms()
    alarms.begin_step()
    assert alarms.check_thief(PAINTING) == 1

    alarms.begin_step()
    alarms.hack(0)
    assert alarms.check_thief(PAINTING) == 0

    alarms.begin_step()
    alarms.release(0)
    assert alarms.check_thief(PAINTING) == 1


# Invalid calls


def test_release_on_an_armed_alarm_is_rejected():
    """
    Test that RELEASE on an alarm that is not DISABLED raises ValueError.
    """
    alarms = two_alarms()
    alarms.begin_step()

    with pytest.raises(ValueError):
        alarms.release(0)


def test_trip_on_a_disabled_alarm_is_rejected():
    """
    Test that TRIP on a DISABLED alarm raises ValueError.
    """
    alarms = two_alarms()
    alarms.begin_step()
    alarms.hack(0)

    with pytest.raises(ValueError):
        alarms.trip(0)


def test_hack_on_an_alert_alarm_is_rejected():
    """
    Test that HACK on an alarm in ALERT raises ValueError. In the environment
    begin_step clears every ALERT first, so this only catches a wrong call order.
    """
    alarms = two_alarms()
    alarms.begin_step()
    alarms.trip(0)

    with pytest.raises(ValueError):
        alarms.hack(0)
