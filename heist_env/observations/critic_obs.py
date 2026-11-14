"""
The critics' true state, for info["state"] during training only (see
"Observation layout" in CLAUDE.md).
"""

from typing import Optional, Sequence

import numpy as np

from heist_env.alarms import Alarms, AlarmState
from heist_env.frame import frame_offset, pad_to_frame, to_frame
from heist_env.observations.helper import scale_position
from heist_env.tiles import Tile

# Imports go one way: alarms, frame, tiles, helper <- critic_obs.


# The true state's grid channels, each the size of the 16x12 frame. "alarm"
# marks every alarm cell, the painting's alarm included, and the three state
# channels mark every cell of a zone in that state.
STATE_CHANNELS = (
    "wall",
    "exit",
    "painting",
    "alarm",
    "alarm_zone_armed",
    "alarm_zone_alert",
    "alarm_zone_disabled",
    "guard",
    "thief",
    "hacker",
)

# One slot of the guard's alert queue: the queued alarm's frame (x, y), scaled
# like every other position, and whether the slot is used.
QUEUE_SLOT = ("x", "y", "present")

# The scalars at the end of the true state.
STATE_SCALARS = ("carrying", "holding", "tau")


def true_state_size(max_map_size: Sequence[int], n_max_hall_alarms: int) -> int:
    """
    Return the length of the true-state vector, so the critic's input size can
    be set from the config.

    The vector is, in order:
        1. Each name in STATE_CHANNELS as a frame-sized grid, flattened row by
           row: len(STATE_CHANNELS) x width x height.
        2. The guard's alert queue: one QUEUE_SLOT per alarm the map can have
           (n_max_hall_alarms + 1, the painting's alarm included).
        3. STATE_SCALARS.

    Parameters:
        max_map_size: The padded frame as (width, height), from the config.
        n_max_hall_alarms: N_max, from the config.

    Returns:
        The number of floats in the vector: 10 x 16 x 12 + 3 x 3 + 3 = 1,932
        with the default config.
    """
    # The grids, then the queue slots, then the scalars.
    return (
        len(STATE_CHANNELS) * max_map_size[0] * max_map_size[1]
        + (n_max_hall_alarms + 1) * len(QUEUE_SLOT)
        + len(STATE_SCALARS)
    )


def true_state(
    grid: np.ndarray,
    alarms: Alarms,
    guard_position: Optional[tuple[int, int]],
    guard_queue: Sequence[tuple[int, int]],
    thief_position: Optional[tuple[int, int]],
    hacker_position: Optional[tuple[int, int]],
    carrying: bool,
    tau: float,
    max_map_size: Sequence[int],
    n_max_hall_alarms: int,
) -> np.ndarray:
    """
    Build the true state for the critics, for info["state"] (see "Observations
    and true state" in CLAUDE.md). Training only: the actors never see it.

    It is one flat float32 vector of fixed length, true_state_size, on every
    map, laid out as true_state_size describes. Every grid is the padded frame,
    so the map sits at its centring offset, as in the communicator's grid.

    Rules:
        - wall: a wall or padding cell. exit, painting: that tile.
        - alarm: every alarm's cell, read from alarms.positions (never from
          ALARM tiles, which miss the painting's alarm).
        - alarm_zone_armed, alarm_zone_alert, alarm_zone_disabled: every cell
          of each alarm's zone, in the channel for that alarm's state.
        - guard, thief, hacker: that one's cell. An agent that has exited
          (None) is not drawn.
        - Queue: oldest first. Unused slots are all zero.
        - holding is alarms.held is not None, so it can't disagree with the
          alarm states.
        - tau stands in for t, so the vector stays between 0 and 1.

    Parameters:
        grid: The episode's map grid, as Tile values (unpadded).
        alarms: The episode's Alarms.
        guard_position: (row, col) of the guard, or None with the guard
            switch off (its grid stays all zero).
        guard_queue: (row, col) of each alarm the guard still has to reach,
            oldest first.
        thief_position: (row, col) of the thief, or None once it has exited.
        hacker_position: (row, col) of the hacker, or None once it has exited.
        carrying: Whether the thief carries the painting.
        tau: t / T_max, from 0 to 1.
        max_map_size: The padded frame as (width, height), from the config.
        n_max_hall_alarms: N_max, from the config. Sets the number of queue
            slots.

    Returns:
        A float32 array of shape (true_state_size(...),).

    Raises:
        ValueError: If guard_queue has more entries than there are slots.
    """
    # Where the map's (0, 0) sits in the frame. Every position below is in map
    # coordinates, so to_frame shifts it by this before it is marked.
    offset = frame_offset(grid.shape, max_map_size)
    frame_width, frame_height = max_map_size

    # The channel grids, all zero to start. frame (the padded tiles) is only
    # read; the channels are written here.
    grids = np.zeros((len(STATE_CHANNELS), frame_height, frame_width), np.float32)
    channel = {name: index for index, name in enumerate(STATE_CHANNELS)}

    # The layout, compared across the whole frame at once. Padding reads as
    # wall, as it does everywhere else.
    frame = pad_to_frame(grid, max_map_size)
    grids[channel["wall"]][(frame == Tile.WALL) | (frame == Tile.PADDING)] = 1.0
    grids[channel["exit"]][frame == Tile.ENTRANCE_EXIT] = 1.0
    grids[channel["painting"]][frame == Tile.PAINTING] = 1.0

    # Each alarm's cell, and every cell of its zone in the channel for its
    # state. The positions come from alarms, not the grid's ALARM tiles, so the
    # painting's alarm is included.
    zone_channel = {
        AlarmState.ARMED: channel["alarm_zone_armed"],
        AlarmState.ALERT: channel["alarm_zone_alert"],
        AlarmState.DISABLED: channel["alarm_zone_disabled"],
    }
    for position, zone, state in zip(alarms.positions, alarms.zones, alarms.states):
        grids[channel["alarm"]][to_frame(position, offset)] = 1.0
        for cell in zone:
            grids[zone_channel[state]][to_frame(cell, offset)] = 1.0

    # The guard and both ground agents. An agent that has exited (None) is not
    # drawn.
    for name, position in (
        ("guard", guard_position),
        ("thief", thief_position),
        ("hacker", hacker_position),
    ):
        if position is not None:
            grids[channel[name]][to_frame(position, offset)] = 1.0

    # The guard's alert queue, oldest first, one slot per alarm the map can
    # have. Unused slots stay zero, so present tells them apart.
    slots = n_max_hall_alarms + 1
    if len(guard_queue) > slots:
        raise ValueError(
            f"guard_queue has {len(guard_queue)} entries, but there are only "
            f"{slots} slots (n_max_hall_alarms + 1)"
        )
    queue = np.zeros((slots, len(QUEUE_SLOT)), dtype=np.float32)
    for i, position in enumerate(guard_queue):
        x, y = scale_position(position, offset, max_map_size)
        queue[i] = [x, y, 1.0]

    # In STATE_SCALARS order. holding comes from the alarm states, so it can't
    # disagree with them.
    holding = alarms.held is not None
    scalars = np.array([carrying, holding, tau], dtype=np.float32)

    # One flat vector: the grids row by row, then the queue, then the scalars.
    return np.concatenate([grids.ravel(), queue.ravel(), scalars])
