from typing import Sequence

import numpy as np

from heist_env.actions import CommunicatorAction, HackerAction, MOVES, ThiefAction
from heist_env.radio import HACKER_MESSAGES, THIEF_MESSAGES

# masks is last in the import chain: agents <- actions <- radio <- masks, so
# nothing imports masks except the environment.


def action_masks(
    *,
    thief_position: tuple[int, int],
    hacker_position: tuple[int, int],
    carrying: bool,
    holding: bool,
    thief_exited: bool,
    hacker_exited: bool,
    painting_position: tuple[int, int],
    entrance_exit_cell: tuple[int, int],
    alarm_zones: Sequence[frozenset[tuple[int, int]]],
    no_communication: bool,
) -> list[np.ndarray]:
    """
    Return each agent's valid actions this step, in Agent order, for
    info["action_mask"]. Each mask is a boolean array over that agent's own
    action set (10 for the thief, 12 for the hacker, 10 for the communicator).

    Rules (see "Action rules and masks" in CLAUDE.md):
        - Moves are always valid; moving into a wall or padding is not masked.
        - STEAL: thief only, on the painting cell, while not carrying.
        - EXIT: on the entrance/exit cell only.
        - HACK to start holding: hacker only, inside an alarm zone.
        - While holding, the hacker's only actions are HACK and RELEASE.
        - TRIP: hacker only, inside an alarm zone, while not holding.
        - A holding hacker or an agent that has exited cannot transmit.
        - An agent that has exited keeps only STAY, a no-op, so its mask is
          never empty.
        - no_communication switch: every message action is masked, so the
          communicator can only choose SILENT.

    The masks have different lengths (10, 12, 10), as CLAUDE.md specifies, but
    the codebase does not accept that yet: ac/train.py calls
    np.stack(info["action_mask"]), which needs equal lengths, and ac/model.py
    multiplies each agent's logits by its mask. The card "Action masks reach the
    actors" must fix this, either by padding the masks to 12 in the environment
    (the extra entries False) or by changing the codebase.

    Parameters:
        thief_position: (row, col) of the thief.
        hacker_position: (row, col) of the hacker.
        carrying: Whether the thief carries the painting.
        holding: Whether the hacker is holding an alarm disabled.
        thief_exited: Whether the thief has exited after the steal.
        hacker_exited: Whether the hacker has exited after the steal.
        painting_position: (row, col) of the painting.
        entrance_exit_cell: (row, col) of the entrance/exit.
        alarm_zones: The cells of each alarm's zone, one set per alarm.
        no_communication: The no-communication ablation switch.

    Returns:
        A list of three numpy boolean arrays, in Agent order.
    """
    return [
        _thief_mask(
            thief_position,
            carrying,
            thief_exited,
            painting_position,
            entrance_exit_cell,
            no_communication,
        ),
        _hacker_mask(
            hacker_position,
            holding,
            hacker_exited,
            entrance_exit_cell,
            alarm_zones,
            no_communication,
        ),
        _communicator_mask(no_communication),
    ]


def _thief_mask(
    position: tuple[int, int],
    carrying: bool,
    exited: bool,
    painting_position: tuple[int, int],
    entrance_exit_cell: tuple[int, int],
    no_communication: bool,
) -> np.ndarray:
    """Return the thief's mask over its 10 actions."""
    mask = np.zeros(len(ThiefAction), dtype=bool)

    # An agent that has exited keeps only STAY, a no-op.
    if exited:
        mask[ThiefAction.STAY] = True
        return mask

    for action in MOVES:
        mask[action] = True

    mask[ThiefAction.STEAL] = position == painting_position and not carrying
    mask[ThiefAction.EXIT] = position == entrance_exit_cell

    for action in THIEF_MESSAGES:
        mask[action] = not no_communication

    return mask


def _hacker_mask(
    position: tuple[int, int],
    holding: bool,
    exited: bool,
    entrance_exit_cell: tuple[int, int],
    alarm_zones: Sequence[frozenset[tuple[int, int]]],
    no_communication: bool,
) -> np.ndarray:
    """Return the hacker's mask over its 12 actions."""
    mask = np.zeros(len(HackerAction), dtype=bool)

    # An agent that has exited keeps only STAY, a no-op.
    if exited:
        mask[HackerAction.STAY] = True
        return mask

    # A holding hacker is frozen: it can only keep holding or let go.
    if holding:
        mask[HackerAction.HACK] = True
        mask[HackerAction.RELEASE] = True
        return mask

    for action in MOVES:
        mask[action] = True

    in_zone = any(position in zone for zone in alarm_zones)
    mask[HackerAction.HACK] = in_zone
    mask[HackerAction.TRIP] = in_zone
    mask[HackerAction.EXIT] = position == entrance_exit_cell

    # RELEASE stays masked here: there is nothing to release while not holding.

    for action in HACKER_MESSAGES:
        mask[action] = not no_communication

    return mask


def _communicator_mask(no_communication: bool) -> np.ndarray:
    """Return the communicator's mask over its 10 actions."""
    mask = np.full(len(CommunicatorAction), not no_communication, dtype=bool)
    mask[CommunicatorAction.SILENT] = True

    return mask
