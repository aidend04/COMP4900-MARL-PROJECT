"""
Each agent's action mask, padded to one length for info["action_mask"].
"""

from typing import Sequence

import numpy as np

from heist_env.actions import CommunicatorAction, HackerAction, MOVES, ThiefAction
from heist_env.radio import HACKER_MESSAGES, THIEF_MESSAGES

# masks is last in the import chain: agents <- actions <- radio <- masks, so
# nothing imports masks except the environment.

# Length of every mask in info["action_mask"]: the largest action set, the
# hacker's 12. The codebase stacks the three masks into one array, so they must
# all be the same length (codebase change 10.6).
MASK_LENGTH = max(len(ThiefAction), len(HackerAction), len(CommunicatorAction))


def action_masks(
    *,
    thief_position: tuple[int, int],
    hacker_position: tuple[int, int],
    carrying: bool,
    holding: bool,
    painting_alarm_held: bool,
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
        - STEAL: thief only, on the painting cell, while not carrying, and
          only while the hacker holds the painting's alarm disabled. So the
          team needs the hacker to steal, even with no alarm penalty.
        - EXIT: on the entrance/exit cell, and only once the painting has
          been stolen, for both ground agents. So no agent that follows its
          mask can exit early. The hacker cannot see the carrying flag, but
          it does not need to: the mask is applied for it.
        - HACK to start holding: hacker only, inside an alarm zone.
        - While holding, the hacker's only actions are HACK and RELEASE.
        - TRIP: hacker only, inside an alarm zone, while not holding.
        - A holding hacker or an agent that has exited cannot transmit.
        - An agent that has exited keeps only STAY, a no-op, so its mask is
          never empty.
        - no_communication switch: every message action is masked, so the
          communicator can only choose SILENT.

    The masks have different lengths (10, 12, 10). The environment passes them
    through pad_masks before they go in info["action_mask"], because the
    codebase stacks them into one array (see pad_masks).

    Parameters:
        thief_position: (row, col) of the thief.
        hacker_position: (row, col) of the hacker.
        carrying: Whether the thief carries the painting. It stays True
            after the thief exits, so it also means "the painting has been
            stolen" for the hacker's EXIT.
        holding: Whether the hacker is holding an alarm disabled.
        painting_alarm_held: Whether the alarm it holds is the painting's
            (Alarms.held == PAINTING_ALARM).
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
            painting_alarm_held,
            thief_exited,
            painting_position,
            entrance_exit_cell,
            no_communication,
        ),
        _hacker_mask(
            hacker_position,
            holding,
            hacker_exited,
            carrying,
            entrance_exit_cell,
            alarm_zones,
            no_communication,
        ),
        _communicator_mask(no_communication),
    ]


def pad_masks(
    masks: Sequence[np.ndarray], length: int = MASK_LENGTH
) -> list[np.ndarray]:
    """
    Return the masks padded with False on the end to the same length, for
    info["action_mask"] (codebase change 10.6).

    Why: the codebase's ac/train.py calls np.stack(info["action_mask"]), which
    needs every mask the same length. The extra entries are False, so they
    never point at a valid action. ac/model.py then cuts each mask back to its
    agent's own number of actions before applying it to that agent's logits.

    Example: the thief's 10 entries come back as those 10, then 2 False.

    Parameters:
        masks: The masks from action_masks, in Agent order.
        length: The length to pad to. Defaults to MASK_LENGTH, the hacker's 12.

    Returns:
        A list of new boolean arrays, each of the given length, in the same
        order. The masks passed in are not changed.
    """
    # Padding can only add entries. A mask longer than the target would have to
    # lose real actions, so stop with an error instead.
    for mask in masks:
        if len(mask) > length:
            raise ValueError(
                f"A mask of length {len(mask)} is longer than the length {length}."
            )

    # np.pad builds a new array: the mask's own entries first, then enough
    # False entries on the end (and none at the start) to reach `length`.
    return [
        np.pad(mask, (0, length - len(mask)), constant_values=False) for mask in masks
    ]


def _thief_mask(
    position: tuple[int, int],
    carrying: bool,
    painting_alarm_held: bool,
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

    # STEAL needs the hacker to hold the painting's alarm, so the hacker is
    # needed even when setting off an alarm costs nothing.
    mask[ThiefAction.STEAL] = (
        position == painting_position and not carrying and painting_alarm_held
    )

    # EXIT only after the steal, so the thief can never exit early.
    mask[ThiefAction.EXIT] = position == entrance_exit_cell and carrying

    for action in THIEF_MESSAGES:
        mask[action] = not no_communication

    return mask


def _hacker_mask(
    position: tuple[int, int],
    holding: bool,
    exited: bool,
    painting_stolen: bool,
    entrance_exit_cell: tuple[int, int],
    alarm_zones: Sequence[frozenset[tuple[int, int]]],
    no_communication: bool,
) -> np.ndarray:
    """
    Return the hacker's mask over its 12 actions. painting_stolen is whether
    the thief has stolen the painting, which EXIT needs.
    """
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

    # EXIT only after the steal, like the thief's. The hacker's observation has
    # no carrying flag, so this mask is the only place it is told.
    mask[HackerAction.EXIT] = position == entrance_exit_cell and painting_stolen

    # RELEASE stays masked here: there is nothing to release while not holding.

    for action in HACKER_MESSAGES:
        mask[action] = not no_communication

    return mask


def _communicator_mask(no_communication: bool) -> np.ndarray:
    """Return the communicator's mask over its 10 actions."""
    mask = np.full(len(CommunicatorAction), not no_communication, dtype=bool)
    mask[CommunicatorAction.SILENT] = True

    return mask
