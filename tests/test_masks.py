import numpy as np
import pytest

from heist_env.actions import CommunicatorAction, HackerAction, MOVES, ThiefAction
from heist_env.agents import Agent
from heist_env.masks import MASK_LENGTH, action_masks, pad_masks
from heist_env.radio import HACKER_MESSAGES, THIEF_MESSAGES

PAINTING = (5, 5)
EXIT = (0, 1)

# The painting's alarm zone with r = 1: the 3x3 square around the painting.
PAINTING_ZONE = frozenset(
    (PAINTING[0] + d_row, PAINTING[1] + d_col)
    for d_row in (-1, 0, 1)
    for d_col in (-1, 0, 1)
)

# Both ground agents on plain floor away from the painting, exit and zone.
DEFAULTS = dict(
    thief_position=(8, 8),
    hacker_position=(8, 2),
    carrying=False,
    holding=False,
    painting_alarm_held=False,
    thief_exited=False,
    hacker_exited=False,
    painting_position=PAINTING,
    entrance_exit_cell=EXIT,
    alarm_zones=(PAINTING_ZONE,),
    no_communication=False,
)


def masks(**changes):
    """
    Return the three masks for the default situation with some inputs changed.

    Parameters:
        changes: The action_masks inputs to change from DEFAULTS.

    Returns:
        list: The thief's, hacker's and communicator's masks.
    """
    return action_masks(**{**DEFAULTS, **changes})


def valid(mask, actions):
    """
    Return the set of valid actions in a mask, as members of the action enum.

    Parameters:
        mask: One agent's boolean mask.
        actions: That agent's action enum.

    Returns:
        set: The actions the mask allows.
    """
    return {actions(i) for i in np.flatnonzero(mask)}


def test_masks_have_one_entry_per_action_in_agent_order():
    """
    Test that action_masks returns three boolean arrays in Agent order, with 10,
    12 and 10 entries.
    """
    result = masks()

    assert [m.shape for m in result] == [(10,), (12,), (10,)]
    assert all(m.dtype == bool for m in result)
    assert len(result[Agent.HACKER]) == len(HackerAction)


def test_moves_are_never_masked():
    """
    Test that UP, DOWN, LEFT, RIGHT and STAY are valid even next to a wall,
    since moving into a wall leaves the agent where it is.
    """
    # (0, 0) is a corner, so two of the moves walk into the border.
    thief, hacker, _ = masks(thief_position=(0, 0), hacker_position=(0, 0))

    for action in MOVES:
        assert thief[action] and hacker[action]


def test_default_situation():
    """
    Test the masks away from the painting, exit and zones: moves and reports for
    both ground agents, and every communicator action.
    """
    thief, hacker, communicator = masks()

    assert valid(thief, ThiefAction) == set(MOVES) | set(THIEF_MESSAGES)
    assert valid(hacker, HackerAction) == set(MOVES) | set(HACKER_MESSAGES)
    assert communicator.all()


# The hacker holding the painting's alarm, which STEAL needs.
PAINTING_HELD = dict(holding=True, painting_alarm_held=True)


def test_steal_only_for_the_thief_on_the_painting_while_not_carrying():
    """
    Test that STEAL is valid only when the thief is on the painting cell, is
    not already carrying it, and the hacker holds the painting's alarm.
    """
    assert not masks(**PAINTING_HELD)[Agent.THIEF][ThiefAction.STEAL]
    assert masks(thief_position=PAINTING, **PAINTING_HELD)[Agent.THIEF][
        ThiefAction.STEAL
    ]
    assert not masks(thief_position=PAINTING, carrying=True, **PAINTING_HELD)[
        Agent.THIEF
    ][ThiefAction.STEAL]


@pytest.mark.parametrize(
    "hold",
    [
        dict(holding=False, painting_alarm_held=False),
        dict(holding=True, painting_alarm_held=False),
    ],
    ids=["no-hold", "hall-alarm-held"],
)
def test_steal_needs_the_painting_alarm_held(hold):
    """
    Test that STEAL is masked on the painting cell unless the hacker holds the
    painting's alarm: with no hold, or with a hall alarm held instead.
    """
    thief = masks(thief_position=PAINTING, **hold)[Agent.THIEF]

    assert not thief[ThiefAction.STEAL]


def test_exit_only_on_the_exit_cell_after_the_steal():
    """
    Test that EXIT is valid only on the exit cell and only once the painting
    has been stolen, for both ground agents.
    """
    on_exit = dict(thief_position=EXIT, hacker_position=EXIT)

    # Off the exit cell: never, before or after the steal.
    for carrying in (False, True):
        thief, hacker, _ = masks(carrying=carrying)
        assert not thief[ThiefAction.EXIT] and not hacker[HackerAction.EXIT]

    # On the exit cell before the steal (where both agents start): masked.
    thief, hacker, _ = masks(**on_exit)
    assert not thief[ThiefAction.EXIT] and not hacker[HackerAction.EXIT]

    # On the exit cell after the steal: valid.
    thief, hacker, _ = masks(**on_exit, carrying=True)
    assert thief[ThiefAction.EXIT] and hacker[HackerAction.EXIT]


def test_each_agent_needs_its_own_cell_to_exit():
    """
    Test that after the steal each agent's EXIT follows its own position: the
    one on the exit cell can leave, the other cannot.
    """
    thief, hacker, _ = masks(thief_position=EXIT, carrying=True)
    assert thief[ThiefAction.EXIT] and not hacker[HackerAction.EXIT]

    thief, hacker, _ = masks(hacker_position=EXIT, carrying=True)
    assert not thief[ThiefAction.EXIT] and hacker[HackerAction.EXIT]


def test_the_hacker_can_exit_after_the_thief_has_left():
    """
    Test that once the thief has exited with the painting (carrying stays
    True), the hacker on the exit cell can still use EXIT.
    """
    _, hacker, _ = masks(hacker_position=EXIT, carrying=True, thief_exited=True)

    assert hacker[HackerAction.EXIT]


def test_hack_and_trip_only_inside_an_alarm_zone():
    """
    Test that the hacker's HACK and TRIP are valid only inside an alarm zone,
    and TRIP only while not holding.
    """
    outside = masks()[Agent.HACKER]
    assert not outside[HackerAction.HACK] and not outside[HackerAction.TRIP]

    # (4, 4) is the corner of the painting's 3x3 zone.
    inside = masks(hacker_position=(4, 4))[Agent.HACKER]
    assert inside[HackerAction.HACK] and inside[HackerAction.TRIP]

    holding = masks(hacker_position=(4, 4), holding=True)[Agent.HACKER]
    assert not holding[HackerAction.TRIP]


def test_hack_and_trip_work_in_any_alarm_zone():
    """
    Test that a hall alarm's zone counts as well as the painting's.
    """
    hall_zone = frozenset({(8, 1), (8, 2), (8, 3)})
    hacker = masks(alarm_zones=(PAINTING_ZONE, hall_zone))[Agent.HACKER]

    assert hacker[HackerAction.HACK] and hacker[HackerAction.TRIP]


def test_release_only_while_holding():
    """
    Test that RELEASE is masked while the hacker is not holding, since there is
    nothing to release.
    """
    assert not masks(hacker_position=(4, 4))[Agent.HACKER][HackerAction.RELEASE]


def test_a_holding_hacker_can_only_hack_or_release():
    """
    Test that while the hacker holds an alarm, its only valid actions are HACK
    and RELEASE: no moves, no TRIP, no EXIT and no messages.
    """
    hacker = masks(hacker_position=(4, 4), holding=True)[Agent.HACKER]

    assert valid(hacker, HackerAction) == {HackerAction.HACK, HackerAction.RELEASE}


@pytest.mark.parametrize(
    "agent, actions, exited",
    [
        (Agent.THIEF, ThiefAction, "thief_exited"),
        (Agent.HACKER, HackerAction, "hacker_exited"),
    ],
    ids=["thief", "hacker"],
)
def test_an_exited_agent_cannot_move_or_transmit(agent, actions, exited):
    """
    Test that a ground agent that has exited after the steal can no longer move
    or use the radio. It keeps only STAY, a no-op, so its mask is never empty.
    """
    mask = masks(carrying=True, **{exited: True})[agent]

    assert valid(mask, actions) == {actions.STAY}


def test_no_communication_masks_every_message_action():
    """
    Test that with the no_communication switch on, every REPORT_* action is
    masked and the communicator can only choose SILENT.
    """
    thief, hacker, communicator = masks(no_communication=True)

    assert not any(thief[a] for a in THIEF_MESSAGES)
    assert not any(hacker[a] for a in HACKER_MESSAGES)
    assert valid(communicator, CommunicatorAction) == {CommunicatorAction.SILENT}

    # Moves are unaffected.
    assert all(thief[a] and hacker[a] for a in MOVES)


# Padding for the codebase (change 10.6)


def test_mask_length_is_the_largest_action_set():
    """
    Test that masks are padded to 12, the hacker's action count, the largest
    of the three.
    """
    assert MASK_LENGTH == len(HackerAction) == 12


def test_pad_masks_makes_every_mask_the_same_length():
    """
    Test that the thief's and communicator's 10 entries and the hacker's 12
    all come back 12 long, as booleans, so np.stack can join them.
    """
    padded = pad_masks(masks())

    assert [len(mask) for mask in padded] == [12, 12, 12]
    assert all(mask.dtype == bool for mask in padded)
    assert np.stack(padded).shape == (3, 12)


@pytest.mark.parametrize(
    "changes",
    [
        {},
        {"thief_position": PAINTING, **PAINTING_HELD},
        {"holding": True},
        {"no_communication": True},
    ],
    ids=["default", "thief-on-painting", "holding", "no-communication"],
)
def test_pad_masks_keeps_every_real_entry_and_pads_with_false(changes):
    """
    Test that each padded mask starts with the agent's own mask unchanged and
    ends in False, so the padding never points at a valid action.
    """
    original = masks(**changes)

    padded = pad_masks(original)

    for mask, own in zip(padded, original):
        assert np.array_equal(mask[: len(own)], own)
        assert not mask[len(own) :].any()


def test_pad_masks_does_not_change_its_input():
    """
    Test that the masks passed in keep their own lengths and values: padding
    builds new arrays.
    """
    original = masks()
    copies = [mask.copy() for mask in original]

    padded = pad_masks(original)

    assert [len(mask) for mask in original] == [10, 12, 10]
    for mask, copy, new in zip(original, copies, padded):
        assert np.array_equal(mask, copy)
        assert new is not mask


def test_pad_masks_to_another_length():
    """
    Test that the length can be set: a mask of 3 padded to 5 gains 2 False.
    """
    (padded,) = pad_masks([np.array([True, False, True])], length=5)

    assert padded.tolist() == [True, False, True, False, False]


def test_pad_masks_rejects_a_mask_longer_than_the_length():
    """
    Test that padding never cuts real actions off: a mask longer than the
    length is an error.
    """
    with pytest.raises(ValueError, match="longer"):
        pad_masks([np.ones(13, dtype=bool)])
