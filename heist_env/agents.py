"""
The agent order every observation, reward, action and mask list uses.
"""

from enum import IntEnum


class Agent(IntEnum):
    """
    The three learning agents, in the order the environment lists them: the
    tuple of observations, the list of rewards and the list of actions all use
    this order.

    The thief and the hacker are the ground agents, on the grid. The
    communicator is off the grid and talks to each ground agent on its own line.
    """

    THIEF = 0
    HACKER = 1
    COMMUNICATOR = 2


# The agents on the grid. Moves, EXIT, the 5x5 window and the radio lines apply
# to these two only.
GROUND_AGENTS = frozenset({Agent.THIEF, Agent.HACKER})
