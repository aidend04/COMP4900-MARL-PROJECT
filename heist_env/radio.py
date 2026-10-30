from enum import IntEnum
from types import MappingProxyType

from heist_env.actions import CommunicatorAction, HackerAction, ThiefAction
from heist_env.agents import Agent

# Imports go one way: agents <- actions <- radio <- masks.


class Message(IntEnum):
    """
    Message types for the message slot in every observation. The values are the
    message IDs fixed in CLAUDE.md and must never change.

    NONE means nothing arrived on the line this step. DROPPED means the ground
    agent and the communicator transmitted on the same line in the same step,
    so both messages were lost.
    """

    NONE = 0
    REPORT_ALARM = 1
    REPORT_GUARD = 2
    REPORT_DONE = 3
    GO_PAINTING = 4
    GO_EXIT = 5
    GO_ALARM = 6
    WAIT = 7
    GUARD_WARNING = 8
    DROPPED = 9


# The message each thief report action sends to the communicator.
THIEF_MESSAGES = MappingProxyType(
    {
        ThiefAction.REPORT_ALARM: Message.REPORT_ALARM,
        ThiefAction.REPORT_GUARD: Message.REPORT_GUARD,
        ThiefAction.REPORT_DONE: Message.REPORT_DONE,
    }
)

# The same for the hacker. Its report IDs (9 to 11) differ from the thief's
# (7 to 9), which is why each agent has its own map.
HACKER_MESSAGES = MappingProxyType(
    {
        HackerAction.REPORT_ALARM: Message.REPORT_ALARM,
        HackerAction.REPORT_GUARD: Message.REPORT_GUARD,
        HackerAction.REPORT_DONE: Message.REPORT_DONE,
    }
)

# The message and the receiving ground agent for each communicator action
# except SILENT. The line resolution uses the receiver to know which line the
# message goes on.
COMMUNICATOR_MESSAGES = MappingProxyType(
    {
        CommunicatorAction.GO_PAINTING_THIEF: (
            Message.GO_PAINTING,
            Agent.THIEF,
        ),
        CommunicatorAction.GO_EXIT_THIEF: (
            Message.GO_EXIT,
            Agent.THIEF,
        ),
        CommunicatorAction.WAIT_THIEF: (
            Message.WAIT,
            Agent.THIEF,
        ),
        CommunicatorAction.GUARD_WARNING_THIEF: (
            Message.GUARD_WARNING,
            Agent.THIEF,
        ),
        CommunicatorAction.GO_PAINTING_HACKER: (
            Message.GO_PAINTING,
            Agent.HACKER,
        ),
        CommunicatorAction.GO_EXIT_HACKER: (
            Message.GO_EXIT,
            Agent.HACKER,
        ),
        CommunicatorAction.WAIT_HACKER: (
            Message.WAIT,
            Agent.HACKER,
        ),
        CommunicatorAction.GUARD_WARNING_HACKER: (
            Message.GUARD_WARNING,
            Agent.HACKER,
        ),
        CommunicatorAction.GO_ALARM_HACKER: (
            Message.GO_ALARM,
            Agent.HACKER,
        ),
    }
)

# Later in this file:
#   - Line resolution: one line per ground agent; a ground agent and the
#     communicator transmitting on the same line in the same step drops both,
#     and both see DROPPED; delivered messages arrive at t+1; sent and dropped
#     counts per agent. The full_duplex switch turns the drop rule off.
#   - Message types and coordinate fill: the environment fills each message's
#     position (see the Communication protocol table in CLAUDE.md). Take
#     "visible alarms" and "guard if visible" as inputs.
