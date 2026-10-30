from dataclasses import dataclass
from enum import IntEnum
from types import MappingProxyType
from typing import Optional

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


@dataclass(frozen=True)
class LineResult:
    """
    What the radio delivers in one step (card "Line resolution"): the message
    type each receiver gets on each line, and who sent or lost a message.

    Each receiver gets NONE when nothing arrived on that line, and DROPPED after
    a collision on it. The positions that go with a message are filled in
    separately (card "Message types and coordinate fill"), so only the message
    types are here.

    Requirement 6.5 says a message sent at step t arrives at step t+1, so the
    step function keeps this result until then.

    Attributes:
        thief_receives: What arrives on the thief's line for the thief.
        hacker_receives: What arrives on the hacker's line for the hacker.
        communicator_receives: What arrives for the communicator, one per line:
            (thief line, hacker line).
        sent: Whether each agent transmitted this step, in Agent order.
        dropped: Whether each agent's message was lost in a collision, in Agent
            order.
    """

    thief_receives: Message
    hacker_receives: Message
    communicator_receives: tuple[Message, Message]
    sent: tuple[bool, bool, bool]
    dropped: tuple[bool, bool, bool]


def _ground_message(
    action: int,
    messages: MappingProxyType,
) -> Optional[Message]:
    """
    Return the message a ground agent's action sends, or None if it sends none.

    Parameters:
        action: The agent's action ID this step.
        messages: That agent's report map (THIEF_MESSAGES or HACKER_MESSAGES).

    Returns:
        The Message, or None if the action is not a report.
    """
    return messages.get(action)


def _resolve_line(
    ground_message: Optional[Message],
    communicator_message: Optional[Message],
    full_duplex: bool,
) -> tuple[Message, Message, bool]:
    """
    Resolve one line's transmissions (requirements 6.4 and 6.9).

    Parameters:
        ground_message: The message the ground agent sent this step, or None.
        communicator_message: The message the communicator sent on this line
            this step, or None.
        full_duplex: The full-duplex ablation switch (6.9).

    Returns:
        (what the ground agent receives, what the communicator receives on this
        line, whether the line collided).
    """
    collided = (
        ground_message is not None
        and communicator_message is not None
        and not full_duplex
    )
    if collided:
        return Message.DROPPED, Message.DROPPED, True

    # Compare with None: Message.NONE is 0, so `or` would treat it as missing.
    ground_receives = (
        communicator_message if communicator_message is not None else Message.NONE
    )
    communicator_receives = (
        ground_message if ground_message is not None else Message.NONE
    )
    return ground_receives, communicator_receives, False


def resolve_lines(
    thief_action: int,
    hacker_action: int,
    communicator_action: int,
    full_duplex: bool,
) -> LineResult:
    """
    Resolve this step's transmissions on both lines (step 2 of the step order;
    requirements 6.1 to 6.6 and 6.9).

    Rules:
        - Each ground agent has its own line to the communicator.
        - Both ground agents can transmit in the same step; both are delivered.
        - The communicator transmits to one agent per step (its action picks the
          line, see COMMUNICATOR_MESSAGES); SILENT sends nothing.
        - If a ground agent and the communicator transmit on the same line in
          the same step, both messages on that line are dropped, and both sides
          see DROPPED. With full_duplex on, nothing is ever dropped.
        - Ground agents never hear each other or the other agent's line.

    The action masks already stop a holding hacker or an exited agent from
    transmitting, so this function does not check for them.

    Parameters:
        thief_action: The thief's action ID this step.
        hacker_action: The hacker's action ID this step.
        communicator_action: The communicator's action ID this step.
        full_duplex: The full-duplex ablation switch (6.9).

    Returns:
        A LineResult with what each receiver gets and the sent and dropped flags.
    """
    # Each is a Message, or None if that agent didn't report.
    thief_message = _ground_message(thief_action, THIEF_MESSAGES)
    hacker_message = _ground_message(hacker_action, HACKER_MESSAGES)

    # The communicator's message and whose line it goes on. SILENT isn't in the
    # map, so it gives (None, None).
    communicator_message, communication_line = COMMUNICATOR_MESSAGES.get(
        communicator_action, (None, None)
    )

    thief_receives, communicator_from_thief, thief_collision = _resolve_line(
        thief_message,
        communicator_message if communication_line == Agent.THIEF else None,
        full_duplex,
    )
    hacker_receives, communicator_from_hacker, hacker_collision = _resolve_line(
        hacker_message,
        communicator_message if communication_line == Agent.HACKER else None,
        full_duplex,
    )

    # The communicator transmits on one line only, so at most one collision can
    # involve it: if either line collided, its message was the one lost there.
    return LineResult(
        thief_receives=thief_receives,
        hacker_receives=hacker_receives,
        communicator_receives=(communicator_from_thief, communicator_from_hacker),
        sent=(
            thief_message is not None,
            hacker_message is not None,
            communicator_message is not None,
        ),
        dropped=(
            thief_collision,
            hacker_collision,
            thief_collision or hacker_collision,
        ),
    )


# Later in this file:
#   - Message types and coordinate fill: the environment fills each message's
#     position (see the Communication protocol table in CLAUDE.md). Take
#     "visible alarms" and "guard if visible" as inputs.
