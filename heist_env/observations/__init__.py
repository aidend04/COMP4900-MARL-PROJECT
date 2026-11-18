"""
Every agent's observation and the critics' true state. The code is split into
three modules; import from here, not from them, so callers don't depend on
the split:
    helper: scale_position and message_slot, shared by both.
    actor_obs: the communicator's and the ground agents' observations.
    critic_obs: the true state for the critics.
"""

from heist_env.observations.actor_obs import (
    GROUND_CHANNELS,
    GROUND_SCALARS,
    communicator_observation,
    ground_observation,
    ground_window,
)
from heist_env.observations.critic_obs import (
    QUEUE_SLOT,
    STATE_CHANNELS,
    STATE_MESSAGE_SLOTS,
    STATE_SCALARS,
    true_state,
    true_state_size,
)
from heist_env.observations.helper import (
    MESSAGE_SLOT_SIZE,
    PAYLOAD,
    LineMessage,
    message_slot,
    scale_position,
)

__all__ = [
    "GROUND_CHANNELS",
    "GROUND_SCALARS",
    "LineMessage",
    "MESSAGE_SLOT_SIZE",
    "PAYLOAD",
    "QUEUE_SLOT",
    "STATE_CHANNELS",
    "STATE_MESSAGE_SLOTS",
    "STATE_SCALARS",
    "communicator_observation",
    "ground_observation",
    "ground_window",
    "message_slot",
    "scale_position",
    "true_state",
    "true_state_size",
]
