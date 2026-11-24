"""
Episode metrics for the codebase's training log (card "Episode metrics").

On an episode's last step, HeistEnv puts the episode's metrics in
info["metrics"] as a dict (see HeistEnv._metrics). The codebase's logger
(squash_info in codebase/marlbase/utils/loggers.py) can't log that: it averages
every key of a finished episode's info over the episodes in a logging window,
which only works for plain numbers. A dict, the outcome string, the true state
vector and the action masks would crash it or fill the CSV with meaningless
columns.

HeistMetrics wraps the environment for training only. On the last step it
swaps info["metrics"] for flat numbers under "heist/..." keys and drops the
state and the masks, which nothing reads once the episode is over. Every other
step's info is left alone, and so is gym.make("Heist-v0"): the config's
`wrappers` list adds this wrapper (codebase change 10.9).

Every key is present in every episode, because the CSV logger writes its
column names once, from the first row. So rates and averages are kept as
counts that average well, and the ratios are worked out from the CSV:
    win rate            mean of heist/win (likewise caught, timeout, early_exit)
    steal rate          mean of heist/steal
    steps to win        mean of heist/win_steps / mean of heist/win
    drop rate (agent)   mean of heist/<agent>_dropped / mean of heist/<agent>_sent
    mean hold length    mean of heist/hold_steps / mean of heist/holds
    unshaped return     mean of agent0/episode_returns - mean of heist/shaping
    share of catches    mean of heist/hacker_caught_holding (or another catch
                        key) / mean of heist/caught
"""

from collections.abc import Mapping
from typing import Any

import gymnasium as gym

from heist_env.agents import Agent
from heist_env.env import CATCH_KEYS
from heist_env.radio import MESSAGE_COUNT_KEYS

# Prefix for every metric key, so the Heist columns sort together in the CSV.
PREFIX = "heist/"

# The episode outcomes, as HeistEnv._metrics names them. Each becomes a 0 or 1
# key, so its mean over episodes is that outcome's rate.
OUTCOMES = ("win", "caught", "timeout", "early_exit")

# info keys that are only useful while the episode runs. They are dropped from
# the last step's info so the logger doesn't average them.
IN_EPISODE_KEYS = ("state", "action_mask")


def flatten_metrics(metrics: Mapping[str, Any]) -> dict[str, float]:
    """
    Turn one episode's info["metrics"] into flat numbers for the logger, all
    under PREFIX. The same keys come back for every episode.

    Keys (agents are thief, hacker, communicator, in Agent order):
        win, caught, timeout, early_exit: 1.0 for this episode's outcome,
            0.0 for the other three.
        win_steps: the steps the win took (metrics["steps_to_win"]), or 0.0
            when the episode was not a win.
        alarm_trips: thief alerts over the episode.
        trip_count: hacker TRIPs that acted.
        <agent>_sent, <agent>_dropped: that agent's messages sent and dropped.
        holds: how many times the hacker held an alarm.
        hold_steps: the total steps of all those holds.
        shaping: the reward-shaping bonus summed over the episode (0.0 when
            shaping is off). Subtract it from the return to get the
            unshaped return.
        steal: 1.0 if the thief took the painting this episode, else 0.0.
        thief_report_alarm, ..., comm_go_alarm_hacker: how many times each
            message was sent, dropped or not (MESSAGE_COUNT_KEYS: the sender,
            then the action's name).
        thief_caught, hacker_caught, hacker_caught_holding,
            thief_caught_carrying, caught_guard_searching: 1.0 or 0.0, who the
            guard caught and how (CATCH_KEYS; see HeistEnv._metrics).

    Parameters:
        metrics: info["metrics"] from the episode's last step.

    Returns:
        A dict from key (with PREFIX) to a float.
    """
    flat = {}

    # The outcome: 1.0 on the one that happened, 0.0 on the other three, so
    # the mean over episodes is each outcome's rate.
    for outcome in OUTCOMES:
        flat[PREFIX + outcome] = float(metrics["outcome"] == outcome)

    # Steps to win, or 0.0 on any other outcome (steps_to_win is None then).
    # Divided by the mean of heist/win, this gives the average steps to win.
    steps_to_win = metrics["steps_to_win"]
    flat[PREFIX + "win_steps"] = float(steps_to_win if steps_to_win is not None else 0)

    flat[PREFIX + "alarm_trips"] = float(metrics["alarm_trips"])
    flat[PREFIX + "trip_count"] = float(metrics["trip_count"])

    # Messages sent and dropped, one pair of keys per agent. The lists are in
    # Agent order, so zip pairs each agent with its own counts.
    for agent, sent, dropped in zip(
        Agent, metrics["messages_sent"], metrics["messages_dropped"]
    ):
        name = agent.name.lower()
        flat[PREFIX + f"{name}_sent"] = float(sent)
        flat[PREFIX + f"{name}_dropped"] = float(dropped)

    # The hacker's holds: how many, and how many steps they lasted in total.
    # An episode with no holds gives 0.0 for both.
    flat[PREFIX + "holds"] = float(len(metrics["hold_lengths"]))
    flat[PREFIX + "hold_steps"] = float(sum(metrics["hold_lengths"]))

    # The reward-shaping bonus the episode's rewards include, so a shaped run's
    # return can be compared with an unshaped one.
    flat[PREFIX + "shaping"] = float(metrics["shaping"])

    # Whether the painting was stolen: its mean is the steal rate, the first
    # sign of progress before any win.
    flat[PREFIX + "steal"] = float(metrics["stolen"])

    # How many times each message was sent, one key per message. The mean over
    # episodes is that message's count per episode.
    for key in MESSAGE_COUNT_KEYS:
        flat[PREFIX + key] = float(metrics["message_counts"][key])

    # Who the guard caught and how: 1.0 or 0.0 each, so the mean over episodes
    # is a rate over all episodes. Divide by the mean of heist/caught for the
    # share of catches.
    for key in CATCH_KEYS:
        flat[PREFIX + key] = float(metrics[key])

    return flat


class HeistMetrics(gym.Wrapper):
    """
    Wraps HeistEnv for the codebase's training runs: on an episode's last step,
    info["metrics"] becomes flat numbers (flatten_metrics) and the state and
    action masks are dropped, so the codebase's CSV logger can average them.
    """

    def step(self, action):
        """
        Step the environment, and flatten the metrics on the episode's last
        step. Other steps pass through unchanged.

        Parameters:
            action: One action per agent, in Agent order.

        Returns:
            (observations, rewards, terminated, truncated, info), as from
            HeistEnv.step.
        """
        observation, rewards, terminated, truncated, info = self.env.step(action)

        # Only the episode's last step has "metrics". Swap the dict for flat
        # numbers, and drop the state and masks, which the logger can't use.
        if "metrics" in info:
            metrics = info.pop("metrics")
            info.update(flatten_metrics(metrics))
            for key in IN_EPISODE_KEYS:
                info.pop(key, None)

        return observation, rewards, terminated, truncated, info
