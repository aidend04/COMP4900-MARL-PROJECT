"""
Heist change 10.16: a gate that stops a training run once it is good enough.

A curriculum stage should move on when the team has learned the stage, not
after a fixed number of steps: the longer a run trains past that point, the
harder its habits are to undo in the next stage. The gate watches the
episodes a run finishes and says when every condition holds on average over
the last `window` environment steps.

The config's algorithm.stop_when holds the gate's settings (null, the
default, means no gate):

    stop_when:
      window: 1.0e+6       # environment steps the means are taken over
      min_steps: 2.0e+6    # the gate cannot pass before this many steps
      conditions:
        - {metric: heist/win, at_least: 0.95}
        - {metric: heist/caught, at_most: 0.02}

A metric is a key of a finished episode's info, as the rollout collects it:
the heist/ keys from heist_env/metrics.py (heist/win, heist/steal, ...) or the
codebase's own (episode_returns, episode_length). The mean of heist/win over
the window is the win rate, the number the CSV logs as heist/mean_win.
"""

from collections import deque

import numpy as np


class Gate:
    """
    Tracks finished episodes over a sliding window of environment steps and
    tests the conditions on their means.

    ac/train.py's main calls add after every rollout, then passed. One rollout
    is one entry: the step count when it ended, how many episodes it
    finished, and the sum of each watched metric over those episodes. Keeping
    sums and counts (not one mean per rollout) makes the window's mean the
    mean over episodes, however many each rollout finished.
    """

    def __init__(self, window, min_steps, conditions):
        """
        Parameters:
            window: Environment steps the means are taken over. Above 0.
            min_steps: The gate cannot pass before this many environment
                steps. 0 or more.
            conditions: A list of dicts, each with "metric" and exactly one
                of "at_least" and "at_most". At least one condition.

        Raises:
            ValueError: If a setting is outside its range, there is no
                condition, or a condition does not have exactly one bound.
        """
        if window <= 0:
            raise ValueError(f"stop_when.window must be above 0, got {window}")
        if min_steps < 0:
            raise ValueError(f"stop_when.min_steps must be 0 or more, got {min_steps}")
        if len(conditions) == 0:
            raise ValueError("stop_when.conditions must hold at least one condition")

        self.window = window
        self.min_steps = min_steps

        # One (metric, bound name, bound) tuple per condition.
        self.conditions = []
        for condition in conditions:
            bounds = [name for name in ("at_least", "at_most") if name in condition]
            if "metric" not in condition or len(bounds) != 1:
                raise ValueError(
                    "Each stop_when condition needs a metric and exactly one of "
                    f"at_least and at_most, got {dict(condition)}"
                )
            self.conditions.append(
                (condition["metric"], bounds[0], float(condition[bounds[0]]))
            )

        # The metrics to keep sums for, each once, in the conditions' order.
        self.metrics = list(dict.fromkeys(metric for metric, _, _ in self.conditions))

        # One (step, episodes, sums) entry per rollout, oldest first, where
        # sums maps each metric to its sum over that rollout's episodes.
        self.rollouts = deque()

    def add(self, step, episodes):
        """
        Record the episodes one rollout finished.

        Parameters:
            step: The run's environment-step count when the rollout ended.
            episodes: The finished episodes' info dicts (the rollout's infos
                list, before main appends the update's metrics to it). Each
                must hold every metric in self.metrics. A value may be a
                number or an array (episode_returns is one value per agent):
                sum it, as the logger does.

        Raises:
            KeyError: If an episode is missing a metric, naming the metric.
        """
        sums = {metric: 0.0 for metric in self.metrics}
        for episode in episodes:
            for metric in self.metrics:
                # A typo in the config stops the run on its first rollout,
                # rather than leaving a gate that can never pass.
                if metric not in episode:
                    raise KeyError(
                        f"stop_when metric {metric!r} is not in a finished "
                        f"episode's info. It has: {sorted(episode)}"
                    )
                sums[metric] += float(np.sum(episode[metric]))
        self.rollouts.append((step, len(episodes), sums))

    def means(self, step):
        """
        Return each metric's mean over the episodes finished in the last
        `window` environment steps, and forget the rollouts older than that.

        Parameters:
            step: The run's current environment-step count.

        Returns:
            dict: metric -> mean, or None when the window holds no episode.
        """
        # Forget the rollouts that ended at or before the window's start.
        while self.rollouts and self.rollouts[0][0] <= step - self.window:
            self.rollouts.popleft()

        total_count = sum(count for _, count, _ in self.rollouts)
        if total_count == 0:
            return None

        total_sums = {metric: 0.0 for metric in self.metrics}
        for _, _, sums in self.rollouts:
            for metric, metric_sum in sums.items():
                total_sums[metric] += metric_sum
        return {metric: total_sums[metric] / total_count for metric in self.metrics}

    def passed(self, step):
        """
        Say whether the run can stop: enough steps have run and every
        condition holds on the window's means.

        Parameters:
            step: The run's current environment-step count.

        Returns:
            bool: True only when step is at least min_steps and at least
            window (so the window is full), the window holds at least one
            episode, and every condition holds.
        """
        if step < self.min_steps or step < self.window:
            return False
        means = self.means(step)
        if means is None:
            return False
        for metric, bound, value in self.conditions:
            if bound == "at_least":
                if means[metric] < value:
                    return False
            elif bound == "at_most":
                if means[metric] > value:
                    return False
        return True
