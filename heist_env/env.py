from collections.abc import Mapping, Sequence
from gymnasium import spaces
from typing import Optional

import gymnasium as gym
import numpy as np

from heist_env.actions import CommunicatorAction, HackerAction, ThiefAction
from heist_env.agents import Agent
from heist_env.comm_map import CHANNELS
from heist_env.observations import GROUND_CHANNELS, GROUND_SCALARS, MESSAGE_SLOT_SIZE


class HeistEnv(gym.Env):
    """
    The heist environment: a thief, a hacker and a communicator against a
    scripted guard (see CLAUDE.md).

    gym.make passes every key in configs/env/heist.yaml except name and
    time_limit as a keyword argument, so each argument below is named after
    its config key. A missing or misspelled key raises a TypeError at gym.make.

    Every list in the agents' order (thief, hacker, communicator): the
    observations, the rewards, the actions and info["action_mask"].

    Attributes:
        n_agents: 3. The codebase's wrappers read it.
        action_space: One Discrete per agent, sized by its action enum.
        observation_space: One Tuple per agent of three float32 Boxes in
            [0, 1]: (grid, scalars, message slots), see "Observation layout"
            in CLAUDE.md.
    """

    def __init__(
        self,
        *,
        map: Optional[str],
        min_map_size: Sequence[int],
        max_map_size: Sequence[int],
        max_wall_density: float,
        map_generation_attempts: int,
        painting_min_distance: int,
        n_max_hall_alarms: int,
        alarm_radius_small: int,
        alarm_radius_large: int,
        alarm_radius_max_side: int,
        guard_spawn_min_distance: int,
        guard_sight_radius: int,
        guard_search_pace: Sequence[int],
        ground_observation_window: int,
        t_max_cells_multiplier: int,
        t_max_leeway_divisor: int,
        step_cost: float,
        rewards: Mapping[str, float],
        no_communication: bool,
        full_duplex: bool,
        render_mode: Optional[str] = None,
    ) -> None:
        """
        Store the config and build the action and observation spaces. The map
        is built in reset, which is the only place a seed arrives.

        Hydra passes lists as ListConfig, so the sizes and the search pace are
        stored as tuples.
        """
        super().__init__()

        self.map = map

        self.min_map_size = tuple(min_map_size)
        self.max_map_size = tuple(max_map_size)

        self.max_wall_density = max_wall_density

        self.map_generation_attempts = map_generation_attempts

        self.painting_min_distance = painting_min_distance

        self.n_max_hall_alarms = n_max_hall_alarms

        self.alarm_radius_small = alarm_radius_small
        self.alarm_radius_large = alarm_radius_large
        self.alarm_radius_max_side = alarm_radius_max_side

        self.guard_spawn_min_distance = guard_spawn_min_distance
        self.guard_sight_radius = guard_sight_radius
        self.guard_search_pace = tuple(guard_search_pace)

        self.ground_observation_window = ground_observation_window

        self.t_max_cells_multiplier = t_max_cells_multiplier
        self.t_max_leeway_divisor = t_max_leeway_divisor

        self.step_cost = step_cost

        # Read as rewards["win"], which works on a dict and on Hydra's DictConfig.
        self.rewards = rewards

        self.no_communication = no_communication
        self.full_duplex = full_duplex

        self.render_mode = render_mode

        self.n_agents = len(Agent)
        self.action_space = spaces.Tuple(
            [
                spaces.Discrete(len(ThiefAction)),
                spaces.Discrete(len(HackerAction)),
                spaces.Discrete(len(CommunicatorAction)),
            ]
        )

        # Each agent gets its own Boxes, since a Box keeps its own sampling rng.
        self.observation_space = spaces.Tuple(
            (
                self._ground_space(),
                self._ground_space(),
                self._communicator_space(),
            )
        )

    def _ground_space(self) -> spaces.Tuple:
        """
        Return a ground agent's observation space: the window, the scalars and
        its one message slot.
        """
        window = spaces.Box(
            low=0,
            high=1,
            shape=(
                len(GROUND_CHANNELS),
                self.ground_observation_window,
                self.ground_observation_window,
            ),
            dtype=np.float32,
        )

        scalars = spaces.Box(
            low=0,
            high=1,
            shape=(len(GROUND_SCALARS),),
            dtype=np.float32,
        )

        message = spaces.Box(
            low=0,
            high=1,
            shape=(MESSAGE_SLOT_SIZE,),
            dtype=np.float32,
        )

        return spaces.Tuple((window, scalars, message))

    def _communicator_space(self) -> spaces.Tuple:
        """
        Return the communicator's observation space: the padded frame's
        channels, tau, and one message slot per line (thief, then hacker).
        """
        # max_map_size is (width, height), but arrays are (height, width).
        width, height = self.max_map_size
        grid = spaces.Box(
            low=0,
            high=1,
            shape=(len(CHANNELS), height, width),
            dtype=np.float32,
        )

        # The communicator's only scalar is tau.
        scalars = spaces.Box(low=0, high=1, shape=(1,), dtype=np.float32)

        messages = spaces.Box(
            low=0,
            high=1,
            shape=(2, MESSAGE_SLOT_SIZE),
            dtype=np.float32,
        )

        return spaces.Tuple((grid, scalars, messages))

    def reset(self, *, seed=None, options=None):
        raise NotImplementedError("Reset method is not implemented yet.")

    def step(self, action):
        raise NotImplementedError("Step method is not implemented yet.")
