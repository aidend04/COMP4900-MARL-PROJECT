from collections.abc import Mapping, Sequence
from gymnasium import spaces
from typing import Optional
from math import ceil

import gymnasium as gym
import numpy as np

from heist_env.actions import CommunicatorAction, HackerAction, ThiefAction
from heist_env.agents import Agent
from heist_env.alarms import Alarms, alarm_radius
from heist_env.comm_map import CHANNELS, CommunicatorMap
from heist_env.guard import spawn_guard, Guard
from heist_env.grid_map import load_baseline_map, load_map, GridMap
from heist_env.map_generator import generate_map
from heist_env.masks import action_masks
from heist_env.observations import (
    GROUND_CHANNELS,
    GROUND_SCALARS,
    MESSAGE_SLOT_SIZE,
    communicator_observation,
    ground_observation,
    true_state,
)
from heist_env.tiles import Tile, WALKABLE_TILES
from heist_env.radio import Message


class HeistEnv(gym.Env):
    """
    The heist environment: a thief, a hacker and a communicator against a
    scripted guard (see CLAUDE.md).

    gym.make passes every key in configs/env/heist.yaml except name and
    time_limit as a keyword argument, so each argument below is named after
    its config key. A missing or misspelled key raises a TypeError at gym.make.

    Every list in the agents' order (thief, hacker, communicator): the
    observations, the rewards, the actions and info["action_mask"].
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
        """
        Reset the environment for a new episode.
        """
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        self.grid_map = self._get_map()
        self.alarms = self._setup_alarms()

        self._place_agents_and_guard()

        self.comm_map = self._make_communicator_map()

        self._set_episode_values()

        first_obs = self._make_first_observations()

        info = self._make_info()

        return first_obs, info

    def _get_map(self) -> GridMap:
        """
        Return a map for the episode. If self.map is None, generate a random
        map with the given parameters. Otherwise, load the map from the file
        path in self.map.

        Returns:
            A GridMap object representing the map for the episode.
        """
        if self.map is None:
            # Generate a new map
            grid_map = generate_map(
                seed=int(self.rng.integers(2**32)),
                painting_min_distance=self.painting_min_distance,
                min_map_size=self.min_map_size,
                max_map_size=self.max_map_size,
                n_max_hall_alarms=self.n_max_hall_alarms,
                guard_spawn_min_distance=self.guard_spawn_min_distance,
                alarm_radius_small=self.alarm_radius_small,
                alarm_radius_large=self.alarm_radius_large,
                alarm_radius_max_side=self.alarm_radius_max_side,
                max_wall_density=self.max_wall_density,
                map_generation_attempts=self.map_generation_attempts,
            )
        elif self.map == "baseline":
            # Load the baseline map
            grid_map = load_baseline_map(
                painting_min_distance=self.painting_min_distance,
                min_map_size=self.min_map_size,
                max_map_size=self.max_map_size,
                n_max_hall_alarms=self.n_max_hall_alarms,
            )
        else:
            # Load the map from the given file path
            grid_map = load_map(
                self.map,
                painting_min_distance=self.painting_min_distance,
                min_map_size=self.min_map_size,
                max_map_size=self.max_map_size,
                n_max_hall_alarms=self.n_max_hall_alarms,
            )

        return grid_map

    def _setup_alarms(self) -> Alarms:
        """
        Set up the alarms for the episode. Calculate the zone radius from the map size
        Make the alarms object. All alarms start ARMED

        Returns:
            An Alarms object representing the alarms for the episode.
        """

        # Calculate the zone radius from the map size
        height, width = self.grid_map.grid.shape
        zone_radius = alarm_radius(
            width,
            height,
            small=self.alarm_radius_small,
            large=self.alarm_radius_large,
            max_side=self.alarm_radius_max_side,
        )

        alarms = Alarms(
            grid_map=self.grid_map,
            radius=zone_radius,
        )

        return alarms

    def _place_agents_and_guard(self):
        """
        Place the agents and the guard on the map.
        The thief and the hacker start on the entrance cell.
        The guard starts on its spawn cell. The baseline map gives a fixed cell.
        Other maps give a random cell from self.np_random.
        The guard starts with an empty queue.

        Parameters:
            grid_map: The GridMap object representing the map for the episode.
        """
        # Place the thief and the hacker on the entrance cell
        self.thief_position = self.grid_map.entrance
        self.hacker_position = self.grid_map.entrance

        # Place the guard on its spawn cell
        guard_start = spawn_guard(
            self.rng,
            self.grid_map,
            self.guard_spawn_min_distance,
        )
        self.guard = Guard(guard_start, self.guard_search_pace)

    def _make_communicator_map(self) -> CommunicatorMap:
        """
        Make the communicator's map for the episode. The communicator sees the
        whole map, but with a different representation than the ground agents.

        Parameters:
            grid_map: The GridMap object representing the map for the episode.

        Returns:
            A CommunicatorMap object representing the communicator's view of the map.
        """

        comm_map = CommunicatorMap.from_grid_map(self.grid_map, self.max_map_size)
        return comm_map

    def _set_episode_values(self):
        """
        Set the episode values for the environment.
        - The thief does not carry the painting.
        - The hacker does not hold an alarm.
        - No agent has exited.
        - The step counter t is 0.
        - Calculate T_max from N, the number of cells that are not walls on this map.
        - Each line holds NONE with no position.
        - Each metric counter is 0.

        Parameters:
            grid_map: The GridMap object representing the map for the episode.
        """

        self.thief_carrying_painting = False
        self.hacker_holding_alarm = False

        self.thief_exited = False
        self.hacker_exited = False

        self.t = 0

        # Calculate T_max from N, the number of cells that are not walls on this map.
        N = np.sum(self.grid_map.grid in WALKABLE_TILES)
        self.T_max = self.t_max_cells_multiplier * N + ceil(
            N / self.t_max_leeway_divisor
        )

        # Each line holds NONE with no position.
        self.thief_line = (Message.NONE, None)
        self.hacker_line = (Message.NONE, None)

        # Each metric counter is 0.
        alarm_trips = 0
        messages_sent = [0, 0, 0]  # thief, hacker, communicator (agent order)
        messages_dropped = [0, 0, 0]
        trip_count = 0
        hold_lengths = []
        current_hold = 0

        self.metrics = {
            "alarm_trips": alarm_trips,
            "messages_sent": messages_sent,
            "messages_dropped": messages_dropped,
            "trip_count": trip_count,
            "hold_lengths": hold_lengths,
            "current_hold": current_hold,
        }

    def _make_first_observations(self):
        """
        Make the first observations for the environment.

        Parameters:
            grid_map: The GridMap object representing the map for the episode.
            comm_map: The CommunicatorMap object representing the communicator's view of the map.

        Returns:
            The first observations for the environment.
        """
        # Make one observation for each agent, in agent order. tau is 0.
        tau = 0.0
        offset = self.comm_map.offset

        thief_obs = ground_observation(
            self.grid_map.grid,
            self.alarms,
            self.thief_position,
            self.hacker_position,
            self.guard.position,
            self.thief_carrying_painting,
            False,  # The theid is never holding an alarm
            self.thief_line,
            tau,
            offset,
            self.max_map_size,
            self.ground_observation_window,
        )

        hacker_obs = ground_observation(
            self.grid_map.grid,
            self.alarms,
            self.hacker_position,
            self.thief_position,
            self.guard.position,
            False,  # the hacker never carries painting
            self.hacker_holding_alarm,
            self.hacker_line,
            tau,
            offset,
            self.max_map_size,
            self.ground_observation_window,
        )

        comm_obs = communicator_observation(
            self.comm_map,
            self.thief_position,
            self.hacker_position,
            self.thief_line,
            self.hacker_line,
            tau,
            self.max_map_size,
        )

        return (thief_obs, hacker_obs, comm_obs)  # thief, hacker, communicator order

    def _make_info(self):
        """
        Build steps info: eachs agent's action mask and the true state of the environment.

        Parameters:
            grid_map: The GridMap object representing the map for the episode.
            alarms: The Alarms object representing the alarms for the episode.

        Returns:
            A dictionary containing the info for the environment.
        """
        masks = action_masks(
            thief_position=self.thief_position,
            hacker_position=self.hacker_position,
            carrying=self.thief_carrying_painting,
            holding=self.hacker_holding_alarm,
            thief_exited=self.thief_exited,
            hacker_exited=self.hacker_exited,
            painting_position=self.grid_map.painting,
            entrance_exit_cell=self.grid_map.entrance,
            alarm_zones=self.alarms.zones,
            no_communication=self.no_communication,
        )

        state = true_state(
            self.grid_map.grid,
            self.alarms,
            self.guard.position,
            list(self.guard.queue),
            self.thief_position,
            self.hacker_position,
            self.thief_carrying_painting,
            self.t / self.T_max,  # tau: 0 at reset
            self.max_map_size,
            self.n_max_hall_alarms,
        )

        return {"action_mask": masks, "state": state}

    def step(self, action):
        raise NotImplementedError("Step method is not implemented yet.")
