"""
HeistEnv, the Heist-v0 environment: reset, the 9-stage step, the reward
and its shaping, and the observations, masks, true state and metrics each
step returns.
"""

from collections.abc import Mapping, Sequence
from importlib import resources
from math import ceil
from typing import Optional

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from heist_env.actions import (
    MOVES,
    CommunicatorAction,
    GroundAgentAction,
    HackerAction,
    ThiefAction,
    move,
    steal,
    hacker_alarm_action,
    exit_outcome,
    ExitOutcome,
)
from heist_env.agents import Agent, GROUND_AGENTS
from heist_env.alarms import PAINTING_ALARM, Alarms, alarm_radius
from heist_env.comm_map import CHANNELS, CommunicatorMap
from heist_env.guard import Guard, caught_agents, spawn_guard
from heist_env.grid_map import bfs_distances, load_baseline_map, load_map, GridMap
from heist_env.map_generator import generate_map
from heist_env.masks import action_masks, pad_masks
from heist_env.observations import (
    GROUND_CHANNELS,
    GROUND_SCALARS,
    MESSAGE_SLOT_SIZE,
    communicator_observation,
    ground_observation,
    true_state,
)
from heist_env.tiles import Tile
from heist_env.radio import (
    MESSAGE_COUNT_KEYS,
    Message,
    message_key,
    resolve_lines,
    report_position,
    instruction_position,
)

# The catch metrics, in order: who the guard caught and how (see _move_guard).
CATCH_KEYS = (
    "thief_caught",
    "hacker_caught",
    "hacker_caught_holding",
    "thief_caught_carrying",
    "caught_guard_searching",
)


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

    # gymnasium reads this: render() supports rgb_array only, which is what the
    # codebase's video recorder asks for. render_fps is the video's speed.
    metadata = {"render_modes": ["rgb_array"], "render_fps": 4}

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
        hall_alarm_cap: Optional[int],
        unavoidable_alarm_share: Optional[float],
        unavoidable_alarm_min_entrance_distance: Optional[int],
        alarm_radius_small: int,
        alarm_radius_large: int,
        alarm_radius_max_side: int,
        guard_spawn_min_distance: int,
        guard_sight_radius: int,
        guard_search_pace: Sequence[int],
        guard_patrol_move_probability: float,
        ground_observation_window: int,
        t_max_cells_multiplier: int,
        t_max_leeway_divisor: int,
        step_cost: float,
        rewards: Mapping[str, float],
        shaping_scale: float,
        gamma: float,
        no_communication: bool,
        full_duplex: bool,
        guard: bool,
        render_letters: bool,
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

        # A lower limit on hall alarms for random maps, or None. Only
        # generate_map reads it: the true state's size and the map files'
        # limit still come from n_max_hall_alarms.
        self.hall_alarm_cap = hall_alarm_cap

        # The chance a random map must have an unavoidable hall alarm, or
        # None. Only generate_map reads it; map files ignore it.
        self.unavoidable_alarm_share = unavoidable_alarm_share

        # How far in the share's unavoidable alarm must be, or None. Only
        # generate_map reads it.
        self.unavoidable_alarm_min_entrance_distance = (
            unavoidable_alarm_min_entrance_distance
        )

        self.alarm_radius_small = alarm_radius_small
        self.alarm_radius_large = alarm_radius_large
        self.alarm_radius_max_side = alarm_radius_max_side

        self.guard_spawn_min_distance = guard_spawn_min_distance
        self.guard_sight_radius = guard_sight_radius
        self.guard_search_pace = tuple(guard_search_pace)
        self.guard_patrol_move_probability = guard_patrol_move_probability

        self.ground_observation_window = ground_observation_window

        self.t_max_cells_multiplier = t_max_cells_multiplier
        self.t_max_leeway_divisor = t_max_leeway_divisor

        self.step_cost = step_cost

        # Read as rewards["win"], which works on a dict and on Hydra's DictConfig.
        self.rewards = rewards

        # Potential-based reward shaping (see _potential). shaping_scale is what
        # the team's whole route is worth on any map: Phi = -shaping_scale *
        # (route left) / (route at the start). 0 turns shaping off.
        # gamma is the algorithm's own discount, which the shaping bonus must
        # use: the codebase passes algorithm.gamma in (change 10.10), so the
        # two can never differ.
        self.shaping_scale = shaping_scale
        self.gamma = gamma

        self.no_communication = no_communication
        self.full_duplex = full_duplex

        # The guard switch. Stored as guard_on, because self.guard is the Guard
        # itself (None when the switch is off).
        self.guard_on = guard

        self.render_letters = render_letters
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

    # Reset builds the map, the alarms, the agents and the communicator's map,
    # then returns the first observations and info.
    def reset(self, *, seed=None, options=None):
        """
        Reset the environment for a new episode.

        Parameters:
            seed: Seeds self.np_random. The codebase passes it once, then calls
                reset() with no seed, so later episodes follow from the first.
            options: Not used.

        Returns:
            (observations, info), the same layout as step returns.
        """
        super().reset(seed=seed)

        self.grid_map = self._get_map()
        self.alarms = self._setup_alarms()

        self._place_agents_and_guard()

        self.comm_map = self._make_communicator_map()

        self._set_episode_values()

        first_obs = self._make_observation()

        info = self._make_info()

        return first_obs, info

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

    def _get_map(self) -> GridMap:
        """
        Return a map for the episode. If self.map is None, generate a random
        map from self.np_random. Otherwise, load the map file named self.map
        (without .txt) from heist_env/maps.

        Returns:
            A GridMap object representing the map for the episode.
        """
        if self.map is None:
            grid_map = generate_map(
                seed=int(self.np_random.integers(0, 2**32)),
                painting_min_distance=self.painting_min_distance,
                min_map_size=self.min_map_size,
                max_map_size=self.max_map_size,
                n_max_hall_alarms=self.n_max_hall_alarms,
                hall_alarm_cap=self.hall_alarm_cap,
                unavoidable_alarm_share=self.unavoidable_alarm_share,
                unavoidable_alarm_min_entrance_distance=(
                    self.unavoidable_alarm_min_entrance_distance
                ),
                guard_spawn_min_distance=self.guard_spawn_min_distance,
                alarm_radius_small=self.alarm_radius_small,
                alarm_radius_large=self.alarm_radius_large,
                alarm_radius_max_side=self.alarm_radius_max_side,
                max_wall_density=self.max_wall_density,
                map_generation_attempts=self.map_generation_attempts,
            )
        elif self.map == "baseline":
            grid_map = load_baseline_map(
                painting_min_distance=self.painting_min_distance,
                min_map_size=self.min_map_size,
                max_map_size=self.max_map_size,
                n_max_hall_alarms=self.n_max_hall_alarms,
                alarm_radius_small=self.alarm_radius_small,
                alarm_radius_large=self.alarm_radius_large,
                alarm_radius_max_side=self.alarm_radius_max_side,
                guard_spawn_min_distance=self.guard_spawn_min_distance,
            )
        else:
            # Load the named map from heist_env.maps like load_baseline_map()
            map_file = resources.files("heist_env.maps").joinpath(f"{self.map}.txt")
            with resources.as_file(map_file) as path:
                grid_map = load_map(
                    path,
                    painting_min_distance=self.painting_min_distance,
                    min_map_size=self.min_map_size,
                    max_map_size=self.max_map_size,
                    n_max_hall_alarms=self.n_max_hall_alarms,
                    alarm_radius_small=self.alarm_radius_small,
                    alarm_radius_large=self.alarm_radius_large,
                    alarm_radius_max_side=self.alarm_radius_max_side,
                    guard_spawn_min_distance=self.guard_spawn_min_distance,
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
        With the guard switch off, self.guard is None and no guard spawns.
        """
        # Place the thief and the hacker on the entrance cell
        self.thief_position = self.grid_map.entrance
        self.hacker_position = self.grid_map.entrance

        # With the guard switch off there is no guard. Skipping spawn_guard
        # (and later the patrol) draws less from self.np_random, so with
        # map: null only the first episode's map matches guard: true.
        if not self.guard_on:
            self.guard = None
            return

        # Place the guard on its spawn cell
        guard_start = spawn_guard(
            self.np_random,
            self.grid_map,
            self.guard_spawn_min_distance,
        )
        self.guard = Guard(
            guard_start, self.guard_search_pace, self.guard_patrol_move_probability
        )

    def _make_communicator_map(self) -> CommunicatorMap:
        """
        Make the communicator's map for the episode. The communicator sees the
        whole map, but with a different representation than the ground agents.

        Returns:
            A CommunicatorMap object representing the communicator's view of the map.
        """

        comm_map = CommunicatorMap.from_grid_map(self.grid_map, self.max_map_size)
        return comm_map

    def _set_episode_values(self):
        """
        Set the episode values for the environment.
        - The thief does not carry the painting.
        - No agent has exited.
        - The step counter t is 0.
        - Calculate T_max from N, the number of cells that are not walls on this map.
        - Each line holds NONE with no position.
        - Each metric counter is 0.
        - Reward shaping's distance maps and the starting potential.
        - No hold is in use (hold_used is False).
        """

        self.thief_carrying_painting = False

        # Whether the thief has been inside the held alarm's zone during the
        # current hold. Reward shaping reads it (see _update_hold_used).
        self.hold_used = False

        self.thief_exited = False
        self.hacker_exited = False

        self.t = 0

        # Calculate T_max from N, the number of cells that are not walls on this map.
        N = int(np.sum(self.grid_map.grid != Tile.WALL))
        self.T_max = self.t_max_cells_multiplier * N + ceil(
            N / self.t_max_leeway_divisor
        )

        # Each line holds NONE with no position.
        self.thief_line = (Message.NONE, None)
        self.hacker_line = (Message.NONE, None)
        self.communicator_lines = (
            (Message.NONE, None),
            (Message.NONE, None),
        )  # thief, hacker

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
            "shaping": 0.0,
            # How many times each message was sent, dropped or not.
            "message_counts": {key: 0 for key in MESSAGE_COUNT_KEYS},
            # Who the guard caught and how (see _move_guard). All False unless
            # the episode ends in a catch.
            "thief_caught": False,
            "hacker_caught": False,
            "hacker_caught_holding": False,
            "thief_caught_carrying": False,
            "caught_guard_searching": False,
        }

        # Reward shaping: BFS steps from every cell to the painting and to the
        # exit, computed once per map; the team's route at the start, which
        # the potential is divided by; and the potential of the starting state.
        grid = self.grid_map.grid
        self.distance_to_painting = bfs_distances(grid, self.grid_map.painting)
        self.distance_to_exit = bfs_distances(grid, self.grid_map.entrance)
        self.painting_to_exit = int(self.distance_to_exit[self.grid_map.painting])
        self.start_route = self._team_route()
        self.potential = self._potential()

    def _make_info(self):
        """
        Build the step's info: each agent's action mask and the true state.
        An agent that has exited is not drawn in the true state.

        Returns:
            A dictionary containing the info for the environment.
        """
        masks = action_masks(
            thief_position=self.thief_position,
            hacker_position=self.hacker_position,
            carrying=self.thief_carrying_painting,
            holding=self.alarms.held is not None,
            painting_alarm_held=self.alarms.held == PAINTING_ALARM,
            thief_exited=self.thief_exited,
            hacker_exited=self.hacker_exited,
            painting_position=self.grid_map.painting,
            entrance_exit_cell=self.grid_map.entrance,
            alarm_zones=self.alarms.zones,
            no_communication=self.no_communication,
        )

        # The cells the guard moves on its next search step, divided by the
        # largest pace so it stays between 0 and 1. 0 while it patrols or with
        # the guard switch off.
        guard_pace = 0.0
        if self.guard is not None and self.guard.searching:
            pace = self.guard.guard_search_pace
            guard_pace = pace[self.guard.pace_index] / max(pace)

        state = true_state(
            self.grid_map.grid,
            self.alarms,
            self._guard_position(),
            list(self.guard.queue) if self.guard is not None else [],
            self._position_on_grid(Agent.THIEF),
            self._position_on_grid(Agent.HACKER),
            self.thief_carrying_painting,
            self.t / self.T_max,  # tau: 0 at reset
            self.max_map_size,
            self.n_max_hall_alarms,
            known_alarms=self.comm_map.known_alarms,
            guard_last_reported=self.comm_map.guard_last_reported,
            guard_pace=guard_pace,
            hold_used=self.hold_used,
            # What each receiver gets this step: thief, hacker, then the
            # communicator's thief line and hacker line.
            lines=(self.thief_line, self.hacker_line, *self.communicator_lines),
        )

        # Pad all three masks to 12 entries so the codebase can stack them into
        # one array (codebase change 10.6).
        masks = pad_masks(masks)
        return {"action_mask": masks, "state": state}

    # Stages 1-9 in step order
    # gym.Env.step is typed for one agent with one float reward. This
    # environment returns one reward per agent, as the codebase expects, so the
    # return type differs from the base class on purpose.
    def step(  # pyright: ignore[reportIncompatibleMethodOverride]
        self, action: Sequence[int]
    ) -> tuple[tuple, list[float], bool, bool, dict]:
        """
        Run one step: the 9 stages of "Step order" in CLAUDE.md, in order.

        Parameters:
            action: One action ID per agent, in agent order (thief, hacker,
                communicator). The codebase passes a list of ints. Each action
                is assumed valid under the last info["action_mask"].

        Returns:
            (observations, rewards, terminated, truncated, info):
                observations: The tuple of three observations, in agent order,
                    the same layout as reset returns.
                rewards: A list of 3 floats. All three are the same value.
                terminated: True when the episode ended this step (win, caught,
                    early exit or timeout).
                truncated: Always False. The environment ends the episode at
                    T_max itself, as a terminal outcome (-1), not a cut-off.
                info: "action_mask" and "state", as from reset. On the last
                    step only, also "metrics" (see _metrics).
        """

        # Stage 1: All agents choose their actions at the same time
        actions = [int(agent_action) for agent_action in action]

        # Stage 2: Messages are resolved:
        # if a ground agent and the communicator transmit on the same line this step,
        # both messages are dropped. Delivered messages arrive next step
        self._resolve_radio(actions)

        # Stage 3: Moves
        self._move_agents(actions)

        # Stage 4: STEAL, HACK, RELEASE, TRIP and EXIT
        was_carrying = self.thief_carrying_painting
        early_exit = self._act(actions)
        stole = self.thief_carrying_painting and not was_carrying

        alarm_triggered = 0
        caught = False
        if not early_exit:
            # Stage 5: Alarm checks
            alarm_triggered = self._check_alarms()

            # Stage 6 + 7: Guard move and catch check
            caught = self._move_guard()

        outcome = None
        # Stage 8: Win, loss, and timeout checks
        if early_exit:
            terminated = True
            outcome = "early_exit"

        elif caught:
            terminated = True
            outcome = "caught"
        elif self.thief_carrying_painting and self.thief_exited and self.hacker_exited:
            terminated = True
            outcome = "win"
        elif self.t + 1 >= self.T_max:
            terminated = True
            outcome = "timeout"
        else:
            terminated = False

        if outcome:
            end_reward = self.rewards[outcome]
        else:
            end_reward = 0.0

        # Reward shaping: F = gamma * Phi(s') - Phi(s). Phi is not reset to 0 when
        # the episode ends, so a loss keeps the penalty for the route it left
        # unfinished, and ending closer to the goal scores better. A win ends with
        # both agents out, so its Phi is 0 anyway. hold_used is updated first, so
        # the finished-hold step in Phi(s') sees this step's moves and HACK or
        # RELEASE.
        self._update_hold_used()
        next_potential = self._potential()
        shaping_bonus = self.gamma * next_potential - self.potential
        self.potential = next_potential
        self.metrics["shaping"] += shaping_bonus

        # Stage 9: Build the observations, rewards, terminated, truncated, and info
        self.t += 1

        observation = self._make_observation()
        reward = self._get_step_reward(
            step_cost=self.step_cost,
            alarm_triggered=alarm_triggered,
            end_reward=end_reward,
            shaping_bonus=shaping_bonus,
            stole=stole,
        )
        truncated = False
        info = self._make_info()

        if terminated:
            info["metrics"] = self._metrics(outcome)

        return observation, reward, terminated, truncated, info

    def _resolve_radio(self, actions: Sequence[int]) -> None:
        """
        Stage 2: resolve both lines, fill in each delivered message's position,
        and store what each receiver sees in the next observation.

        A message sent at step t shows in the observation step returns (t+1).
        Nothing on a line, or a collision, gives NONE or DROPPED with no
        position.

        Parameters:
            actions: The three action IDs, in agent order.
        """

        # resolve the radio lines and get the results
        thief_action = ThiefAction(actions[Agent.THIEF])
        hacker_action = HackerAction(actions[Agent.HACKER])
        communicator_action = CommunicatorAction(actions[Agent.COMMUNICATOR])

        line_result = resolve_lines(
            thief_action, hacker_action, communicator_action, self.full_duplex
        )

        communicator_rx_thief = (Message.NONE, None)
        communicator_rx_hacker = (Message.NONE, None)

        # Handle the messages from the ground agents to the communicator
        for agent in GROUND_AGENTS:
            received_message = line_result.communicator_rx[agent]

            position = self._handle_report(received_message, agent)

            match agent:
                case Agent.THIEF:
                    communicator_rx_thief = (received_message, position)
                case Agent.HACKER:
                    communicator_rx_hacker = (received_message, position)

        self.communicator_lines = (communicator_rx_thief, communicator_rx_hacker)

        # Handle the messages from the communicator to the thief and hacker
        for agent in GROUND_AGENTS:
            match agent:
                case Agent.THIEF:
                    received_message = line_result.thief_rx
                case Agent.HACKER:
                    received_message = line_result.hacker_rx

            position = self._handle_instruction(received_message, agent)

            match agent:
                case Agent.THIEF:
                    self.thief_line = (received_message, position)
                case Agent.HACKER:
                    self.hacker_line = (received_message, position)

        # Write the reports onto the communicator's map only now, after the
        # instructions are filled, so an instruction sent this step uses the map
        # from the start of the step (it learns from a report at t+1)
        self.comm_map.update_from_reports(self.communicator_lines)

        # Update the metrics for sent and dropped messages
        for agent in (Agent.THIEF, Agent.HACKER, Agent.COMMUNICATOR):
            self.metrics["messages_sent"][agent] += line_result.sent[agent]
            self.metrics["messages_dropped"][agent] += line_result.dropped[agent]

            # Count the message by its type too. A dropped message still counts:
            # the agent chose to send it.
            key = message_key(agent, actions[agent])
            if key is not None:
                self.metrics["message_counts"][key] += 1

    def _handle_report(
        self, message: Message, sender: Agent
    ) -> Optional[tuple[int, int]]:
        """
        Handle a report message from a ground agent to the communicator.

        Parameters:
            message: The message sent by the ground agent.
            sender: The agent who sent the message.

        Returns:
            The position associated with the report message,
            or None if the message is NONE or DROPPED.
        """
        if message in (Message.REPORT_ALARM, Message.REPORT_GUARD, Message.REPORT_DONE):
            # Get the position from report_position, using the sender's
            # position (None if it has exited)
            position = report_position(
                message,
                self.grid_map.grid,
                self._position_on_grid(sender),
                self.alarms.positions,
                self._guard_position(),
                self.ground_observation_window,
            )

        else:  # NONE or DROPPED
            position = None

        return position

    def _handle_instruction(
        self, message: Message, receiver: Agent
    ) -> Optional[tuple[int, int]]:
        """
        Handle an instruction message from the communicator to a ground agent.

        Parameters:
            message: The message sent by the communicator.
            receiver: The agent who received the message.

        Returns:
            The position associated with the instruction message,
            or None if the message is NONE or DROPPED.
        """
        if message in (
            Message.GO_PAINTING,
            Message.GO_EXIT,
            Message.GO_ALARM,
            Message.GUARD_WARNING,
            Message.WAIT,
        ):
            position = instruction_position(
                message,
                self.grid_map.grid,
                self._position_on_grid(receiver),
                self.grid_map.painting,
                self.grid_map.entrance,
                self.comm_map.known_alarms,
                self.comm_map.guard_last_reported,
            )

        else:  # NONE or DROPPED
            position = None

        return position

    def _move_agents(self, actions: Sequence[int]) -> None:
        """
        Stage 3: apply UP, DOWN, LEFT, RIGHT and STAY for both ground agents.

        Parameters:
            actions: The three action IDs, in agent order.
        """

        # apply moves to each ground agent
        for agent in GROUND_AGENTS:
            action = actions[agent]
            if action in MOVES:
                if agent == Agent.THIEF:
                    self.thief_position = move(
                        self.grid_map.grid,
                        self.thief_position,
                        GroundAgentAction(action),
                    )
                elif agent == Agent.HACKER:
                    self.hacker_position = move(
                        self.grid_map.grid,
                        self.hacker_position,
                        GroundAgentAction(action),
                    )

    def _act(self, actions: Sequence[int]) -> bool:
        """
        Stage 4: STEAL, HACK, RELEASE, TRIP and EXIT.

        Parameters:
            actions: The three action IDs, in agent order.

        Returns:
            True if a ground agent used EXIT before the steal (early exit), so
            step ends the episode at once.
        """

        # Set alarms ALERT -> ARMED
        self.alarms.begin_step()

        # Handle STEAL action for the thief
        thief_action = ThiefAction(actions[Agent.THIEF])
        if thief_action == ThiefAction.STEAL:
            self.thief_carrying_painting = steal(
                self.thief_position,
                self.grid_map.painting,
                self.thief_carrying_painting,
                painting_alarm_held=self.alarms.held == PAINTING_ALARM,
            )

        # Handle HACK action for the hacker
        hacker_action = HackerAction(actions[Agent.HACKER])
        if hacker_action in (
            HackerAction.HACK,
            HackerAction.RELEASE,
            HackerAction.TRIP,
        ):
            alarm_index = hacker_alarm_action(
                self.alarms, self.hacker_position, hacker_action
            )

            if hacker_action == HackerAction.TRIP and alarm_index is not None:
                self.metrics["trip_count"] += 1

            if self.alarms.held is not None:
                self.metrics["current_hold"] += 1
            elif hacker_action == HackerAction.RELEASE and alarm_index is not None:
                # RELEASE ended a hold: record its length and start again at 0
                self.metrics["hold_lengths"].append(self.metrics["current_hold"])
                self.metrics["current_hold"] = 0

        # Handle EXIT action for both ground agents
        for agent in GROUND_AGENTS:
            if agent == Agent.THIEF:
                position = self.thief_position
                exit_action = ThiefAction.EXIT
            elif agent == Agent.HACKER:
                position = self.hacker_position
                exit_action = HackerAction.EXIT

            if actions[agent] == exit_action:
                outcome = exit_outcome(
                    position, self.grid_map.entrance, self.thief_carrying_painting
                )
                if outcome == ExitOutcome.SAFE:
                    if agent == Agent.THIEF:
                        self.thief_exited = True
                    elif agent == Agent.HACKER:
                        self.hacker_exited = True
                elif outcome == ExitOutcome.EARLY:
                    return True  # End episode immediately with early exit

        return False

    def _check_alarms(self) -> int:
        """
        Stage 5: check the thief against every zone.

        Returns:
            The number of thief alerts this step, for alarm_triggered each.
        """

        thief_alerts = self.alarms.check_thief(self._position_on_grid(Agent.THIEF))

        self.metrics["alarm_trips"] += thief_alerts

        return thief_alerts

    def _move_guard(self) -> bool:
        """
        Stages 6 and 7: the guard hears this step's alerts, moves 0, 1 or 2
        cells, and checks its sight from its cell before it moves, then after
        each cell it moves (caught_agents).

        Returns:
            True if the guard saw a ground agent that is still on the grid.
            Always False with the guard switch off.
        """

        # No guard: nobody is caught. The alarms still alert and the thief
        # still pays -0.125 (stage 5 does that), but the alerts go unheard.
        if self.guard is None:
            return False

        # Guard hears the alarms and moves
        self.guard.hear(self.alarms.alerts)
        # Read before the guard moves: reaching its last alarm empties the queue.
        searching = self.guard.searching
        guard_start = self.guard.position
        cells = self.guard.step(self.np_random, self.grid_map.grid)

        # Exited agents are None, so they are never caught
        caught = caught_agents(
            self.grid_map.grid,
            guard_start,
            cells,
            {agent: self._position_on_grid(agent) for agent in GROUND_AGENTS},
            self.guard_sight_radius,
        )

        # Metrics: who was caught, and how. A catch ends the episode, so these
        # are set at most once.
        if caught:
            thief_caught = Agent.THIEF in caught
            hacker_caught = Agent.HACKER in caught
            self.metrics["thief_caught"] = thief_caught
            self.metrics["hacker_caught"] = hacker_caught
            self.metrics["hacker_caught_holding"] = (
                hacker_caught and self.alarms.held is not None
            )
            self.metrics["thief_caught_carrying"] = (
                thief_caught and self.thief_carrying_painting
            )
            self.metrics["caught_guard_searching"] = searching

        return bool(caught)

    def _guard_position(self) -> Optional[tuple[int, int]]:
        """
        Return the guard's position, or None with the guard switch off. Every
        place that reads the guard's position goes through here.
        """
        return self.guard.position if self.guard is not None else None

    def _position_on_grid(self, agent: Agent) -> Optional[tuple[int, int]]:
        """
        Return a ground agent's position, or None once it has exited. An agent
        that has exited is off the grid: it is not drawn, not seen, not caught
        and sets off no alarm.

        Parameters:
            agent: Agent.THIEF or Agent.HACKER.
        """
        if agent == Agent.THIEF:
            return None if self.thief_exited else self.thief_position
        return None if self.hacker_exited else self.hacker_position

    def _make_observation(self) -> tuple:
        """
        Build the observations for all three agents, in agent order, with
        tau = t / T_max (0 at reset).
        """
        return (
            self._make_thief_observation(),
            self._make_hacker_observation(),
            self._make_communicator_observation(),
        )

    def _make_thief_observation(self) -> tuple:
        """
        Build the thief's observation.
        """
        tau = self.t / self.T_max
        offset = self.comm_map.offset

        return ground_observation(
            self.grid_map.grid,
            self.alarms,
            self._position_on_grid(Agent.THIEF),
            self._position_on_grid(Agent.HACKER),
            self._guard_position(),
            self.thief_carrying_painting,
            False,  # The thief is never holding an alarm
            self.thief_line,
            tau,
            offset,
            self.max_map_size,
            self.ground_observation_window,
            stolen=self.thief_carrying_painting,
        )

    def _make_hacker_observation(self) -> tuple:
        """
        Build the hacker's observation.
        """
        tau = self.t / self.T_max
        offset = self.comm_map.offset

        return ground_observation(
            self.grid_map.grid,
            self.alarms,
            self._position_on_grid(Agent.HACKER),
            self._position_on_grid(Agent.THIEF),
            self._guard_position(),
            False,  # The hacker never carries painting
            self.alarms.held is not None,  # holding
            self.hacker_line,
            tau,
            offset,
            self.max_map_size,
            self.ground_observation_window,
            # The hacker has no carrying flag: the painting cell going blank
            # in its window is how it sees the steal.
            stolen=self.thief_carrying_painting,
        )

    def _make_communicator_observation(self) -> tuple:
        """
        Build the communicator's observation.
        """
        tau = self.t / self.T_max

        return communicator_observation(
            self.comm_map,
            self._position_on_grid(Agent.THIEF),
            self._position_on_grid(Agent.HACKER),
            self.communicator_lines[Agent.THIEF],
            self.communicator_lines[Agent.HACKER],
            tau,
            self.max_map_size,
        )

    def _get_step_reward(
        self,
        step_cost: float,
        alarm_triggered: int,
        end_reward: float,
        shaping_bonus: float,
        stole: bool,
    ) -> list[float]:
        """
        Calculate the step reward for all agents

        Parameters:
            step_cost: The cost of taking a step.
            alarm_triggered: The number of alarms triggered this step.
            end_reward: The reward for ending the episode (win, caught, early
                exit, timeout).
            shaping_bonus: The reward-shaping term for this step,
                gamma * Phi(next state) - Phi(current state). 0 when
                shaping_scale is 0.
            stole: True on the step the thief's STEAL takes the painting, which
                pays rewards["steal"] once per episode.

        Returns:
            The step reward for all agents.
        """
        reward = 0.0
        reward -= step_cost
        reward += alarm_triggered * self.rewards["alarm_triggered"]
        reward += end_reward
        reward += shaping_bonus
        if stole:
            reward += self.rewards["steal"]
        return [float(reward)] * self.n_agents

    def _potential(self) -> float:
        """
        Calculate the shaping potential of the current state:
        Phi(s) = -shaping_scale * ((team's route left) / (team's route at the
        start)), so Phi runs from -shaping_scale at the start to 0 with both
        agents out, on every map.

        Dividing by the starting route makes the whole route worth
        shaping_scale on every map, so a big map's longer route does not pay
        more than a small map's. The starting route is never 0: the painting is
        at least painting_min_distance from the entrance.

        Returns:
            The potential, from -shaping_scale up to 0.
        """
        return -self.shaping_scale * self._team_route() / self.start_route

    def _team_route(self) -> int:
        """
        The BFS steps the thief and the hacker still have to walk, together.

        Both ground agents' routes run to the painting and on to the exit
        until the steal, then straight to the exit, and end with the EXIT
        action itself. The hacker is paid for each step toward the painting's
        alarm zone, but no more in total than for waiting on the exit: what
        it earns walking there, it would otherwise get at the steal. Before
        the steal the hacker also owes the HACK on the painting's alarm
        (_hold_start_step), so the route at the start of an episode is
        4 * d(entrance, painting) + 3. For the thief, who is on the painting
        when it steals, the route stays continuous at the steal. For the
        hacker it can only fall at the steal, never rise, since
        d(x, exit) <= d(x, painting) + d(painting, exit). An agent that has
        exited counts 0.

        Returns:
            The thief's route left plus the hacker's, plus one while the
            hacker holds an alarm the thief no longer needs
            (_finished_hold_step), plus one before the steal while the
            hacker does not hold the painting's alarm (_hold_start_step).
        """
        thief_route = self._route(self.thief_position, self.thief_exited)
        hacker_route = self._route(self.hacker_position, self.hacker_exited)
        return (
            thief_route
            + hacker_route
            + self._finished_hold_step()
            + self._hold_start_step()
        )

    def _hold_start_step(self) -> int:
        """
        One more step on the hacker's route before the steal while it does
        not hold the painting's alarm: the HACK it still has to make, since
        STEAL needs that hold.

        The step is owed when both are true:
            - The thief does not carry the painting.
            - The hacker is not holding the painting's alarm (it holds
              nothing, or it holds a hall alarm).

        Because the step is paid through the potential, the HACK that starts
        the hold earns one step's bonus and a RELEASE before the steal takes
        it back, so a HACK/RELEASE loop earns no more than standing still.
        After the steal the step is gone for good, so it is paid once at
        most.

        Returns:
            1 while the step is owed, else 0.
        """
        if self.thief_carrying_painting:
            return 0
        return int(self.alarms.held != PAINTING_ALARM)

    def _finished_hold_step(self) -> int:
        """
        One more step on the hacker's route while it holds an alarm the thief
        no longer needs: the RELEASE it still has to make.

        The hold is finished when:
            - Painting's alarm (index 0): the thief carries the painting and
              is not inside that zone.
            - Hall alarm: the thief has been inside that zone during this hold
              (hold_used) and is not inside it now.

        A thief that has exited is not inside any zone.

        Because the step is paid through the potential, RELEASE earns it and
        a new HACK takes it back, so a HACK/RELEASE loop earns no more than
        standing still. Starting a hold costs nothing until the thief has
        used the zone and left.

        Returns:
            1 while the hacker holds a finished hold, else 0.
        """
        held = self.alarms.held
        if held is None:
            return 0

        thief_inside = (
            not self.thief_exited and self.alarms.zone_at(self.thief_position) == held
        )
        if thief_inside:
            return 0

        if held == PAINTING_ALARM:
            return int(self.thief_carrying_painting)
        else:
            return int(self.hold_used)

    def _update_hold_used(self) -> None:
        """
        Update hold_used: whether the thief has been inside the held alarm's
        zone during this hold. step calls it after stage 4, before the
        potential, so it sees this step's moves and its HACK or RELEASE.

        Rules:
            - No hold (alarms.held is None): False. A RELEASE clears it, so
              the next hold starts unused.
            - The thief has not exited and stands inside the held zone: True.
            - Otherwise it keeps its value, so it stays True after the thief
              steps out.

        Only _finished_hold_step's hall-alarm rule reads it. It is in the true
        state because it changes later rewards and the grids can't show it.
        """
        held = self.alarms.held
        if held is None:
            self.hold_used = False
            return

        thief_inside = (
            not self.thief_exited and self.alarms.zone_at(self.thief_position) == held
        )
        # Outside the zone it keeps its value, so it stays True once used.
        if thief_inside:
            self.hold_used = True

    def _route(self, position: tuple[int, int], exited: bool) -> int:
        """
        The steps a ground agent still has to take: the BFS steps to the
        painting and on to the exit before the steal, or straight to the exit
        after it, plus one for the EXIT action; 0 once it has exited.

        EXIT counts as the route's last step so that using it after the steal
        earns a step's bonus. Without it, an agent on the exit cell would
        already have a route of 0, and leaving would pay nothing.

        Parameters:
            position: The agent's (row, col).
            exited: Whether the agent has used EXIT after the steal.

        Returns:
            The route left, in steps.
        """
        if exited:
            return 0

        # The EXIT action, the last step of every route.
        exit_step = 1

        if self.thief_carrying_painting:
            return int(self.distance_to_exit[position]) + exit_step
        return (
            int(self.distance_to_painting[position]) + self.painting_to_exit + exit_step
        )

    def _metrics(self, outcome: str) -> dict:
        """
        The episode's metrics, for info["metrics"] on the last step only. The
        evaluation script reads these.

        Parameters:
            outcome: "win", "caught", "timeout" or "early_exit".

        Returns:
            A dict with these keys:
                outcome: The outcome string.
                caught: True if the outcome is "caught".
                timeout: True if the outcome is "timeout".
                steps_to_win: The number of steps (t) on a win, otherwise None.
                alarm_trips: Thief alerts over the episode.
                messages_sent: Per agent, in agent order.
                messages_dropped: Per agent, in agent order.
                hold_lengths: The length of each hold, in steps, in order. A
                    hold still open at the end counts too.
                trip_count: Hacker TRIPs that acted.
                shaping: The reward-shaping bonus summed over the episode's
                    steps (not discounted), already included in the rewards.
                stolen: True if the thief took the painting this episode.
                message_counts: How many times each message was sent, dropped
                    or not, by name (MESSAGE_COUNT_KEYS in heist_env/radio.py).
                thief_caught, hacker_caught: True if the guard saw that agent
                    on the last step. Both can be True.
                hacker_caught_holding: True if the hacker was caught while
                    holding an alarm.
                thief_caught_carrying: True if the thief was caught with the
                    painting.
                caught_guard_searching: True if the guard was searching (going
                    to an alarm) on the step of the catch, False if patrolling.
        """
        # A hold still open when the episode ends counts too
        hold_lengths = self.metrics["hold_lengths"][:]
        if self.metrics["current_hold"] > 0:
            hold_lengths.append(self.metrics["current_hold"])

        metrics = {
            "outcome": outcome,
            "caught": outcome == "caught",
            "timeout": outcome == "timeout",
            "steps_to_win": self.t if outcome == "win" else None,
            "alarm_trips": self.metrics["alarm_trips"],
            "messages_sent": self.metrics["messages_sent"][:],
            "messages_dropped": self.metrics["messages_dropped"][:],
            "hold_lengths": hold_lengths,
            "trip_count": self.metrics["trip_count"],
            "shaping": self.metrics["shaping"],
            "stolen": self.thief_carrying_painting,
            "message_counts": dict(self.metrics["message_counts"]),
        }
        for key in CATCH_KEYS:
            metrics[key] = self.metrics[key]
        return metrics

    def render(self) -> Optional[np.ndarray]:
        """
        Draw the current state as an RGB image (see the heist_env/render
        package), for the codebase's episode videos. Call after reset.

        Only rgb_array is supported. With no render_mode (training without
        video) this returns None and never imports Pillow.

        Returns:
            A uint8 array of shape (height, width, 3), or None if render_mode
            is not "rgb_array".
        """
        # Only draw when asked for images. Training without video builds the
        # environment with no render_mode, so this returns at once.
        if self.render_mode != "rgb_array":
            return None

        # Why this import is here and not at the top of the file: the render
        # package needs Pillow to draw, and Pillow is only an optional install
        # (the "render" extra). Importing it at the top would make every
        # HeistEnv need Pillow, even in training runs that never draw a frame.
        # Importing it here means Pillow is only loaded the first time a frame
        # is actually drawn. After that, Python reuses the loaded module, so
        # importing on every call costs nothing.
        from heist_env.render import render_frame

        # Draw the current step. _position_on_grid gives None for an agent that
        # has left the grid, so it isn't drawn. The guard is not a ground agent,
        # so its position comes from the guard itself. The carrying flag puts
        # the steal badge on the thief.
        return render_frame(
            self.grid_map.grid,
            self.alarms,
            self._position_on_grid(Agent.THIEF),
            self._position_on_grid(Agent.HACKER),
            self._guard_position(),
            self.t,
            self.T_max,
            self.max_map_size,
            self.render_letters,
            self.guard_sight_radius,
            thief_carrying=self.thief_carrying_painting,
        )
