from collections.abc import Mapping, Sequence
from gymnasium import spaces
from importlib import resources
from typing import Optional
from math import ceil

import gymnasium as gym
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
from heist_env.tiles import Tile
from heist_env.radio import (
    Message,
    resolve_lines,
    report_position,
    instruction_position,
    is_visible,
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

    # Reset builds the map, the alarms, the agents and the communicator's map,
    def reset(self, *, seed=None, options=None):
        """
        Reset the environment for a new episode.
        """
        super().reset(seed=seed)

        self.grid_map = self._get_map()
        self.alarms = self._setup_alarms()

        self._place_agents_and_guard()

        self.comm_map = self._make_communicator_map()

        self._set_episode_values()

        first_obs = self._make_first_observations()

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
        map with the given parameters. Otherwise, load the map from the file
        path in self.map.

        Returns:
            A GridMap object representing the map for the episode.
        """
        if self.map is None:
            # Generate a new map
            grid_map = generate_map(
                seed=int(self.np_random.integers(0, 2**32)),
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
            # Load the named map from heist_env.maps like load_baseline_map()
            map_file = resources.files("heist_env.maps").joinpath(f"{self.map}.txt")
            with resources.as_file(map_file) as path:
                grid_map = load_map(
                    path,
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
            self.np_random,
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
        return (
            self._make_thief_observation(tau),
            self._make_hacker_observation(tau),
            self._make_communicator_observation(tau),
        )

    def _make_info(self):
        """
        Build steps info: eachs agent's action mask
        and the true state of the environment.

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

    # Stages 1-9 in step order
    def step(
        self, actions: Sequence[int]
    ) -> tuple[tuple, list[float], bool, bool, dict]:
        """
        Run one step: the 9 stages of "Step order" in CLAUDE.md, in order.

        Parameters:
            actions: One action ID per agent, in agent order (thief, hacker,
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
        # TODO (Ethan, EA-2.9): run the stages in this order.
        #   1. Read the three actions (agent order). The codebase may pass numpy
        #      ints, so convert each with int().
        #   2. Radio: _resolve_radio. Do this before any move: positions in a
        #      message are filled from the positions at the start of the step.
        #   3. Moves: _move_agents.
        #   4. STEAL, HACK, RELEASE, TRIP and EXIT: _act. If it reports an early
        #      exit, end the episode here: reward early_exit - step_cost, no
        #      alarm check, no guard move.
        #   5. Alarm checks: _check_alarms gives the number of thief alerts.
        #   6. + 7. Guard move and catch check: _move_guard.
        #   8. End checks, in this priority: caught (-1), then win (+1), then
        #      timeout (-1). Win needs carrying and both ground agents exited.
        #      Increase t by 1 before the timeout check: timeout when t reaches
        #      T_max, so a win on the step that reaches T_max still counts.
        #   9. The step's reward is -step_cost, plus alarm_triggered for each
        #      thief alert, plus the end reward if the episode ended. Give all
        #      three agents the same value, as Python floats.
        #      Build the observations with tau = t / T_max (after the t += 1).
        #      Build info like reset does, and add info["metrics"] = _metrics()
        #      when the episode ended.
        # Gotchas:
        #   - Your _make_first_observations hardcodes tau = 0 and always passes
        #     the agents' positions. Step needs tau = t / T_max, and None for an
        #     agent that has exited (the window and its x, y then read 0, and
        #     the other agent no longer sees it). One shared builder for reset
        #     and step keeps them the same.
        #   - Use holding = self.alarms.held is not None everywhere (masks,
        #     observations). A separate holding flag can drift from the alarm
        #     states.
        #   - action_masks still wants a position for an exited agent; its
        #     exited flag short-circuits to STAY, so the last position is fine.

        # Stage 1: All agents choose their actions at the same time
        actions = [int(action) for action in actions]

        # Stage 2: Messages are resolved:
        # if a ground agent and the communicator transmit on the same line this step,
        # both messages are dropped. Delivered messages arrive next step
        self._resolve_radio(actions)

        # Stage 3: Moves
        self._move_agents(actions)

        # Stage 4: STEAL, HACK, RELEASE, TRIP and EXIT
        early_exit = self._act(actions)

        alarm_triggered = 0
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
        elif (
            self.thief_carrying_painting
            and self.thief_exited
            and self.hacker_exited
        ):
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

        # Stage 9: Build the observations, rewards, terminated, truncated, and info
        self.t += 1

        observation = self._make_observation()
        reward = self._get_step_reward(
            step_cost=self.step_cost,
            alarm_triggered=alarm_triggered,
            end_reward=end_reward,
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

            # write the position to the communicator's map
            match received_message:
                case Message.REPORT_ALARM:
                    self.comm_map.write_alarm(position)
                case Message.REPORT_GUARD:
                    self.comm_map.write_guard(position)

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

        # Update the metrics for sent and dropped messages
        for agent in (Agent.THIEF, Agent.HACKER, Agent.COMMUNICATOR):
            self.metrics["messages_sent"][agent] += line_result.sent[agent]
            self.metrics["messages_dropped"][agent] += line_result.dropped[agent]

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
            # Get the position of the sender agent (None if the agent has exited)
            if sender == Agent.THIEF:
                agent_position = self.thief_position if not self.thief_exited else None
            elif sender == Agent.HACKER:
                agent_position = (
                    self.hacker_position if not self.hacker_exited else None
                )

            # Get the position from report_position
            position = report_position(
                message,
                self.grid_map.grid,
                agent_position,
                self.alarms.positions,
                self.guard.position,
                self.ground_observation_window,
            )

        elif message in (Message.NONE, Message.DROPPED):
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
            if receiver == Agent.THIEF:
                agent_position = self.thief_position if not self.thief_exited else None
            elif receiver == Agent.HACKER:
                agent_position = (
                    self.hacker_position if not self.hacker_exited else None
                )

            position = instruction_position(
                message,
                self.grid_map.grid,
                agent_position,
                self.grid_map.painting,
                self.grid_map.entrance,
                self.comm_map.known_alarms,
                self.comm_map.guard_last_reported,
            )

        elif message in (Message.NONE, Message.DROPPED):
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

        # Handle EXIT action for both ground agents
        for agent in GROUND_AGENTS:
            if agent == Agent.THIEF:
                position = self.thief_position
                carrying = self.thief_carrying_painting
                exit_action = ThiefAction.EXIT
            elif agent == Agent.HACKER:
                position = self.hacker_position
                carrying = False  # The hacker cant carry the painting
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

        thief_alerts = self.alarms.check_thief(self.thief_position)

        self.metrics["alarm_trips"] += thief_alerts

        return thief_alerts

    def _move_guard(self) -> bool:
        """
        Stages 6 and 7: the guard hears this step's alerts, moves 1 or 2 cells,
        and checks its sight after each cell.

        Returns:
            True if the guard saw a ground agent that is still on the grid.
        """

        # Guard hears the alarms and moves
        self.guard.hear(self.alarms.alerts)
        cells = self.guard.step(self.np_random, self.grid_map.grid)
        guard_sight_window = 2 * self.guard_sight_radius + 1

        caught = False

        for cell in cells:
            for agent in GROUND_AGENTS:
                if agent == Agent.THIEF and not self.thief_exited:
                    agent_position = self.thief_position
                elif agent == Agent.HACKER and not self.hacker_exited:
                    agent_position = self.hacker_position
                else:
                    continue  # Skip exited agents

                if is_visible(
                    self.grid_map.grid,
                    cell,
                    agent_position,
                    guard_sight_window,
                ):
                    caught = True  # Guard caught an agent

        return caught

    def _make_observation(self) -> tuple:
        """
        Build the observations for all three agents, in agent order.
        """
        return (
            self._make_thief_observation(),
            self._make_hacker_observation(),
            self._make_communicator_observation(),
        )

    def _make_thief_observation(self, tau=None) -> tuple:
        """
        Build the thief's observation.
        """
        if tau is None:
            tau = self.t / self.T_max
        offset = self.comm_map.offset

        return ground_observation(
            self.grid_map.grid,
            self.alarms,
            self.thief_position if not self.thief_exited else None,
            self.hacker_position if not self.hacker_exited else None,
            self.guard.position,
            self.thief_carrying_painting,
            False,  # The thief is never holding an alarm
            self.thief_line,
            tau,
            offset,
            self.max_map_size,
            self.ground_observation_window,
        )

    def _make_hacker_observation(self, tau=None) -> tuple:
        """
        Build the hacker's observation.
        """
        if tau is None:
            tau = self.t / self.T_max
        offset = self.comm_map.offset

        return ground_observation(
            self.grid_map.grid,
            self.alarms,
            self.hacker_position if not self.hacker_exited else None,
            self.thief_position if not self.thief_exited else None,
            self.guard.position,
            False,  # The hacker never carries painting
            self.hacker_holding_alarm,
            self.hacker_line,
            tau,
            offset,
            self.max_map_size,
            self.ground_observation_window,
        )

    def _make_communicator_observation(self, tau=None) -> tuple:
        """
        Build the communicator's observation.
        """
        if tau is None:
            tau = self.t / self.T_max

        return communicator_observation(
            self.comm_map,
            self.thief_position if not self.thief_exited else None,
            self.hacker_position if not self.hacker_exited else None,
            self.communicator_lines[Agent.THIEF],
            self.communicator_lines[Agent.HACKER],
            tau,
            self.max_map_size,
        )

    def _get_step_reward(
        self, step_cost: float, alarm_triggered: int, end_reward: float
    ) -> list[float]:
        """
        Calculate the step reward for all agents

        Parameters:
            step_cost: The cost of taking a step.
            alarm_triggered: The number of alarms triggered this step.
            end_reward: The reward for ending the episode (win, caught, early exit, timeout).

        Returns:
            The step reward for all agents.
        """
        reward = 0.0
        reward -= step_cost
        reward += alarm_triggered * self.rewards["alarm_triggered"]
        reward += end_reward
        return [float(reward)] * self.n_agents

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
        """
        metrics = {
            "outcome": outcome,
            "caught": outcome == "caught",
            "timeout": outcome == "timeout",
            "steps_to_win": self.t if outcome == "win" else None,
            "alarm_trips": self.metrics["alarm_trips"],
            "messages_sent": self.metrics["messages_sent"][:],
            "messages_dropped": self.metrics["messages_dropped"][:],
            "hold_lengths": self.metrics["hold_lengths"][:],
            "trip_count": self.metrics["trip_count"],
        }
        return metrics
