# CLAUDE.md: Heist on a Budget

COMP 4900I (Multiagent Aspects of Deep RL, Carleton, Fall 2026) term project by Ethan Abraham and Aiden D'Souza. Instructor: Zinovi Rabinovich. Full title: *Heist on a Budget: A MARL-Based Heist Game with Suboptimal Communication*.

This Google Docs Project Spec and Requirements, titled: COMP 4900 - Project Proposal and Heist on a Budget — Requirements and Attributes are always the sources of truth. This md is derived from both documents. Both of our Claude Code sessions will read it. Change it only through a pull request.

It merges the **Final proposal** (Oct 20) with the decisions in the **task review** (Oct 26) and the answers in **"Heist on a Budget — Requirements and Attributes"** (Oct 27). Where the proposal and the requirements doc differ, the requirements doc wins and this file follows it. The matching docs live in the shared Drive folder; update them together with this file.

## Project in one paragraph

A cooperative heist under degraded communication, built as a custom grid world. A communicator with an incomplete map coordinates a hacker and a thief over a half-duplex radio, one line per ground agent, against a scripted guard. The thief must steal the painting and both ground agents must get out without being seen. The research is about whether the team learns to hold an alarm disabled long enough to cross its zone, when to transmit and when to stay silent, and whether it learns to use false-alarm decoys.

## Grid and maps

Every map is a grid from 10x10 up to 16 wide by 12 high, with one entrance and one painting and a guaranteed path between them.

- Cell types and colours: Floor (white), Wall (black), Entrance/Exit (green), Painting (blue), Alarm (red).
- Drawing always uses a 16x12 frame; smaller maps are padded. Padding is not walkable and exists only to fill the frame. A legend maps each colour to its cell type.
- One entrance, on the border. It is also the only exit.
- A BFS path must exist entrance -> painting -> exit (entrance). A map that fails is regenerated.
- Every walkable cell must be reachable from the entrance: walls may not cut off a pocket, which no agent could enter and the guard could never patrol. A map that fails is rejected (a random map is regenerated).
- One painting, on a reachable floor cell, at a shortest-path distance of at least 10 from the entrance (tunable in steps of 1).
- **Training maps** are generated at random from a seed every episode; the same seed gives the same map. Each gets 0 to `N_max` hall alarms, placed at random. A curriculum stage can lower that limit for its own run with `hall_alarm_cap` (see Configuration values); map files ignore the cap. A curriculum stage can also require a share of its maps to have an unavoidable hall alarm (`unavoidable_alarm_share`), set back from the entrance (`unavoidable_alarm_min_entrance_distance`); map files ignore both. No two alarm zones may share a cell (the painting's alarm included); a map that breaks this is regenerated. `check_zones_disjoint` in `heist_env/alarms.py` checks it.
- **Baseline map**: a fixed 10x10 file with no hall alarms. The guard starts on the floor cell farthest from both the entrance and the painting: of the floor cells reachable from the entrance, the one with the largest min(BFS steps to the entrance, BFS steps to the painting). Ties go to the larger sum of the two distances, then the lowest row, then the lowest column, so a map always gives the same start.
- **Evaluation maps**: 6 hand-crafted files in `heist_env/maps/`, never used in training: one per variant (0 hall alarms; 1 avoidable; 1 not avoidable; 2 avoidable; 2 not avoidable), plus a second 1-not-avoidable map wider than 12 cells, so its alarm has the large zone (r = 2). Each must satisfy the BFS-path rule. "Avoidable" means some path from the entrance to the painting never enters that alarm's zone. Each is selected by its file name (see Map selection):
  - `eval_no_alarms`: 0 hall alarms (12x12, r = 1).
  - `eval_one_alarm_avoidable`: 1 avoidable (14x12, r = 2).
  - `eval_one_alarm_unavoidable`: 1 not avoidable (10x12, r = 1).
  - `eval_one_alarm_unavoidable_large`: 1 not avoidable, large zone (16x12, r = 2).
  - `eval_two_alarms_avoidable`: 2 avoidable (16x12, r = 2).
  - `eval_two_alarms_unavoidable`: 2 not avoidable (12x12, r = 1).
- **Final evaluation maps**: the final runs (see Experiments and metrics) play `configs/eval/final.yaml`: `baseline`, then the 3 avoidable or alarm-free maps above, then 4 more files in `heist_env/maps/`, never used in training. Every hall alarm on them is avoidable. The `eval_rand_*` maps are random maps from `heist_env/map_generator.py`, saved as files; the number in the name is the seed.
  - `eval_one_alarm_avoidable_large`: 1 avoidable, large zone (16x12, r = 2).
  - `eval_rand_232090_two_alarms`: 2 avoidable (10x10, r = 1).
  - `eval_rand_511533_no_alarms`: 0 hall alarms (16x12, r = 2).
  - `eval_rand_678681_one_alarm`: 1 avoidable (11x10, r = 1).
- The communicator's observation is padded to 16x12 too, so network input size never changes between maps.
- **Padding placement**: a smaller map sits in the centre of the frame. When the leftover rows or columns are odd, the extra one goes to the bottom or the right (a 10x10 map gets 1 row above and below, 3 columns each side). `heist_env/frame.py` holds the offset and the padding.
- Padding reads as wall in the communicator's `wall` channel, as it does in the ground window and for line of sight.
- **Coordinates**: the code stores every position as `(row, col)`, with (0, 0) at the top left. Where the spec says (x, y), x is the column and y is the row. Positions are kept in map coordinates; only the padded frame (drawing and the communicator's grid) shifts them by the centring offset.
- **Map selection**: the `map` key in `configs/env/heist.yaml` picks each episode's map. `null` (the default) gives a new random map from the seed every episode, for training. Otherwise it is the name of a file in `heist_env/maps/` without `.txt`, used every episode: `baseline` uses the fixed guard start above, and every other map spawns the guard at random (see Scripted guard). Maps are chosen by name, not by path, because Hydra changes into the run's output folder before the environment is built. The evaluation maps' names are listed under Evaluation maps above. Only the smoke runs use the baseline map: the first one, and the `guard: false` fallback (see Experiments and metrics).

### Map file format

The baseline and evaluation maps are plain-text files in `heist_env/maps/`.

- One character per cell: `.` Floor, `#` Wall, `E` Entrance/Exit, `P` Painting, `A` hall alarm. Any other character is an error.
- One line per row, and every row the same length.
- Blank lines before the first row or after the last are ignored. A blank line between rows is an error.
- Files are read as UTF-8; a byte-order mark is allowed.
- The painting's alarm is not drawn. The loader adds it on the `P` cell.
- The loader checks every map rule above (size, one entrance on the border, one painting, reachable, every walkable cell reachable, minimum distance, no two alarm zones overlapping, at least one guard spawn cell) and rejects a map that breaks one. It takes the config's `alarm_radius_*` keys for the zone check and `guard_spawn_min_distance` for the spawn check.

## Alarms, painting and line of sight

Every alarm watches a square zone that walls can cut. Only the thief can set an alarm off, and only the hacker can hold one disabled.

- **Line of sight**: draw a straight Bresenham line from the centre cell to the target cell, and another from the target back to the centre. The target is seen only when both lines are clear. A line is blocked in two ways:
  - Any wall cell on the line between the two ends blocks it. The two end cells never block, so a wall at the target is still seen.
  - A diagonal step on the line from (r, c) to (r+1, c+1) is blocked when both (r+1, c) and (r, c+1) are walls, because the line would squeeze between two walls that touch at a corner. The same rule applies to diagonal steps in the other three directions.
  - Padding and cells outside the map count as wall for both rules.
  - **Ties**: when the true line runs exactly between two cells (for example from (5, 8) to (4, 6), which is at row 4.5 in column 7), the two lines pass different cells, so a wall on either cell blocks. This keeps walls hiding the same cells on every side: an alarm set in a row of walls gets the same zone above and below it.
  - The check gives the same answer in both directions, because both lines are always checked.
- **Zone** = the (2r+1) x (2r+1) square around the alarm, minus cells that fail the line-of-sight check, cells that are not walkable (walls and padding are never in a zone), and the entrance (a safe cell, so the agents never start inside a zone). Zones never overlap, so HACK and TRIP always act on exactly one alarm. r = 1 when both map sides are 12 or less; r = 2 for wider maps.
- A map has 1 to `N_max` + 1 alarms: the painting's alarm, plus 0 to `N_max` hall alarms.
- The painting's alarm sits **on the painting cell**, so its zone is centred on the painting. The thief can only steal while the hacker holds this alarm disabled (see Action rules and masks), so every steal needs the hacker, even with no alarm penalty.
- **Alarms in the grid**: the `ALARM` cell type marks hall alarms only. The painting's cell stays `PAINTING`, and the painting's alarm is kept only in the alarm list. To find every alarm, read the alarm list; never search the grid for `ALARM` cells, because that misses the painting's alarm. The alarm list puts the painting's alarm first, then the hall alarms.
- Only the thief sets off an alarm. The hacker is invisible to alarms.
- The thief entering an Armed zone sends one alert to the guard. No second alert until the thief leaves the zone and comes back. If the alarm re-arms (RELEASE) while the thief is inside, it alerts at once. A thief who is inside a zone during its Alert (on the step of a hacker TRIP) still counts as a thief alert, but the guard is not notified a second time. After that it counts as already alerted: no new alert when the zone is Armed again, until the thief leaves and comes back. Each such alert costs -0.125.
- A hacker TRIP inside a zone also alerts the guard. It costs the hacker one step and no -0.125 of its own. A thief in that zone on the same step still pays -0.125 (see above), so a TRIP never saves the thief's penalty.
- A hacker HACK inside a zone disables that alarm for as long as it keeps choosing HACK. RELEASE re-arms it. There is **no fixed freeze length k**: the hold lasts exactly as long as the hacker holds it.

Alarm states:

| State | Enters when | Leaves when |
| --- | --- | --- |
| Armed | Start of episode; one step after an alert; on RELEASE | Thief enters the zone, hacker TRIPs, or hacker HACKs |
| Alert | Thief enters an Armed zone, or hacker TRIPs | When the next step starts (before stage 4), back to Armed, so the hacker can HACK it that step. The guard gets one notification |
| Disabled | Hacker HACKs while inside the zone | Hacker chooses RELEASE |

## Scripted guard

The guard walks at random until an alarm goes off, then runs to each alarm in turn at 1.5x agent speed. Seeing a ground agent ends the episode.

- One guard. It is part of the environment, not a learning agent.
- **Guard switch** (`guard`, default on): off spawns no guard, so nobody can be caught and alerts go unheard. It is the fallback for finding a bug when a smoke run stops learning (see Experiments and metrics). The observation and true-state shapes stay the same: the `guard` and `guard_last_reported` channels and the alert queue stay all zero, and REPORT_GUARD carries no position.
- **Spawn**: a random floor cell at least `D_min` = 6 shortest-path steps from the entrance (tunable 4 to 8); `spawn_guard` in `heist_env/guard.py` picks it. A random training map with no such cell is regenerated (the painting cell is not floor, so the painting-distance rule alone does not guarantee one). On the baseline map, see above.
- **Patrol**: each step the guard picks a random walkable neighbour (the entrance, the painting and alarm cells included), then moves onto it with probability `guard_patrol_move_probability` (0.1; the proposal had 0.5) or stays on its cell. A guard that stays still checks its sight. At 1 it moves every step and draws nothing extra from the random number generator. `patrol_step` in `heist_env/guard.py` takes the step. For any probability above 0, it covers every floor cell over a long run. Searching ignores this probability.
- Hears every alert on the map, at any distance. Cannot hear the radio.
- **Search**: BFS shortest path to the alarm cell, moving 1, 2, 1, 2 cells on alternating steps. When several shortest paths exist, each step takes the first neighbour in `MOVES` order (up, down, left, right) that keeps the path shortest. The pace carries on across queued alarms and restarts at 1 only after every queued alarm has been reached. A cell left over after reaching a queued alarm carries on toward the next one. `search_path` and `search_step` in `heist_env/guard.py` do this.
- **Queue**: alarms are visited oldest first. An alarm that alerts while it is still queued keeps its place and is not queued again, so the queue holds each alarm at most once (the true state has one queue slot per alarm); once reached, a new alert queues it again at the back. The guard hears alerts at stage 6, before it moves, so it starts searching on the step an alarm goes off. On reaching an alarm with an empty queue, the guard goes back to patrol from that cell on the next step; an alarm that goes off under it is reached without moving. `Guard` in `heist_env/guard.py` keeps the position, queue and pace.
- **Sight**: the 3x3 square around the guard (r = 1), cut by walls using the line-of-sight rule. The guard's own cell and the entrance are in sight (the entrance is only safe from alarm zones). `guard_sight` in `heist_env/guard.py` gives the cells.
- Sight is checked from the guard's cell before it moves (after the agents' moves at stage 3), then after every cell it moves, so twice on a 2-cell step. A guard that does not move still checks from its cell. `caught_agents` in `heist_env/guard.py` does this.
- Any ground agent in sight is caught, including the hacker. One catch ends the episode as a loss (-1.5).

## Agents and actions

Three learning agents each pick exactly one action per step, and sending a message uses up that step's action. Each agent has its own GRU actor and no shared parameters.

| Agent | Where | Actions | Count |
| --- | --- | --- | --- |
| Thief | On the grid | UP, DOWN, LEFT, RIGHT, STAY, STEAL, EXIT, REPORT_ALARM, REPORT_GUARD, REPORT_DONE | 10 |
| Hacker | On the grid | UP, DOWN, LEFT, RIGHT, STAY, HACK, RELEASE, TRIP, EXIT, REPORT_ALARM, REPORT_GUARD, REPORT_DONE | 12 |
| Communicator | Off the grid | SILENT; GO_PAINTING, GO_EXIT, WAIT, GUARD_WARNING to the thief or the hacker; GO_ALARM to the hacker | 10 |

Action rules and masks:

- A move goes one cell. Moving into a wall or padding cell leaves the agent where it is (this is **not** masked). Both ground agents may stand on the same cell.
- STEAL: thief only, only on the painting cell, only while not carrying, and only while the hacker holds the painting's alarm disabled. The hold is read at the start of stage 4, before the hacker's own HACK or RELEASE, so it is the hold the mask showed: a HACK on the steal step comes one step too late, and a RELEASE on it comes after the steal. This keeps the hacker needed in the no-alarm-penalty ablation, where setting off the painting's alarm would otherwise cost nothing. A STEAL sent against the mask does nothing.
- EXIT: only on the exit cell, and only once the painting has been stolen, for both ground agents. An agent that follows its mask can therefore never exit early. The hacker has no carrying flag in its observation, so on the exit cell this mask is how it finds out the painting was stolen.
- HACK to start holding: hacker only, only inside an alarm zone.
- While holding, the hacker's only actions are HACK (keep holding) and RELEASE. It cannot move or transmit.
- TRIP: hacker only, only inside an alarm zone, only while not holding.
- GO_ALARM exists for the hacker only, so the thief never receives it.
- After a safe exit (after the steal), the agent leaves the grid, cannot come back, and can no longer move or use the radio. Its mask keeps only STAY, a no-op, because a mask with no valid action breaks the policy's sampling.
- The environment returns each agent's mask in `info["action_mask"]` every step. Each mask is padded with False to 12, the hacker's action count, because the codebase stacks the three masks into one array (change 10.6). The thief's and the communicator's entries 10 and 11 are always False.

### Action IDs

These IDs are fixed here so the environment, the configs and the tests agree. They follow the order of the tables above.

| ID | Thief | Hacker | Communicator |
| --- | --- | --- | --- |
| 0 | UP | UP | SILENT |
| 1 | DOWN | DOWN | GO_PAINTING -> thief |
| 2 | LEFT | LEFT | GO_EXIT -> thief |
| 3 | RIGHT | RIGHT | WAIT -> thief |
| 4 | STAY | STAY | GUARD_WARNING -> thief |
| 5 | STEAL | HACK | GO_PAINTING -> hacker |
| 6 | EXIT | RELEASE | GO_EXIT -> hacker |
| 7 | REPORT_ALARM | TRIP | WAIT -> hacker |
| 8 | REPORT_GUARD | EXIT | GUARD_WARNING -> hacker |
| 9 | REPORT_DONE | REPORT_ALARM | GO_ALARM -> hacker |
| 10 | — | REPORT_GUARD | — |
| 11 | — | REPORT_DONE | — |

**Agent order**: thief 0, hacker 1, communicator 2, the order of the agent table above. The tuple of observations, the list of rewards, the list of actions and `info["action_mask"]` all use this order.

## Communication protocol

Agents learn **when and to whom** to talk, not what to say: each message has a fixed type, and the environment fills in any coordinates.

| Message (ID) | Sender (action ID) | Receiver | Environment fills in | Receiver sees at t+1 |
| --- | --- | --- | --- | --- |
| NONE (0) | Nobody: nothing was sent on that line (the ground agent didn't report and the communicator didn't send to it, e.g. SILENT (0)) | The agent at each end of the line | Nothing | NONE in the slot for that line, all-zero payload |
| REPORT_ALARM (1) | Thief (7) or hacker (9) | Communicator | Position of the visible alarm nearest to the sender (inside its 5x5 window). If none is visible, it is still allowed and carries no position | REPORT_ALARM in the slot for the sender's line, with that alarm's position or no position. A delivered position marks the alarm on the communicator's map |
| REPORT_GUARD (2) | Thief (8) or hacker (10) | Communicator | The guard's position, if the sender can see it. Otherwise it is still allowed and carries no position | REPORT_GUARD in the slot for the sender's line, with the guard's position or no position. A delivered position becomes the guard's last reported position |
| REPORT_DONE (3) | Thief (9) or hacker (11) | Communicator | Nothing. Hacker: done with its alarm task, sent while not holding (before a HACK or after a RELEASE), since a holding hacker cannot transmit. Thief: painting stolen | REPORT_DONE in the slot for the sender's line, no position. The line tells the communicator which of the two meanings it is |
| GO_PAINTING (4) | Communicator (1 to the thief, 5 to the hacker) | Thief or hacker | The painting's position | GO_PAINTING in the receiver's slot, with the painting's position |
| GO_EXIT (5) | Communicator (2 to the thief, 6 to the hacker) | Thief or hacker | The exit's position | GO_EXIT in the receiver's slot, with the exit's position |
| GO_ALARM (6) | Communicator (9) | Hacker only | The known alarm nearest to the hacker. If no alarm is known, it is still allowed and carries no position | GO_ALARM in the hacker's slot, with that alarm's position or no position |
| WAIT (7) | Communicator (3 to the thief, 7 to the hacker) | Thief or hacker | Nothing | WAIT in the receiver's slot, no position |
| GUARD_WARNING (8) | Communicator (4 to the thief, 8 to the hacker) | Thief or hacker | The guard's last reported position | GUARD_WARNING in the receiver's slot, with that position |
| DROPPED (9) | Nobody: the ground agent and the communicator transmitted on the same line in the same step (not with the full-duplex switch) | Both: the ground agent on that line and the communicator | Nothing | DROPPED in the slot for that line, all-zero payload, on both sides |

What the receiver sees: every delivered message shows up one step later in the receiver's message slot (see Observation layout), as a one-hot over the 10 message IDs plus the payload (x, y, `has_position`). A message with no position has an all-zero payload. A ground agent has one slot, for its own line. The communicator has two, thief line then hacker line. A slot reads NONE when nothing arrived on that line and DROPPED after a collision on it.

Filling in positions (`report_position` and `instruction_position` in `heist_env/radio.py`):

- **Nearest** (REPORT_ALARM, GO_ALARM) means the fewest BFS walking steps (`bfs_distances`), so walls count. Ties go to the lowest row, then the lowest column. A cell the agent can't reach is skipped.
- **Visible** (REPORT_ALARM, REPORT_GUARD) means inside the sender's 5x5 window and passing the line-of-sight check, the same rule as the ground window.
- Alarm positions come from the alarm list, so the painting's alarm can be reported. GO_ALARM picks only from the alarms the communicator knows.
- Positions are filled in stage 2 from the positions at the start of the step.

Line rules:

- Each ground agent has its own line to the communicator.
- Both ground agents can transmit in the same step; both messages are delivered.
- The communicator transmits to one agent per step.
- If a ground agent transmits on its line in the same step the communicator transmits on that line, **both messages on that line are dropped**, and both the ground agent and the communicator see "dropped".
- A message sent at step t arrives at step t+1.
- Ground agents never hear each other, and never hear the other agent's line.
- A frozen (holding) hacker cannot transmit.
- An agent that has exited after the steal cannot transmit.
- Sent and dropped counts are kept per agent for the metrics.
- Ablation switches: **no communication** (every message action masked; the communicator can only choose SILENT) and **full-duplex** (the drop rule never fires).

### Message IDs

Used for the message slot in every observation. Fixed here so the environment, the configs and the tests agree.

| ID | Message |
| --- | --- |
| 0 | NONE (nothing received this step) |
| 1 | REPORT_ALARM |
| 2 | REPORT_GUARD |
| 3 | REPORT_DONE |
| 4 | GO_PAINTING |
| 5 | GO_EXIT |
| 6 | GO_ALARM |
| 7 | WAIT |
| 8 | GUARD_WARNING |
| 9 | DROPPED (a collision on this line) |

## Observations and true state

Ground agents see a 5x5 window around themselves, the communicator sees the map without alarms or the guard, and only the critics see the true state, only during training. Every observation carries the normalised time tau = t / T_max.

| Who | Sees |
| --- | --- |
| Thief and hacker | A 5x5 window centred on itself, cut by walls using the line-of-sight rule, with channels for wall, floor, exit, painting, alarm zone and its state (Armed or Disabled), the other ground agent and the guard (each only if inside the window), with the painting gone once it is stolen; its own (x, y); carrying the painting (thief); holding an alarm (hacker); the message received this step, or none, or dropped; tau |
| Communicator | The 16x12 padded layout (walls, exit, painting); alarms it has been told about; the guard's last reported position; both ground agents' positions; messages received this step on each line, or none, or dropped; tau |
| Critics (training only) | The true state: layout; every alarm's position and state; the guard's position, alert queue and search pace; both ground agents' positions; the communicator's map (the alarms it has been told about and the guard's last reported position); the message each agent receives this step; whether the painting is carried; whether the hacker is holding; whether the thief has been inside the held zone during this hold; t. Passed through `info` |

### Observation layout

Written out so both sessions build the same tensors.

**Positions in observations** (own x and y, and every message payload) are frame positions, so they point at the same cell as the communicator's grid: the map position is shifted by the centring offset, then x = col / (frame width - 1) and y = row / (frame height - 1), each from 0 to 1. `scale_position` in `heist_env/observations/helper.py` does this.

**Ground agent** (thief and hacker), a tuple of:

1. A 5x5 grid with 8 channels, centred on the agent: `wall`, `floor`, `exit`, `painting`, `alarm_zone`, `alarm_disabled`, `other_ground_agent`, `guard`. Cells outside the map count as wall. Cells that fail the line-of-sight check from the agent read as all-zero (unseen). `alarm_disabled` is only meaningful where `alarm_zone` is set. Once the painting is stolen, `painting` reads 0 for every agent (the cell still reads as `floor`): the hacker has no carrying flag, so this is how it sees the steal. Only the ground window changes; the communicator's grid and the true state still show the painting. The cue only works while the painting cell is in the hacker's window, but it does let the hacker learn of the steal without the radio, so report it next to the no-communication results (research question 2).
2. A scalar vector: own x, own y (normalised by the 16x12 frame), `carrying` (thief; always 0 for the hacker), `holding` (hacker; always 0 for the thief), tau.
3. A message slot: a one-hot over the 10 message IDs, plus the payload (x, y, `has_position`). The payload is all zeros when the message carries no position.

**Communicator**, a tuple of:

1. A 16x12 grid with 7 channels: `wall`, `exit`, `painting`, `known_alarm`, `guard_last_reported`, `thief`, `hacker`.
2. A scalar vector: tau.
3. Two message slots, one per line (thief line, then hacker line), each in the same format as the ground agent's slot.

**True state** (critics, `info["state"]`): one flat float32 vector of fixed length, `true_state_size` in `heist_env/observations/critic_obs.py` (2,370 with the default config), in this order:

1. 12 grids the size of the 16x12 frame, flattened row by row: `wall` (padding included), `exit`, `painting`, `alarm` (every alarm, the painting's included), `alarm_zone_armed`, `alarm_zone_alert`, `alarm_zone_disabled`, `guard`, `thief`, `hacker`, `known_alarm`, `guard_last_reported`. An agent that has exited is not drawn. The last two are the communicator's map, which decides what GO_ALARM and GUARD_WARNING carry.
2. The guard's alert queue, oldest first: `N_max` + 1 slots of (x, y, `present`), positions scaled like every other; unused slots are zero.
3. Four message slots, each in the same format as the ground agent's slot: what the thief, the hacker and the communicator (thief line, then hacker line) receive this step.
4. `carrying`, `holding`, tau, `guard_pace`, `hold_used`. tau stands in for t. `guard_pace` is the cells the guard moves on its next search step, divided by the largest pace (0.5 or 1 with the 1, 2 pace), and 0 while it patrols or with the guard switch off. `hold_used` is whether the thief has been inside the held alarm's zone during this hold (see Reward shaping); the grids can't show it, and it changes later rewards. Every value is between 0 and 1.

The true state holds everything the environment keeps between steps that changes a later step or reward, apart from the guard's random patrol choice. Two things are left to follow from the grids: an agent that has exited (its grid is empty) and the map's `T_max` (from the wall grid). Whether an alarm has already caught the thief on this visit is left out too: inside an Armed or Alert zone the thief has always been caught, and RELEASE clears it for a Disabled zone.

### What goes in `info`

Every step, for every agent:

- `info["action_mask"]`: that agent's mask over its own action set, padded with False to 12 (see Action rules and masks).
- `info["state"]`: the true state above, for the critics during training only.

On the episode's last step, `info` also carries the metrics (outcome; catch; timeout; steps to win; alarm trips; messages sent and dropped per agent; hold lengths; TRIP count; the episode's reward-shaping total; whether the painting was stolen; how many times each message was sent; which agent was caught, whether the hacker was holding or the thief carrying, and whether the guard was searching), which is what the evaluation script reads.

In training runs, the config's `heist_env.metrics:HeistMetrics` wrapper turns that last step's `info["metrics"]` into flat numbers under `heist/` keys (and drops `state` and `action_mask` from it), because the codebase's CSV logger can only average plain numbers. Every key is present in every episode; ratios such as steps to win or drop rate are worked out from the CSV (see `heist_env/metrics.py`). `gym.make("Heist-v0")` on its own is unchanged.

## Step order, episode end, rewards and time limit

Every step runs the same 9 stages in order:

1. All agents choose their actions at the same time.
2. Messages are resolved: if a ground agent and the communicator transmit on the same line this step, both messages are dropped. Delivered messages arrive next step.
3. Moves.
4. STEAL, HACK, RELEASE, TRIP and EXIT.
5. Alarm checks.
6. The guard moves 1 or 2 cells and checks its sight after each cell.
7. Catch check.
8. Win, loss and time-limit checks.
9. New observations are sent.

Episode end:

| Outcome | When | Reward | Ends the episode |
| --- | --- | --- | --- |
| Win | The thief has the painting and both ground agents have used EXIT, nobody caught | +1 | Yes |
| Caught | The guard sees a ground agent | -1.5 | Yes |
| Timeout | t reaches `T_max` without a win | -2 | Yes |
| Early exit | Any ground agent uses EXIT before the painting is stolen. The mask rules out EXIT before the steal, so this only happens when an action is sent that ignores the mask | -2 | Yes, at once |
| Safe exit | An agent uses EXIT after the steal | 0 | No: the agent leaves the grid and is safe; the episode goes on until both are out |

These are the values the final runs trained with (the `full` stage of `configs/curriculum/final.yaml`), which `configs/env/heist.yaml` holds. The proposal had -1 for both a catch and a timeout. A catch costs less than a timeout, so hiding until the time limit is never the safe choice.

Per-step rewards, added on top: -c every step (c = 0.001), -0.125 each time the thief sets off an alarm, `rewards.steal` on the step the thief's STEAL takes the painting (once per episode; 0 in the final runs, +0.5 in the proposal), and the shaping bonus below. **All three agents get the same reward each step.**

```
r_t = -c + (-0.125 x alarms the thief set off) + end reward   (the outcomes above)
      + rewards.steal if the thief stole this step           (0 by default)
      + gamma x Phi(s') - Phi(s)                              (reward shaping)
```

### Reward shaping

Without it, random play never reaches the painting, so every episode ends near -1 and there is nothing to learn from. Shaping pays a small bonus for each step of progress along the team's route.

- **Route**: the steps a ground agent still has to take: the BFS steps (walls count) it has to walk, plus one for the EXIT action. Before the steal it runs to the painting and on to the exit, d(x, P) + d(P, E) + 1; after the steal, straight to the exit, d(x, E) + 1; 0 once the agent has used EXIT after the steal (an early exit does not count). The team's route is the thief's plus the hacker's, plus the two hold steps below. The hacker's route has the same shape as the thief's. Each step toward the painting's alarm zone pays the hacker at once, but no more in total than waiting on the exit, which pays the same amount at the steal. At the steal the hacker's route can only fall, since d(x, E) <= d(x, P) + d(P, E).
- **EXIT is the route's last step**, so using it after the steal earns one step's bonus. Without it, an agent on the exit cell would already have a route of 0, and leaving would pay nothing until the win.
- **The painting's hold adds one step before the steal**: the HACK the hacker still has to make, since STEAL needs that hold. Before the steal, while the hacker does not hold the painting's alarm (it holds nothing, or a hall alarm), the team's route is one step longer. The HACK that starts the hold removes the step, so it pays one step's bonus; without it, nothing pays the hacker for the hold until the steal, and the first steal is found by luck. Paying it through Phi keeps it from being farmed: a RELEASE before the steal puts the step back, so a HACK/RELEASE loop earns the same discounted return as standing still. After the steal the step is never owed again.
- **A finished hold adds one step**: the RELEASE the hacker still has to make. While the hacker holds an alarm the thief no longer needs, its route is one step longer. For the painting's alarm, the hold is finished once the thief carries the painting and is outside the zone. For a hall alarm, it is finished once the thief has been inside the zone during this hold (`hold_used`) and is outside it now. An exited thief is outside every zone. RELEASE removes the step, so it pays one step's bonus, as EXIT does. Paying it through Phi keeps it from being farmed: a new HACK puts the step back, so a HACK/RELEASE loop earns the same discounted return as standing still, and a new hall hold starts unused, so its RELEASE pays nothing. Starting a hall hold costs nothing while the thief still needs it (starting the painting's hold before the steal pays a step, see above), and the thief's step out of a held zone earns nothing, since its route falls by one as the hacker's grows by one. `hold_used` is set to False when there is no hold and to True while the thief is inside the held zone, and otherwise keeps its value; `step` updates it after stage 4, before Phi(s').
- **Potential**: Phi(s) = -`shaping_scale` x (team's route left) / (team's route at the start). Both agents start on the entrance with nothing held, so the starting route is 4 x d(E, P) + 3 (47 on the baseline map): both agents there and back, two EXIT steps and the HACK on the painting's alarm. Dividing by it makes the whole route worth `shaping_scale` on every map: Phi runs from -`shaping_scale` at the start to 0 with both agents out.
- **Bonus**: each step adds F = gamma x Phi(s') - Phi(s), worked out after stage 8, so it sees the step's moves, steal and exits.
- **gamma is the algorithm's discount.** The environment has no shaping discount of its own: the codebase passes `algorithm.gamma` to `HeistEnv.__init__` as `gamma` (change 10.10, switched on by `pass_gamma` in `configs/env/heist.yaml`), so the two can never differ and there is one number to change. Code that builds the environment outside the codebase (the tests, `heist_env/benchmark.py`) reads it from `configs/algorithm/heist_ia2c.yaml`.
- **Phi is not reset to 0 on the last step.** A loss keeps the penalty for the route it left unfinished, and a win ends with both agents out, at Phi = 0. Over an episode the discounted bonus sums to gamma^T x Phi(s_T) - Phi(s_0), never more than `shaping_scale`. The plain sum (the `shaping` metric) can be slightly more while gamma is below 1: each step adds (1 - gamma) x |Phi(s')| on top. With the reset (the standard form, which keeps the best strategy unchanged), the bonus sums to the same amount in every episode and cancels out of the advantage once the critic learns it (Wiewiora, 2003); the first shaped run learned nothing. Without it, a loss closer to the goal scores better than one far from it. A win still beats every loss: the best loss (both agents on the exit cell, never using EXIT) is two EXIT steps short of a win's shaping, and the end reward widens the gap.
- **gamma below 1**: standing still then earns (1 - gamma) x |Phi|. At 0.999 and `shaping_scale` 1 that equals the step cost at the start, so idling costs nothing. Some baseline runs set the shaping discount alone to 1.0 so that standing still earned nothing; that is no longer possible, because the environment now always uses the algorithm's gamma.
- **Off switches**: `shaping_scale` 0 turns shaping off and `rewards.steal` 0 turns the steal reward off. The step tests use both to check the spec's reward on its own.
- **Reporting**: the episode's shaping total is in the metrics (`shaping`, CSV `heist/shaping`), so the unshaped return is the return minus it. Report the win rate and the unshaped return, not the shaped return.
- `_potential`, `_team_route`, `_route`, `_hold_start_step`, `_finished_hold_step` and `_update_hold_used` in `heist_env/env.py` do this; `tests/test_reward_shaping.py`, `tests/test_hold_start_shaping.py` and `tests/test_hold_release_shaping.py` test it.

Two ablations change these rewards (see Experiments and metrics): **no alarm penalty** sets the -0.125 to 0, and **single exit reward** keeps only the +1 for a win and sets every other reward, the step cost, the steal reward and the shaping (`shaping_scale`) to 0.

Time limit, where N is the number of non-wall cells:

```
T_max = 2N + ceil(N / 4)
```

The environment ends the episode at `T_max` itself, and the codebase's time-limit wrapper is turned off. The total step cost of a full timeout, c x `T_max`, must stay at or below 0.5 on every map size. The largest map (16x12, no walls, N = 192) gives `T_max` = 432 and c x `T_max` = 0.432.

The codebase still needs its own `time_limit` key: `run.py` refuses to start without it, and `ac/train.py` uses it as the length of the A2C rollout buffer. `configs/env/heist.yaml` sets it to 432, the largest possible `T_max`, so every episode ends at its own `T_max` before the codebase's wrapper would fire. Change 10.3 removes the wrapper: the env key `time_limit_wrapper` (default `True` in the codebase's `default.yaml`, `false` in `configs/env/heist.yaml`) tells `make_env` whether to add it, so other environments keep it. The `time_limit` key stays for the buffer.

## Configuration values

Every number below lives in a Hydra config file, and the code holds none of them. The same values apply to every run and every algorithm. "Fixed" means the value is not tuned; it still lives in config.

The environment values are in `configs/env/heist.yaml`, and each row below names its key. Each key in that file except `name`, `time_limit`, `time_limit_wrapper`, `pass_gamma` and `wrappers` reaches `HeistEnv.__init__` as a keyword argument, because the codebase passes every env key it does not use itself to `gym.make`. The environment also gets `gamma`, the algorithm's discount, from the codebase (change 10.10). The last five rows are not environment values: the GRU switch (change 10.2) and the discount belong in the algorithm config, and seeds, evaluation episodes and the t-value belong in the experiment and evaluation configs.

| Setting | Value | Tunable range |
| --- | --- | --- |
| Baseline grid | 10x10 (set by `heist_env/maps/baseline.txt`, not a key) | Fixed |
| Map selection (`map`) | `null` (random training maps); see Grid and maps | — |
| Smallest grid (`min_map_size`) | (10, 10) as (width, height) | Fixed |
| Largest grid (`max_map_size`) | 16 wide x 12 high; (16, 12) as (width, height) | Fixed |
| Hall alarms per training map | 0 to `N_max` | — |
| `N_max` (`n_max_hall_alarms`) | 2 | 0 to 3 |
| Hall-alarm cap (`hall_alarm_cap`) | `null` (no cap): random maps get 0 to `N_max` hall alarms | `null`, or 0 to `N_max`: random maps get 0 to this many. For a curriculum stage only. `N_max` stays the same, so the true state keeps its length and a checkpoint from the stage loads in the next one. Map files ignore it |
| Unavoidable-alarm share (`unavoidable_alarm_share`) | `null` | `null`, or 0 to 1: the chance a random map must have an unavoidable hall alarm (every entrance-to-painting path enters its zone). Needs at least one hall alarm allowed. For a curriculum stage only; map files ignore it. `is_avoidable` in `heist_env/alarms.py` checks one alarm |
| Unavoidable alarm's distance from the entrance (`unavoidable_alarm_min_entrance_distance`) | `null`: hall alarms are placed at random until one is unavoidable, mostly next to the entrance | `null`, or 1 or more: the fewest BFS steps from the entrance to that alarm's zone, so it sits mid-map as on the evaluation maps. Needs a share above 0. For a curriculum stage only; map files ignore it |
| `D_min` (`guard_spawn_min_distance`) | 6 | 4 to 8 |
| Painting minimum distance from entrance (`painting_min_distance`) | 10 | Steps of 1 |
| Largest wall share of a random map's interior (`max_wall_density`) | 0.2 | 0.0 to 0.5 |
| Random-map draws per seed before giving up (`map_generation_attempts`) | 100 | 100 to 1000 |
| Alarm radius r (`alarm_radius_small`, `alarm_radius_large`, `alarm_radius_max_side`) | 1 (both sides 12 or less), 2 (wider) | Fixed |
| Guard sight radius (`guard_sight_radius`) | 1 | Fixed |
| Guard search pace (`guard_search_pace`) | 1, 2, 1, 2 cells per step | Fixed |
| Chance a patrol step moves rather than stays (`guard_patrol_move_probability`) | 0.1 (the proposal had 0.5) | 0 (always stays) to 1 (always moves) |
| Ground observation window (`ground_observation_window`) | 5x5 | Fixed |
| `T_max` (`t_max_cells_multiplier`, `t_max_leeway_divisor`) | 2N + ceil(N / 4) | Leeway can be tuned |
| Codebase time limit (`time_limit`) | 432, the largest `T_max` | Fixed |
| Codebase time-limit wrapper (`time_limit_wrapper`) | off, so the environment ends each episode at its own `T_max` | Fixed |
| Codebase wrappers (`wrappers`) | `[FlattenObservation, "heist_env.metrics:HeistMetrics"]`: each agent's observation tuple becomes one flat vector, as the training loop needs; the last step's metrics become flat numbers for the CSV log | Fixed |
| Step cost c (`step_cost`) | 0.001 | c x `T_max` <= 0.5; 0 for the single-exit-reward ablation |
| Win reward (`rewards.win`) | +1 | — |
| Caught (`rewards.caught`) | -1.5 (the proposal had -1) | 0 for the single-exit-reward ablation |
| Timeout (`rewards.timeout`) | -2 (the proposal had -1) | 0 for the single-exit-reward ablation |
| Early exit (`rewards.early_exit`) | -2 | 0 for the single-exit-reward ablation |
| Safe exit (`rewards.safe_exit`) | 0 | — |
| Thief sets off an alarm (`rewards.alarm_triggered`) | -0.125 | 0 for the no-alarm-penalty and single-exit-reward ablations |
| Thief steals the painting (`rewards.steal`) | 0 (the proposal had +0.5, once per episode) | 0 turns it off; 0 for the single-exit-reward ablation |
| Reward-shaping scale (`shaping_scale`) | 1.0: the whole route's worth, on every map | 0 turns shaping off; 0 for the single-exit-reward ablation |
| Pass the algorithm's discount to the environment (`pass_gamma`) | on, so reward shaping uses `algorithm.gamma` (change 10.10); there is no separate shaping discount | Fixed |
| No-communication switch (`no_communication`) | off | on for its ablation |
| Full-duplex switch (`full_duplex`) | off | on for its ablation |
| Guard switch (`guard`) | on | off spawns no guard; shapes stay the same |
| Letters on the agents in rendered frames (`render_letters`) | on | Drawing only |
| GRU per agent | on for all three | thief and hacker off for the memoryless ablation |
| Discount gamma (`algorithm.gamma` in `configs/algorithm/heist_ia2c.yaml` and `heist_maa2c.yaml`) | 0.999 (the codebase's default is 0.99) | Also the reward-shaping discount, passed to the environment |
| Seeds per configuration | 3; 1 for three ablations (see Experiments and metrics) | Fixed |
| Evaluation episodes per seed per map (`episodes` in `configs/eval/heist.yaml`) | 500 | Fixed |
| t-value for a 90% CI | 2.920 with 3 seeds, 2.132 with 5 | Fixed |

## Framework

The learning side is the **MARL book's codebase** (Albrecht, Christianos & Schäfer, 2024), forked into the project and cited in the README and the report. We take it as it comes: IA2C, MAA2C, MAPPO and QMIX, Hydra configs, CSV or Weights & Biases logging, checkpoints, the evaluation script, and imageio video.

- **Environment API**: Gymnasium, below 1.0 as the codebase pins it, written in the codebase's style: tuple observation spaces, a list of rewards (one per agent), and masks in `info["action_mask"]`.
- **Libraries**: Python 3.12.10, numpy, Black, flake8, pytest (required). Optional: Pillow (drawing frames for `render()` and videos; the `render` extra, and the codebase installs it through imageio), pygame-ce (live window) and scipy. **Not used: PettingZoo.**
- **Compute**: Ethan's PC with an RTX 5070.

Changes we make inside the codebase:

| # | Change |
| --- | --- |
| 10.1 | `get_value`: the critic takes its own agent's history plus the true state, not all agents' observations joined |
| 10.2 | A GRU switch per agent instead of one switch for all actors |
| 10.3 | Turn off the time-limit wrapper through the env key `time_limit_wrapper` (off for Heist, on by default for other environments); the environment ends at `T_max` |
| 10.4 | The evaluation script, `heist_env/evaluate.py` (`python -m heist_env.evaluate <run folder> ...`), outside `codebase/`: it plays a run's checkpoint on every map in `configs/eval/heist.yaml` (the 6 evaluation maps, then `baseline`; 500 episodes each, episode i with seed `base_seed` + i) and writes one row per episode to `episodes.csv` and one row of metrics per map to `maps.csv`. Each map's environment is `configs/env/heist.yaml` with only the run's own `ablation_keys` copied from its `config.yaml`, never the last curriculum stage's settings, and without the `HeistMetrics` wrapper, so the hold list is kept |
| 10.5 | The plot script shows 90% confidence intervals instead of standard deviation |
| 10.6 | `get_dist` cuts each padded action mask to its agent's own action count before masking the logits |
| 10.7 | `record_episodes` (A2C and QMIX) saves videos at the environment's `render_fps` instead of the recorder's default 30 |
| 10.8 | `record_episodes` (A2C and PPO) turns each agent's observation into its own tensor, since the agents' observations differ in length |
| 10.9 | `utils/envs.py` accepts a `module:Class` entry in the env `wrappers` list, so the config can add wrappers from `heist_env` |
| 10.10 | `run.py` and `eval.py` pass `algorithm.gamma` to `make_env`, which hands it to the environment as `gamma` when the env key `pass_gamma` is set (on for Heist, off by default for other environments), so reward shaping always uses the algorithm's discount |
| 10.11 | The A2C and PPO updates keep the done flag set on every padded step after an episode's end (`dones_after_end` in `utils/utils.py`), so an n-step return never adds the critic's value of a padded step. Heist episodes end before the 432-step buffer is full, and without this the last `n_steps` - 1 returns of every episode were wrong |
| 10.12 | The A2C and PPO updates add two numbers to the log: `grad_norm`, the size of the gradient before clipping, and `update_norm`, the size of the change the optimiser step made to the parameters (`optimiser_step` in `ac/model.py`). Training is unchanged. Each CSV row holds one update only, so a diagnostic run sets `algorithm.eval_interval=0` to write a row for every update |
| 10.13 | The A2C and PPO updates refresh the target critics on an update count (`update_target` in `ac/model.py`, the pattern of the codebase's DQN), once every `target_update_interval_or_tau` (200) updates. The codebase checked `step % 200 == 0`, where `step` counts environment steps and grows by rollout length x `parallel_envs`, so the refresh came at random updates, about 1 in 25 with 48 environments |
| 10.14 | A rollout logs an episode only if it trained on it (`if d and running[i]` in `ac/train.py`), so a log row holds at most one episode per environment (48). An environment that finished early kept stepping, and each later episode it finished was logged too, though the buffer never stored its steps. Short episodes were logged several times, up to 1,820 episodes in one row |
| 10.15 | `algorithm.load_path` (default `null`, in the codebase's `default.yaml`): the absolute path of a checkpoint a run saved. `main` in `ac/train.py` loads it into the model it has just built, before training (`load_checkpoint`), so a curriculum stage can start from the stage before it. The optimiser starts fresh, and the step count starts at 0. A relative path, a missing file or a checkpoint that does not fit the model stops the run. The model must be built the same way as the saved one, which is why a stage changes `hall_alarm_cap` and never `n_max_hall_alarms` |
| 10.16 | `algorithm.stop_when` (default `null`, in the codebase's `default.yaml`) stops a run once it is good enough, so a curriculum stage moves on at a gate and not after a fixed step count. It holds `window` (the environment steps the means are taken over), `min_steps` (no stop before this many steps) and `conditions`, a list of `{metric, at_least}` or `{metric, at_most}` on a finished episode's info keys, such as `{metric: heist/win, at_least: 0.95}`. `Gate` in `utils/gate.py` keeps the episodes of the last `window` steps and passes when the window is full and every condition holds on their means. Every run, with a gate or not, ends by saving `checkpoints/model_s<step>.pt` and writing `gate.json` (steps used, whether the gate passed, the means, the checkpoint's path) in the run's folder (`finish_run` in `ac/train.py`). A bad setting or a metric the episodes don't have stops the run |

## Learning approach

IA2C and MAA2C differ **only** in what the critic sees; everything else (actors, environment steps, tuning budget) is identical so the comparison is fair.

| Algorithm | Role | Critic input |
| --- | --- | --- |
| IA2C | Baseline | The agent's own history only |
| MAA2C | Main solution | The agent's own history plus the true state |
| MAPPO | First backup | Same as MAA2C |
| QMIX | Last backup | Mixer reads the true state |

- Formal model: a partially observable stochastic game with a common reward (Albrecht et al., 2024, §3.4–3.5). Each agent sees part of the state, all three act at the same time, and all get the same reward. Each agent has its own actor and its own critic.
- All methods are recurrent: every agent runs a GRU over its history of observations and messages.
- **Backup gate (Nov 21)**: if MAA2C fails to learn, or its mean win rate is below IA2C's with non-overlapping 90% CIs, switch to MAPPO and tune it. If MAPPO also fails, try QMIX. If all fail, the report concludes IA2C is better in this setting.
- Both algorithms get the same environment steps and the same tuning budget. Nothing is tuned on the evaluation maps.
- Reproducibility: fixed seeds in config; a README whose commands reproduce a main run and its evaluation from a fresh clone; the book's codebase and every AI use cited.

Key references (details in the design doc's literature review):

- Albrecht, Christianos & Schäfer (2024), *Multi-Agent Reinforcement Learning*, §3.4–3.5, §9.3.2, §9.4.2, §9.5.3
- Mnih et al. (2016), A3C (we use the synchronous A2C)
- Lowe et al. (2017), MADDPG (centralized critic); the speaker-listener game our environment extends
- Yu et al. (2022), MAPPO
- Rashid et al. (2020), QMIX
- Foerster et al. (2016) learned messages; Kim et al. (2019) channel scheduling; Singh et al. (2018) learned silence; Xiao et al. (2022) multi-step actions

## Experiments and metrics

The final-run plan (Nov 24) replaces the proposal's 35 runs. `configs/curriculum/README.md` has the run list and the steps to run it.

| Run set | Configurations | Seeds | Runs |
| --- | --- | --- | --- |
| Main | MAPPO (the backup gate triggered, so it takes MAA2C's place) | 3, plus 4 and 5 if time allows | 3 to 5 |
| Comparison | IA2C, MAA2C | 3 each | 6 |
| Ablations (MAPPO) | No communication; full-duplex radio | 3 each | 6 |
| Ablations (MAPPO) | Memoryless ground agents; no alarm penalty; single exit reward | 1 each | 3 |

- **Curriculum**: every run trains from scratch through the 8 stages of its `configs/curriculum/final*.yaml` file, 150M steps a seed. Each stage starts from the one before it and ends at its gate or its step cap.
- **Values that differ from the proposal**: the guard's patrol probability is 0.1, not 0.5; a catch costs -1.5 and a timeout -2, not -1 each; the steal pays 0, not +0.5. These are the `full` stage's values and the defaults in `configs/env/heist.yaml`. Earlier curriculum stages set their own (see `configs/curriculum/final.yaml`). No training map is forced to have an unavoidable hall alarm.
- **The spec's 6 evaluation maps** stay in `heist_env/maps/` and `configs/eval/heist.yaml`, for the tests and for a second result. The final evaluation does not use the 3 with an unavoidable hall alarm.
- The report states each difference from the proposal (listed in `configs/curriculum/README.md`).

**Smoke runs** are short IA2C runs that came before the final runs, in this order, to check that the team can learn at all:

1. The baseline map, with the guard (passed Nov 11).
2. Random maps with no hall alarms (`n_max_hall_alarms: 0`).
3. The full config.

If a smoke run stops learning, run the baseline map with `guard: false` to find the bug.

Evaluation: each seed's last checkpoint plays 500 episodes on each of the 8 maps of `configs/eval/final.yaml` (`baseline`, then 7 maps, none with an unavoidable hall alarm), with the run's own patrol speed and rewards. The primary result is the win rate on the 7 maps, reported as the mean across the seeds with a 90% confidence interval, `mean +/- t * s / sqrt(n)`, where s is the standard deviation across the n seeds and t is 2.920 for 3 seeds or 2.132 for 5. A one-seed ablation has no interval.

Secondary metrics, read from each episode's last `info`: catch rate, timeout rate, steal rate, steps to win, alarm trips, messages per agent, drop rate, hold lengths, TRIP count, and the unshaped return (return minus the shaping total).

Charts for the report and the defence: learning curves (win rate against environment steps, both algorithms, 90% CI band); win rate per evaluation map; ablation comparison; secondary metrics table; one figure per research question.

## Research questions

| # | Question | Measured by |
| --- | --- | --- |
| 1 | Does the hacker learn how long to hold an alarm disabled so the thief can cross the whole zone? | Hold length against the steps the thief needs to cross the zone |
| 2 | Does the team learn when to transmit and when to stay silent? | Messages per agent, drop rate, and the no-communication win rate |
| 3 | Does the team learn to use false-alarm decoys? | TRIP count, and win rate in episodes with a TRIP |

Stub anchor: a mix of B/C (blocked channels) and D (freeze event). F (learning adversary) is a possible extension, not part of the base project.

## Out of scope for the base project

- Vents (possible later extension)
- Learning message content (Zinovi said a fixed format is fine; extension if time allows)
- A per-agent memory limit (removed)
- Map staleness levels: the communicator's marks never fade
- A learned guard (possible extension, stub F; Zinovi confirmed we don't have to train it)
- VMAS (Zinovi approved a custom grid)
- PettingZoo

## Open design questions (not decided yet; do not assume an answer in code)

- [ ] Logging: CSV or Weights & Biases
- [ ] Hyperparameters and the shared tuning budget (the same for both algorithms). The Heist algorithm configs start from learning rate 1e-4 and gradient clipping 0.5, the values every winning run used (the codebase's defaults are 3e-4 and off); both are starting values until tuning. The baseline-map runs for 4.3 also used entropy coefficient 0.01 as a command-line override (the configs keep 0.001).
- [x] Reward-shaping discount: it is the algorithm's gamma, always. The `shaping_gamma` key is gone and the codebase passes `algorithm.gamma` to the environment (change 10.10). Setting the shaping discount alone to 1.0, as some baseline runs did, is no longer possible.
- [ ] The install, training and evaluation commands for "How to run and test" and the README
- [x] Map selection: only the smoke runs use the baseline map (the first one, and the `guard: false` fallback); the 35 runs train on random maps (see Experiments and metrics)
- [ ] GUARD_WARNING before any guard has been reported: does it carry no position (like the other messages), or is it masked?
- [ ] Messages to an agent that has exited: can the communicator still send to it, or are those actions masked?
- [x] Where the environment code and tests live in the repo (decided):
  - `heist_env/`: the environment package. Its `__init__.py` registers `Heist-v0` with gymnasium.
  - `heist_env/maps/`: the map files (`baseline.txt`, the 6 evaluation maps listed under Evaluation maps and the 4 under Final evaluation maps), shipped with the package.
  - `tests/`: pytest tests for `heist_env`.
  - `configs/env/`: our Hydra env configs, added on top of the codebase's with `--config-dir configs`.
  - `pyproject.toml`: makes `heist_env` installable (`pip install -e .`) and excludes `codebase/` from Black.
  - `run.py` finds the environment through `env.name: heist_env:Heist-v0`; gymnasium imports `heist_env` before `gym.make`.

Everything else in this file is decided. If a question comes up that this file does not answer, settle it in the requirements doc first, then bring it here in a pull request.
## Codebase

- `codebase/` holds the MARL book codebase: https://github.com/marl-book/codebase, master at commit 23a5ed2, downloaded Oct 28 2026.
- Citation: Albrecht, Christianos & Schäfer (2024), *Multi-Agent Reinforcement Learning: Foundations and Modern Approaches*, MIT Press.
- `codebase/` stays unchanged from upstream except through its own PRs, so every change we make shows as a diff.
- `codebase/` is excluded from Black (`pyproject.toml`) and flake8 (`.flake8`) at the repo root.

## Repo workflow

- `main` always works. Never commit to `main` directly.
- Before starting a card: `git checkout main` then `git pull`.
- Branch per card, named `<name>/<topic>`, e.g. `aiden/update-claude-md`.
- Commit small working steps and push at least daily.
- Open a pull request into `main` when the card is ready; the other person reviews it. Each of us must be able to explain all the code in Q&A.
- Squash and merge, then delete the branch.
- Keep model checkpoints, training runs, datasets and videos out of Git. Add their folders to `.gitignore`.

## Code style and tooling

- Python 3.12.10.
- Format with Black (default line length 88). Run it before every commit.
- Lint with flake8, configured to agree with Black: `max-line-length = 88`, `extend-ignore = E203, W503`.
- Editor: VS Code with the Microsoft Python extension (`ms-python.python`), plus the Microsoft Black Formatter (`ms-python.black-formatter`) and Flake8 (`ms-python.flake8`) extensions.
- Tests use pytest.
- Repo layout is decided: see "Where the environment code and tests live" under Open design questions. Ask before adding new top-level folders.

## How to run and test

- Install: `pip install -e ".[dev]"` (our package plus pytest, Black, flake8). The codebase's own install is in the README's Smoke run section.
- Tests: `python -m pytest` from the repo root (collects `tests/` only).
- Format and lint: `python -m black --check .` and `python -m flake8`. Both skip `codebase/`.
- Training, curriculum and evaluation commands: the README. The final runs: `configs/curriculum/README.md` and the queue scripts in the repo root.

## AI use

- Review every change Claude makes before committing it.
- Log each meaningful use as a new entry in `docs/ai-use.md` (a heading and a short field list, plus a row in its index), following the format and steps in that file (entry ID, date and contributor, tool, purpose, affected files, Kanban card, PR, human checks written as results). The course requires us to cite AI use.
- List the entry IDs in the PR description's "AI use" section.

## Where things live

- This repo: code, README, CONTRIBUTING.md, this file, technical notes, `docs/ai-use.md`.
- Shared Google Drive folder "COMP4900 Project": project brief, setup guide, design doc ("MARL - Project Proposal"), the requirements doc ("Heist on a Budget — Requirements and Attributes"), slides, recordings.
- TickTick "COMP4900 Project Kanban": tasks and owners.

## Key dates

- Tue Oct 20, 11:59 PM: Preliminary Project Design PDF (plus the video proposal Zinovi confirmed is required) — submitted
- Nov 21: backup decision gate (see Learning approach)
- Dec 6, 11:59 PM: outcome defence video and slides
- Dec 11, 11:59 PM: Project RnD report and GitHub link
