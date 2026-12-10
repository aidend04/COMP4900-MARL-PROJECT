# AI Use Log

This is our running record of AI assistance used in the project. It supports the course's AI citation requirement and links each use to the relevant work, files, and pull request.

Every entry's human checks record what was done, not what was planned. Each merged PR named below was approved on GitHub by the teammate who did not open it before it was merged; the checks say who, and whether they asked for changes first.

## Index

| Entry | Date | Who | Topic |
| --- | --- | --- | --- |
| [AI-001](#ai-001) | 2026-10-14 | Ethan | First CLAUDE.md |
| [AI-002](#ai-002) | 2026-10-17 | Aiden | Rubric review of the proposal draft |
| [AI-003](#ai-003) | 2026-10-17 | Aiden | Review comments on the proposal draft |
| [AI-004](#ai-004) | 2026-10-17 | Aiden | Episode time limit explained |
| [AI-005](#ai-005) | 2026-10-17 | Aiden | Per-agent vs. shared critic explained |
| [AI-006](#ai-006) | 2026-10-17 | Aiden | Suggested edits to the proposal draft |
| [AI-007](#ai-007) | 2026-10-17 | Aiden and Ethan | Slide ruleset for Claude Design |
| [AI-008](#ai-008) | 2026-10-17 | Aiden and Ethan | Proposal slide deck |
| [AI-009](#ai-009) | 2026-10-26 | Ethan | Task list review |
| [AI-010](#ai-010) | 2026-10-26 | Ethan | TickTick board restructure |
| [AI-011](#ai-011) | 2026-10-27 | Aiden | CLAUDE.md spec lock |
| [AI-012](#ai-012) | 2026-10-28 | Ethan | Tests, Black and flake8 setup |
| [AI-013](#ai-013) | 2026-10-28 | Ethan | Tile types |
| [AI-014](#ai-014) | 2026-10-28 | Ethan | Fixed map and reachability check |
| [AI-015](#ai-015) | 2026-10-29 | Aiden | Environment config |
| [AI-016](#ai-016) | 2026-10-29 | Aiden | Hall-alarm and config tests |
| [AI-017](#ai-017) | 2026-10-29 | Aiden | Communication protocol |
| [AI-018](#ai-018) | 2026-10-29 | Aiden | Agent, action and message IDs and masks |
| [AI-019](#ai-019) | 2026-10-29 | Aiden | Communicator map |
| [AI-020](#ai-020) | 2026-10-29 | Ethan | Bresenham line |
| [AI-021](#ai-021) | 2026-10-29 | Ethan | Line-of-sight code review |
| [AI-022](#ai-022) | 2026-10-29 | Aiden | Agent actions |
| [AI-023](#ai-023) | 2026-10-30 | Aiden | Line resolution |
| [AI-024](#ai-024) | 2026-10-30 | Ethan | Alarms |
| [AI-025](#ai-025) | 2026-10-30 | Ethan | Painting alarm |
| [AI-026](#ai-026) | 2026-10-31 | Ethan | Random map generator |
| [AI-027](#ai-027) | 2026-10-30 | Aiden | Hacker actions |
| [AI-028](#ai-028) | 2026-10-31 | Ethan | Padding and multiple map sizes |
| [AI-029](#ai-029) | 2026-10-31 | Ethan | Cut-off floor fix |
| [AI-030](#ai-030) | 2026-11-01 | Aiden | Message slot |
| [AI-031](#ai-031) | 2026-11-01 | Aiden | Communicator observation |
| [AI-032](#ai-032) | 2026-11-02 | Aiden | Ground observation |
| [AI-033](#ai-033) | 2026-11-02 | Aiden | True state |
| [AI-034](#ai-034) | 2026-11-02 | Aiden | Coordinate fill |
| [AI-035](#ai-035) | 2026-11-03 | Ethan | Guard spawn |
| [AI-036](#ai-036) | 2026-11-03 | Ethan | Guard patrol |
| [AI-037](#ai-037) | 2026-11-03 | Ethan | Guard search |
| [AI-038](#ai-038) | 2026-11-03 | Ethan | Guard queue |
| [AI-039](#ai-039) | 2026-11-04 | Ethan | Step function and reset |
| [AI-040](#ai-040) | 2026-11-05 | Aiden | Renderer |
| [AI-041](#ai-041) | 2026-11-06 | Aiden | Renderer review fixes |
| [AI-042](#ai-042) | 2026-11-06 | Aiden | Mask padding |
| [AI-043](#ai-043) | 2026-11-06 | Aiden | Flattened observations for training |
| [AI-044](#ai-044) | 2026-11-06 | Aiden | Videos with uneven observation lengths |
| [AI-045](#ai-045) | 2026-11-06 | Aiden | Map check: every walkable cell reachable |
| [AI-046](#ai-046) | 2026-11-06 | Aiden | Map check: overlapping alarm zones |
| [AI-047](#ai-047) | 2026-11-06 | Aiden | Map check: guard spawn cells |
| [AI-048](#ai-048) | 2026-11-06 | Aiden | Episode metrics |
| [AI-049](#ai-049) | 2026-11-07 | Ethan | Environment tests and speed check |
| [AI-050](#ai-050) | 2026-11-09 | Ethan | Line-of-sight ties |
| [AI-051](#ai-051) | 2026-11-09 | Aiden | Evaluation maps |
| [AI-052](#ai-052) | 2026-11-09 | Ethan | GRU on, no parameter sharing |
| [AI-053](#ai-053) | 2026-11-09 | Ethan | Per-agent GRU switch |
| [AI-054](#ai-054) | 2026-11-09 | Ethan | Action masks in the rollout |
| [AI-055](#ai-055) | 2026-11-10 | Ethan | Rollout mask test fix |
| [AI-056](#ai-056) | 2026-11-09 | Ethan | Time-limit wrapper off |
| [AI-057](#ai-057) | 2026-11-14 | Ethan | Guard on/off switch |
| [AI-058](#ai-058) | 2026-11-13 | Aiden | Potential-based reward shaping |
| [AI-059](#ai-059) | 2026-11-15 | Ethan | MAA2C critic input |
| [AI-060](#ai-060) | 2026-11-15 | Ethan | Matching IA2C and MAA2C configs |
| [AI-061](#ai-061) | 2026-11-16 | Aiden | Steal badge in rendered frames |
| [AI-062](#ai-062) | 2026-11-16 | Aiden | EXIT in the shaping route |
| [AI-063](#ai-063) | 2026-11-17 | Ethan | Guard stay-or-move patrol |
| [AI-064](#ai-064) | 2026-11-17 | Aiden | Complete true state |
| [AI-065](#ai-065) | 2026-11-17 | Aiden | EXIT masked until the steal |
| [AI-066](#ai-066) | 2026-11-17 | Aiden | Shaping uses the algorithm's gamma |
| [AI-067](#ai-067) | 2026-11-17 | Ethan | Training run defaults |
| [AI-068](#ai-068) | 2026-11-18 | Aiden | N-step returns at episode end |
| [AI-069](#ai-069) | 2026-11-18 | Aiden | Gradient and update norms in the log |
| [AI-070](#ai-070) | 2026-11-18 | Ethan | MAPPO config |
| [AI-071](#ai-071) | 2026-11-19 | Ethan | Hold-release shaping |
| [AI-072](#ai-072) | 2026-11-20 | Ethan | STEAL needs the painting's hold |
| [AI-073](#ai-073) | 2026-11-20 | Aiden | Training-run analysis and cherry-pick |
| [AI-074](#ai-074) | 2026-11-20 | Ethan | Two codebase bugs |
| [AI-075](#ai-075) | 2026-11-21 | Aiden | Curriculum 1.1: config defaults |
| [AI-076](#ai-076) | 2026-11-21 | Aiden | Curriculum 1.2: hold-start shaping |
| [AI-077](#ai-077) | 2026-11-21 | Aiden | Curriculum 1.3: hall-alarm cap |
| [AI-078](#ai-078) | 2026-11-21 | Aiden | Curriculum 1.4: load_path |
| [AI-079](#ai-079) | 2026-11-21 | Aiden | Curriculum 1.5: stop_when gate |
| [AI-080](#ai-080) | 2026-11-21 | Ethan | Curriculum 1.6: curriculum driver |
| [AI-081](#ai-081) | 2026-11-21 | Ethan | Curriculum 1.7: evaluation script |
| [AI-082](#ai-082) | 2026-11-21 | Aiden | Curriculum 1.10: IPPO config |
| [AI-084](#ai-084) | 2026-11-22 | Ethan | Curriculum driver fixes |
| [AI-086](#ai-086) | 2026-11-22 | Ethan | Start record fix for --start-from |
| [AI-087](#ai-087) | 2026-11-22 | Ethan | Unavoidable hall alarm share |
| [AI-088](#ai-088) | 2026-11-22 | Ethan | Unavoidable alarm away from the entrance |
| [AI-089](#ai-089) | 2026-11-24 | Aiden | Final-run schedule and queue scripts |
| [AI-090](#ai-090) | 2026-11-24 | Aiden | Presentation metrics |
| [AI-091](#ai-091) | 2026-11-25 | Ethan | Zero-win MAPPO seeds diagnosed |
| [AI-092](#ai-092) | 2026-11-25 | Aiden | Queue order for the restart |
| [AI-093](#ai-093) | 2026-11-29 | Ethan | IPPO runs |
| [AI-095](#ai-095) | 2026-11-30 | Ethan | Config defaults follow the full stage |
| [AI-096](#ai-096) | 2026-12-04 | Ethan | Repo clean-up |
| [AI-097](#ai-097) | 2026-12-07 | Ethan | Human checks and log layout |
| [AI-098](#ai-098) | 2026-12-07 | Ethan | Queue setup step points at `main` |
| [AI-099](#ai-099) | 2026-10-28 | Ethan | Codebase import |
| [AI-100](#ai-100) | 2026-10-28 | Ethan | Codebase setup and repo layout |
| [AI-101](#ai-101) | 2026-10-29 | Aiden | Hall-alarm limit in the map loader |
| [AI-102](#ai-102) | 2026-11-13 | Ethan | Guard switch and smoke-run order in CLAUDE.md |
| [AI-103](#ai-103) | 2026-11-14 | Ethan | Reward ablations in CLAUDE.md |
| [AI-104](#ai-104) | 2026-12-09 | Ethan | README reproduces a main run |
| [AI-105](#ai-105) | 2026-12-09 | Ethan | Code documentation pass |
| [AI-106](#ai-106) | 2026-12-09 | Ethan | AI-use log completed |
| [AI-107](#ai-107) | 2026-12-10 | Ethan | Results archive as a GitHub release |

## Entries

### AI-001

**First CLAUDE.md**

- **Date:** 2026-10-14
- **Contributor:** Ethan Abraham
- **Tool:** Anthropic, Claude Code (cloud session, then desktop app); model: Not shown (cloud session), Claude Opus 5.5 (desktop app)
- **What Claude did:** Built and refined CLAUDE.md with Claude, using the proposal as the baseline so Claude has the project's spec as context.
- **Files:** `CLAUDE.md`.
- **Human checks:** Aiden asked for changes on PR #2, then approved it.
- **PR:** [#2](https://github.com/aidend04/COMP4900-MARL-PROJECT/pull/2)

### AI-002

**Rubric review of the proposal draft**

- **Date:** 2026-10-17
- **Contributor:** Aiden D'Souza
- **Tool:** Anthropic, Claude (claude.ai, Project "COMP 4900-MARL"); model: Claude Opus 5.5
- **What Claude did:** Rubric review of the Draft tab of the proposal against the instructor's design-doc requirements: inconsistencies, gaps, risks, suggested fixes. Prompt: "Run a comprehensive review on the Draft tab of the MARL - Project Proposal…". Conversation is in the claude.ai Project.
- **Files:** Draft tab of [MARL - Project Proposal](https://docs.google.com/document/d/17HkHDRMuwPThTEuvaUXZlCOuXGG5NcDrOIlu-tjuJHo/edit) (review only, no text written).
- **Human checks:** Claude wrote no proposal text. The team settled each open design choice itself in the final proposal (submitted Oct 20) and the requirements doc (Oct 27). Ethan approved PR #5.
- **PR:** [#5](https://github.com/aidend04/COMP4900-MARL-PROJECT/pull/5)

### AI-003

**Review comments on the proposal draft**

- **Date:** 2026-10-17
- **Contributor:** Aiden D'Souza
- **Tool:** Anthropic, Claude (claude.ai) with Claude in Chrome; model: Claude Opus 5.5
- **What Claude did:** Posted 50 "[Claude review]" comments on the Draft tab, anchored to the passages flagged in AI-002. Corrected 4 that wrongly called pending suggestions "merged duplicates". Prompt: "make appropriate comments regarding the review into the draft doc…".
- **Files:** Draft-tab comments only; no doc text changed (one accidental suggestion was rejected immediately).
- **Human checks:** Claude changed no proposal text. The team resolved the comments itself while writing the final proposal (submitted Oct 20). Ethan approved PR #5.
- **PR:** [#5](https://github.com/aidend04/COMP4900-MARL-PROJECT/pull/5)

### AI-004

**Episode time limit explained**

- **Date:** 2026-10-17
- **Contributor:** Aiden D'Souza
- **Tool:** Anthropic, Claude (claude.ai, Project "COMP 4900-MARL"); model: Claude Opus 5.5
- **What Claude did:** Explained the review comment on the episode time limit: why the undefined "All Actions Possible" upper bound conflicts with the separate "par" formula, and why agents and the critic should observe the normalised time τ = t/T_max. Prompt: "…can you explain this point better".
- **Files:** Proposal doc, Draft tab: Loss Condition, Time Bounds and Reward Structure.
- **Human checks:** The team chose the time limit itself: T_max = 2N + ceil(N / 4), with tau = t / T_max in every observation (requirements doc, Oct 27). Ethan approved PR #5.
- **PR:** [#5](https://github.com/aidend04/COMP4900-MARL-PROJECT/pull/5)

### AI-005

**Per-agent vs. shared critic explained**

- **Date:** 2026-10-17
- **Contributor:** Aiden D'Souza
- **Tool:** Anthropic, Claude (claude.ai, Project "COMP 4900-MARL"); model: Claude Opus 5.5
- **What Claude did:** Explained a per-agent critic V(h_i, s) vs. one shared critic V(s): bias when the critic can't see what agents know, variance, fairness against the IA2C baseline, plus suggested doc wording. Prompt: "What is the impact of choosing the critic to be per agent or a singular shared?"
- **Files:** Proposal doc, Draft tab: Solution Approach (main solution).
- **Human checks:** The team chose a per-agent critic that takes its own history plus the true state (codebase change 10.1); the proposal cites textbook §9.4.2 and Yu et al. (2022) for it. Ethan approved PR #5.
- **PR:** [#5](https://github.com/aidend04/COMP4900-MARL-PROJECT/pull/5)

### AI-006

**Suggested edits to the proposal draft**

- **Date:** 2026-10-17
- **Contributor:** Aiden D'Souza
- **Tool:** Anthropic, Claude (claude.ai) with Claude in Chrome; model: Claude Opus 5.5
- **What Claude did:** Inserted suggested edits with "[Claude review] Why:" notes and a formal model table into the Draft tab, covering the open values (alarm radius, hold time, guard spawn, T_max, rewards), the message vocabulary, the research questions and the testing protocol. Prompt: "in SUGGESTION mode add in what you think needs to still be done and why + a table with the detailed formal model".
- **Files:** Proposal doc, Draft tab: suggestions and comments only, nothing accepted.
- **Human checks:** Claude accepted no suggestion. The team set the open values itself in the requirements doc (Oct 27), for example no fixed hold length k and D_min = 6. Ethan approved PR #6.
- **PR:** [#6](https://github.com/aidend04/COMP4900-MARL-PROJECT/pull/6)

### AI-007

**Slide ruleset for Claude Design**

- **Date:** 2026-10-17
- **Contributor:** Aiden D'Souza and Ethan Abraham
- **Tool:** Anthropic, Claude (claude.ai, Project "COMP 4900-MARL"); model: Claude Opus 5.5
- **What Claude did:** Drafted the slide ruleset for Claude Design: deck structure locked to the FINAL tab, no made-up content or results, exact numbers and names, question list, final checklist.
- **Files:** `claude_slide-ruleset.md` (in the claude.ai Project files).
- **Human checks:** Aiden and Ethan wrote the ruleset with Claude and used it for the proposal deck (AI-008). Ethan approved PR #7.
- **PR:** [#7](https://github.com/aidend04/COMP4900-MARL-PROJECT/pull/7)

### AI-008

**Proposal slide deck**

- **Date:** 2026-10-17
- **Contributor:** Aiden D'Souza and Ethan Abraham
- **Tool:** Anthropic, Claude Design; model: Claude Opus 5.5
- **What Claude did:** Built the proposal slide deck from the FINAL tab of "MARL - Project Proposal" following the slide ruleset (AI-007).
- **Files:** [Heist on a Budget — Project Proposal](https://docs.google.com/presentation/d/18StiE2g2R_irjuwJR1lpBrpOiyCrNNKpZ9q36aim3Zo/edit) (33 slides).
- **Human checks:** Aiden and Ethan built the deck with Claude Design from the FINAL tab. Ethan approved PR #7.
- **PR:** [#7](https://github.com/aidend04/COMP4900-MARL-PROJECT/pull/7)

### AI-009

**Task list review**

- **Date:** 2026-10-26
- **Contributor:** Ethan Abraham
- **Tool:** Anthropic, Claude (claude.ai); model: Claude Opus 5.5
- **What Claude did:** Task list review: compared our 81 TickTick tasks against the FINAL proposal, the repo's `CLAUDE.md` and the Project Brief. Wrote a review doc with a coverage map of the proposal's requirements, proposed missing tasks, a "Done when" line for every task, a corrected work order with a timeline, and open design questions.
- **Files:** Review doc (claude.ai).
- **Human checks:** Ethan edited the proposal through comments and answered all of the open questions. The choice of framework (the MARL book's codebase) came from the team, not from Claude. Aiden approved PR #8.
- **PR:** [#8](https://github.com/aidend04/COMP4900-MARL-PROJECT/pull/8)

### AI-010

**TickTick board restructure**

- **Date:** 2026-10-26
- **Contributor:** Ethan Abraham
- **Tool:** Anthropic, Claude (claude.ai) with the TickTick connector; model: Claude Opus 5.5
- **What Claude did:** TickTick board restructure: applied the approved review (AI-009) to the COMP4900 Project Kanban. Added 50 tasks, updated 75, deleted 6 whose work moved into other tasks, and marked 1 complete.
- **Files:** TickTick "COMP4900 Project Kanban".
- **Human checks:** Claude re-read the board afterwards and found no errors; the team has tracked its work on the board since. Aiden approved PR #8.
- **PR:** [#8](https://github.com/aidend04/COMP4900-MARL-PROJECT/pull/8)

### AI-011

**CLAUDE.md spec lock**

- **Date:** 2026-10-27
- **Contributor:** Aiden D'Souza
- **Tool:** Anthropic, Claude Code (cloud session); model: Claude Opus 5
- **What Claude did:** CLAUDE.md spec lock (cards 1.3 and 1.4): Claude rewrote the file from the final proposal and the requirements doc "Heist on a Budget — Requirements and Attributes": the environment rules, the action and message ID tables, the observation layout, rewards, config values, framework, experiment plan and research questions. It trimmed the open questions from eleven to four.
- **Files:** `CLAUDE.md`.
- **Human checks:** Aiden edited the rewrite before pushing. The action and message ID numbers were chosen here, since the docs give only the order. Ethan approved PR #9.
- **PR:** [#9](https://github.com/aidend04/COMP4900-MARL-PROJECT/pull/9)

### AI-012

**Tests, Black and flake8 setup**

- **Date:** 2026-10-28
- **Contributor:** Ethan Abraham
- **Tool:** Anthropic, Claude Code (desktop app); model: Claude Opus 5.5
- **What Claude did:** Set up tests, Black and flake8 (card "Set up tests, Black and flake8", review item 1.9): Claude added the pytest config, a `dev` extra, a first test that `Heist-v0` is registered, and the install and test commands.
- **Files:** `pyproject.toml`, `tests/test_registration.py`, `README.md`, `CLAUDE.md`.
- **Human checks:** Ethan reviewed the diff; pytest, Black and flake8 passed locally. Aiden approved PR #13.
- **PR:** [#13](https://github.com/aidend04/COMP4900-MARL-PROJECT/pull/13)

### AI-013

**Tile types**

- **Date:** 2026-10-28
- **Contributor:** Ethan Abraham
- **Tool:** Anthropic, Claude Code (desktop app); model: Claude Opus 5.5
- **What Claude did:** Tile types (card [EA-2.1.1: Tile Types](https://ticktick.com/webapp/#p/6ac65cb7e9aeb90001000072/tasks/6adf6de6e9aeb90000000088)): Claude wrote the tests for the `Tile` enum. After Aiden's review, Claude made the colour and name maps read-only, added a type hint and added the alarms-in-the-grid rule to CLAUDE.md.
- **Files:** `tests/test_tiles.py`, `heist_env/tiles.py`, `CLAUDE.md`.
- **Human checks:** Ethan reviewed and tweaked the tests; pytest, Black and flake8 passed locally. Aiden asked for changes on PR #14, then approved it.
- **PR:** [#14](https://github.com/aidend04/COMP4900-MARL-PROJECT/pull/14)

### AI-014

**Fixed map and reachability check**

- **Date:** 2026-10-28
- **Contributor:** Ethan Abraham
- **Tool:** Anthropic, Claude Code (desktop app); model: Claude Opus 5.5
- **What Claude did:** Fixed map and reachability check (cards [EA-2.1.2.1: Fixed Map](https://ticktick.com/webapp/#p/6ac65cb7e9aeb90001000072/tasks/6adf73a5e9aeb9000000015f) and [Reachability check](https://ticktick.com/webapp/#p/6ac65cb7e9aeb90001000072/tasks/6adf88038f08f3950557617f)): Claude wrote the tests for the map loader and `bfs_distances` and a step-by-step plan for the rest of the card. Ethan wrote the loader and the search. Claude then reviewed the code and applied the review fixes, including moving the guard-start pick to the baseline loader.
- **Files:** `heist_env/grid_map.py`, `tests/test_grid_map.py`, `configs/env/heist.yaml`, `pyproject.toml`.
- **Human checks:** Ethan reviewed the diff; pytest, Black and flake8 passed locally. Aiden asked for changes on PR #15, then approved it. Aiden approved PR #16.
- **PR:** [#15](https://github.com/aidend04/COMP4900-MARL-PROJECT/pull/15), [#16](https://github.com/aidend04/COMP4900-MARL-PROJECT/pull/16)

### AI-015

**Environment config**

- **Date:** 2026-10-29
- **Contributor:** Aiden D'Souza
- **Tool:** Anthropic, Claude Code (cloud session, then VS Code extension); model: Claude Opus 5.5
- **What Claude did:** Environment config (card [Write the environment config](https://ticktick.com/webapp/#p/6ac65cb7e9aeb90001000072/tasks/6adf88038f084080712c1c5c), review item 1.8): Aiden wrote the keys and values. Claude regrouped the file, wrote the key comments, suggested two key renames and the `map` key, checked that Hydra loads it, and updated CLAUDE.md to match.
- **Files:** `configs/env/heist.yaml` (organisation and comments only), `CLAUDE.md`.
- **Human checks:** Aiden reviewed every Claude change. Ethan approved PR #18.
- **PR:** [#18](https://github.com/aidend04/COMP4900-MARL-PROJECT/pull/18)

### AI-016

**Hall-alarm and config tests**

- **Date:** 2026-10-29
- **Contributor:** Aiden D'Souza
- **Tool:** Anthropic, Claude Code (VS Code extension); model: Claude Opus 5.5
- **What Claude did:** Tests for the hall-alarm check and the environment config: Claude wrote four hall-alarm tests and `tests/test_env_config.py`, which checks the config's keys and values against the spec, and added `pyyaml` to the `dev` extra.
- **Files:** `tests/test_grid_map.py`, `tests/test_env_config.py`, `pyproject.toml`.
- **Human checks:** Aiden reviewed the tests; pytest, Black and flake8 passed locally. Ethan asked for changes on PR #21, then approved it.
- **PR:** [#21](https://github.com/aidend04/COMP4900-MARL-PROJECT/pull/21)

### AI-017

**Communication protocol**

- **Date:** 2026-10-29
- **Contributor:** Aiden D'Souza
- **Tool:** Anthropic, Claude Code (VS Code extension); model: Claude Opus 5.5
- **What Claude did:** Communication protocol (card [Design the communication protocol](https://ticktick.com/webapp/#p/6ac65cb7e9aeb90001000072/tasks/6adf88048f084080712c1c73), review item 2.6.1): Claude drafted the CLAUDE.md protocol table, message IDs and line rules from the requirements doc and the proposal, and listed three open questions the docs don't settle. Aiden chose the fix for the hacker's REPORT_DONE meaning.
- **Files:** `CLAUDE.md`.
- **Human checks:** Aiden reviewed the draft; at merge, the new rules still needed lines in the requirements doc. Ethan approved PR #22.
- **PR:** [#22](https://github.com/aidend04/COMP4900-MARL-PROJECT/pull/22)

### AI-018

**Agent, action and message IDs and masks**

- **Date:** 2026-10-29
- **Contributor:** Aiden D'Souza
- **Tool:** Anthropic, Claude Code (VS Code extension); model: Claude Opus 5.5
- **What Claude did:** Agent, action and message IDs and action masks (card [Action masks](https://ticktick.com/webapp/#p/6ac65cb7e9aeb90001000072/tasks/6adf88048f08dc4114479119), review item 2.5.6): Claude proposed the module split, wrote the skeletons and the tests, and filled in the communicator actions, the message maps and `action_masks()`. Aiden wrote the agent, thief and hacker action values. Claude then applied Ethan's review fixes.
- **Files:** `heist_env/agents.py`, `heist_env/actions.py`, `heist_env/radio.py`, `heist_env/masks.py`, `tests/`, `CLAUDE.md`.
- **Human checks:** Aiden reviewed the code and tests; pytest, Black and flake8 passed locally. Ethan asked for changes on PR #23, then approved it.
- **PR:** [#23](https://github.com/aidend04/COMP4900-MARL-PROJECT/pull/23)

### AI-019

**Communicator map**

- **Date:** 2026-10-29
- **Contributor:** Aiden D'Souza
- **Tool:** Anthropic, Claude Code (VS Code extension); model: Claude Opus 5.5
- **What Claude did:** Communicator map (card [Communicator map](https://ticktick.com/webapp/#p/6ac65cb7e9aeb90001000072/tasks/6adf7549e9aeb90000000308), review item 2.7): Claude wrote the skeleton, `CommunicatorMap.to_channels` and the tests. Aiden wrote the constructor and the write methods. Claude then reviewed them and fixed the frame's size, dtype and read-only layout.
- **Files:** `heist_env/comm_map.py`, `tests/test_comm_map.py`.
- **Human checks:** Aiden reviewed the tests; pytest, Black and flake8 passed locally. Ethan approved PR #24.
- **PR:** [#24](https://github.com/aidend04/COMP4900-MARL-PROJECT/pull/24)

### AI-020

**Bresenham line**

- **Date:** 2026-10-29
- **Contributor:** Ethan Abraham
- **Tool:** Anthropic, Claude; model: Not shown
- **What Claude did:** Line of sight (card [Line-of-sight check](https://ticktick.com/webapp/#p/6ac65cb7e9aeb90001000072/tasks/6adf88048f08640fc3b6b9d8)): Claude provided the standard integer Bresenham line algorithm used in `bresenham_line`. Ethan wrote the rest of the line-of-sight check and its tests.
- **Files:** `heist_env/line_of_sight.py`.
- **Human checks:** Ethan reviewed the algorithm; pytest (23 line-of-sight tests at the time), Black and flake8 passed locally. Aiden asked for changes on PR #26, then approved it.
- **PR:** [#26](https://github.com/aidend04/COMP4900-MARL-PROJECT/pull/26)

### AI-021

**Line-of-sight code review**

- **Date:** 2026-10-29
- **Contributor:** Ethan Abraham
- **Tool:** Anthropic, Claude Code (desktop app); model: Claude Opus 5.5
- **What Claude did:** Line-of-sight code review (card [Line-of-sight check](https://ticktick.com/webapp/#p/6ac65cb7e9aeb90001000072/tasks/6adf88048f08640fc3b6b9d8)): Claude reviewed the line-of-sight code and tests and applied the fixes Ethan picked: padding and off-grid cells block sight, positions can be lists or arrays, and shared test limits moved to `tests/limits.py`. Claude also updated the CLAUDE.md line-of-sight rule with the team's corner-gap decision.
- **Files:** `heist_env/line_of_sight.py`, `tests/`, `pyproject.toml`, `CLAUDE.md`.
- **Human checks:** Ethan reviewed the diff; pytest, Black and flake8 passed locally. Aiden asked for changes on PR #26, then approved it.
- **PR:** [#26](https://github.com/aidend04/COMP4900-MARL-PROJECT/pull/26)

### AI-022

**Agent actions**

- **Date:** 2026-10-29
- **Contributor:** Aiden D'Souza
- **Tool:** Anthropic, Claude Code (VS Code extension); model: Claude Opus 5.5
- **What Claude did:** Agent actions (cards [Moving](https://ticktick.com/webapp/#p/6ac65cb7e9aeb90001000072/tasks/6adf7510e9aeb900000002b2), [Stealing](https://ticktick.com/webapp/#p/6ac65cb7e9aeb90001000072/tasks/6adf74efe9aeb90000000298) and [EXIT](https://ticktick.com/webapp/#p/6ac65cb7e9aeb90001000072/tasks/6adf88048f08dc4114479116)): Claude wrote the skeleton and the tests. Aiden wrote the four functions. Claude then reviewed them and tidied `move` and the docstrings.
- **Files:** `heist_env/actions.py`, `tests/test_actions.py`.
- **Human checks:** Aiden reviewed the tests; pytest, Black and flake8 passed locally. Ethan approved PR #25.
- **PR:** [#25](https://github.com/aidend04/COMP4900-MARL-PROJECT/pull/25)

### AI-023

**Line resolution**

- **Date:** 2026-10-30
- **Contributor:** Aiden D'Souza
- **Tool:** Anthropic, Claude Code (VS Code extension); model: Claude Opus 5.5
- **What Claude did:** Line resolution (cards [Line resolution](https://ticktick.com/webapp/#p/6ac65cb7e9aeb90001000072/tasks/6adf752be9aeb900000002e4) and [Ablation switches](https://ticktick.com/webapp/#p/6ac65cb7e9aeb90001000072/tasks/6adf74f6e9aeb900000002a2)): Claude set up the `heist_env/radio.py` skeleton, docstrings and `LineResult`, and wrote the tests. Aiden wrote the line-resolution functions. Claude then reviewed Aiden's code and applied the fixes, plus Ethan's rx/tx renames.
- **Files:** `heist_env/radio.py`, `tests/test_radio.py`.
- **Human checks:** Aiden reviewed the diff; pytest, Black and flake8 passed locally. Ethan approved PR #27.
- **PR:** [#27](https://github.com/aidend04/COMP4900-MARL-PROJECT/pull/27)

### AI-024

**Alarms**

- **Date:** 2026-10-30
- **Contributor:** Ethan Abraham
- **Tool:** Anthropic, Claude Code (desktop app); model: Claude Opus 5.5
- **What Claude did:** Alarms (card [Alarms](https://ticktick.com/webapp/#p/6ac65cb7e9aeb90001000072/tasks/6adf6db4e9aeb90000000066)): Claude wrote the `heist_env/alarms.py` skeleton with TODOs and the tests in `tests/test_alarms.py`. Ethan wrote the function bodies. Claude then reviewed the code and applied the review fixes.
- **Files:** `heist_env/alarms.py`, `tests/test_alarms.py`.
- **Human checks:** Ethan reviewed the diff; pytest, Black and flake8 passed locally. Aiden asked for changes on PR #28, then approved it.
- **PR:** [#28](https://github.com/aidend04/COMP4900-MARL-PROJECT/pull/28)

### AI-025

**Painting alarm**

- **Date:** 2026-10-30
- **Contributor:** Ethan Abraham
- **Tool:** Anthropic, Claude Code (desktop app); model: Claude Opus 5.5
- **What Claude did:** Painting Alarm (card [Painting Alarm](https://ticktick.com/webapp/#p/6ac65cb7e9aeb90001000072/tasks/6adf7413e9aeb900000001c8)): Claude wrote the `GridMap.__post_init__` skeleton with TODOs and the painting alarm tests. Ethan wrote the check.
- **Files:** `heist_env/grid_map.py`, `tests/test_grid_map.py`, `tests/test_alarms.py`.
- **Human checks:** Ethan reviewed the diff; pytest, Black and flake8 passed locally. Aiden approved PR #29.
- **PR:** [#29](https://github.com/aidend04/COMP4900-MARL-PROJECT/pull/29)

### AI-026

**Random map generator**

- **Date:** 2026-10-31
- **Contributor:** Ethan Abraham
- **Tool:** Anthropic, Claude Code (desktop app); model: Claude Opus 5.5
- **What Claude did:** Random Map generator (card [Random Map generator](https://ticktick.com/webapp/#p/6ac65cb7e9aeb90001000072/tasks/6adf7397e9aeb90000000158)): Claude wrote the `heist_env/map_generator.py` skeleton with TODOs and the tests. Ethan wrote the function bodies. Claude then reviewed the code and applied the review fixes.
- **Files:** `heist_env/map_generator.py`, `heist_env/alarms.py`, `tests/test_map_generator.py`.
- **Human checks:** Ethan reviewed the diff; pytest, Black and flake8 passed locally. Aiden approved PRs #34 and #36.
- **PR:** [#34](https://github.com/aidend04/COMP4900-MARL-PROJECT/pull/34), [#36](https://github.com/aidend04/COMP4900-MARL-PROJECT/pull/36)

### AI-027

**Hacker actions**

- **Date:** 2026-10-30
- **Contributor:** Aiden D'Souza
- **Tool:** Anthropic, Claude Code (VS Code extension); model: Claude Opus 5.5
- **What Claude did:** Hacker actions (cards [Hacking: HACK and RELEASE](https://ticktick.com/webapp/#p/6ac65cb7e9aeb90001000072/tasks/6adf7526e9aeb900000002da) and [Hacking: TRIP](https://ticktick.com/webapp/#p/6ac65cb7e9aeb90001000072/tasks/6adf7521e9aeb900000002d2)): Claude wrote the `hacker_alarm_action` skeleton with TODOs and the tests. Aiden wrote the function. Claude then reviewed it.
- **Files:** `heist_env/actions.py`, `tests/test_actions.py`.
- **Human checks:** Aiden reviewed the diff; pytest, Black and flake8 passed locally. Ethan approved PR #32.
- **PR:** [#32](https://github.com/aidend04/COMP4900-MARL-PROJECT/pull/32)

### AI-028

**Padding and multiple map sizes**

- **Date:** 2026-10-31
- **Contributor:** Ethan Abraham
- **Tool:** Anthropic, Claude Code (desktop app); model: Claude Opus 5.5
- **What Claude did:** Padding + Multi-Size (card [Padding + Multi-Size](https://ticktick.com/webapp/#p/6ac65cb7e9aeb90001000072/tasks/6adf73a9e9aeb90000000164)): Claude wrote the `heist_env/frame.py` skeleton with TODOs, the comm-map TODOs and the tests. Ethan wrote the function bodies. Claude then reviewed the code and applied the review cleanups.
- **Files:** `heist_env/frame.py`, `heist_env/comm_map.py`, `tests/test_frame.py`, `tests/test_comm_map.py`, `CLAUDE.md`.
- **Human checks:** Ethan reviewed the diff; pytest, Black and flake8 passed locally. Aiden asked for changes on PR #35, then approved it.
- **PR:** [#35](https://github.com/aidend04/COMP4900-MARL-PROJECT/pull/35)

### AI-029

**Cut-off floor fix**

- **Date:** 2026-10-31
- **Contributor:** Ethan Abraham
- **Tool:** Anthropic, Claude Code (desktop app); model: Claude Opus 5.5
- **What Claude did:** Cut-off floor fix (card [Random Map generator](https://ticktick.com/webapp/#p/6ac65cb7e9aeb90001000072/tasks/6adf7397e9aeb90000000158)): Claude checked the fix that redraws random maps with floor cells the entrance cannot reach, and its two tests. Claude measured it over 1,000 seeds and fixed a long docstring line.
- **Files:** `heist_env/map_generator.py`, `tests/test_map_generator.py`.
- **Human checks:** Ethan reviewed the diff; pytest, Black and flake8 passed locally. Aiden approved PR #37.
- **PR:** [#37](https://github.com/aidend04/COMP4900-MARL-PROJECT/pull/37)

### AI-030

**Message slot**

- **Date:** 2026-11-01
- **Contributor:** Aiden D'Souza
- **Tool:** Anthropic, Claude Code (VS Code extension); model: Claude Opus 5.5
- **What Claude did:** Message slot (card [Observations](https://ticktick.com/webapp/#p/6ac65cb7e9aeb90001000072/tasks/6adf88048f08dc411447911b), part 1): Claude wrote the `heist_env/observations.py` skeleton with TODOs and the tests. Aiden wrote the functions. Claude then reviewed them and moved positions to frame coordinates.
- **Files:** `heist_env/observations.py`, `tests/test_observations.py`, `CLAUDE.md`.
- **Human checks:** Aiden reviewed the diff; pytest, Black and flake8 passed locally. Ethan approved PR #33.
- **PR:** [#33](https://github.com/aidend04/COMP4900-MARL-PROJECT/pull/33)

### AI-031

**Communicator observation**

- **Date:** 2026-11-01
- **Contributor:** Aiden D'Souza
- **Tool:** Anthropic, Claude Code (VS Code extension); model: Claude Opus 5.5
- **What Claude did:** Communicator observation (card [Observations](https://ticktick.com/webapp/#p/6ac65cb7e9aeb90001000072/tasks/6adf88048f08dc411447911b), part 2): Claude wrote the `communicator_observation` skeleton with TODOs, its code comments and the tests. Aiden wrote the function. Claude then reviewed it.
- **Files:** `heist_env/observations.py`, `tests/test_observations.py`.
- **Human checks:** Aiden reviewed the diff; pytest, Black and flake8 passed locally. Ethan approved PR #38.
- **PR:** [#38](https://github.com/aidend04/COMP4900-MARL-PROJECT/pull/38)

### AI-032

**Ground observation**

- **Date:** 2026-11-02
- **Contributor:** Aiden D'Souza
- **Tool:** Anthropic, Claude Code (VS Code extension); model: Claude Opus 5.5
- **What Claude did:** Ground observation (card [Observations](https://ticktick.com/webapp/#p/6ac65cb7e9aeb90001000072/tasks/6adf88048f08dc411447911b), part 3): Claude wrote the skeleton with TODOs and the tests. Aiden wrote the functions. Claude then reviewed them and fixed the window loop.
- **Files:** `heist_env/observations.py`, `tests/test_observations.py`.
- **Human checks:** Aiden reviewed the diff; pytest, Black and flake8 passed locally. Ethan approved PR #40.
- **PR:** [#40](https://github.com/aidend04/COMP4900-MARL-PROJECT/pull/40)

### AI-033

**True state**

- **Date:** 2026-11-02
- **Contributor:** Aiden D'Souza
- **Tool:** Anthropic, Claude Code (VS Code extension); model: Claude Opus 5.5
- **What Claude did:** True state (card [Observations](https://ticktick.com/webapp/#p/6ac65cb7e9aeb90001000072/tasks/6adf88048f08dc411447911b), part 4): Claude wrote the skeleton with TODOs and the tests. Aiden wrote the functions and formulated the split. Claude then reviewed them and fixed the grid writes, and reviewed the split and applied the change to make `observations.py` into a package.
- **Files:** `heist_env/observations/`, `tests/test_observations.py`, `CLAUDE.md`, `pyproject.toml`.
- **Human checks:** Aiden reviewed the diff; pytest, Black and flake8 passed locally. Ethan asked for changes on PR #41, then approved it. Ethan approved PR #43.
- **PR:** [#41](https://github.com/aidend04/COMP4900-MARL-PROJECT/pull/41), [#43](https://github.com/aidend04/COMP4900-MARL-PROJECT/pull/43)

### AI-034

**Coordinate fill**

- **Date:** 2026-11-02
- **Contributor:** Aiden D'Souza
- **Tool:** Anthropic, Claude Code (VS Code extension); model: Claude Opus 5.5
- **What Claude did:** Coordinate fill (card [Message types and coordinate fill](https://ticktick.com/webapp/#p/6ac65cb7e9aeb90001000072/tasks/6adf7547e9aeb90000000303)): Claude wrote the skeleton with TODOs and the tests. Aiden wrote the functions. Claude then reviewed them.
- **Files:** `heist_env/radio.py`, `tests/test_radio.py`, `CLAUDE.md`.
- **Human checks:** Aiden reviewed the diff; pytest, Black and flake8 passed locally. Ethan approved PR #42.
- **PR:** [#42](https://github.com/aidend04/COMP4900-MARL-PROJECT/pull/42)

### AI-035

**Guard spawn**

- **Date:** 2026-11-03
- **Contributor:** Ethan Abraham
- **Tool:** Anthropic, Claude Code (desktop app); model: Claude Opus 5.5
- **What Claude did:** Guard spawn (card [Spawn Generation Logic](https://ticktick.com/webapp/#p/6ac65cb7e9aeb90001000072/tasks/6adf7430e9aeb900000001dd)): Claude wrote the `heist_env/guard.py` skeleton with TODOs and the tests. Ethan wrote the functions and the rejection step. Claude then reviewed them and fixed the error message.
- **Files:** `heist_env/guard.py`, `heist_env/map_generator.py`, `tests/test_guard.py`, `tests/test_map_generator.py`, `CLAUDE.md`.
- **Human checks:** Ethan reviewed the diff; pytest, Black and flake8 passed locally. Aiden approved PR #44.
- **PR:** [#44](https://github.com/aidend04/COMP4900-MARL-PROJECT/pull/44)

### AI-036

**Guard patrol**

- **Date:** 2026-11-03
- **Contributor:** Ethan Abraham
- **Tool:** Anthropic, Claude Code (desktop app); model: Claude Opus 5.5
- **What Claude did:** Guard patrol (card [Random Movement](https://ticktick.com/webapp/#p/6ac65cb7e9aeb90001000072/tasks/6adf7446e9aeb900000001f9)): Claude wrote the `walkable_neighbours` and `patrol_step` skeleton with TODOs and the tests. Ethan wrote both functions. Claude then reviewed them and applied small fixes.
- **Files:** `heist_env/guard.py`, `tests/test_guard.py`, `CLAUDE.md`.
- **Human checks:** Ethan reviewed the diff; pytest, Black and flake8 passed locally. Aiden approved PR #45.
- **PR:** [#45](https://github.com/aidend04/COMP4900-MARL-PROJECT/pull/45)

### AI-037

**Guard search**

- **Date:** 2026-11-03
- **Contributor:** Ethan Abraham
- **Tool:** Anthropic, Claude Code (desktop app); model: Claude Opus 5.5
- **What Claude did:** Guard search (card [Searching Algorithm](https://ticktick.com/webapp/#p/6ac65cb7e9aeb90001000072/tasks/6adf7439e9aeb900000001e7)): Claude wrote the `search_path` and `search_step` skeleton with TODOs and the tests. Ethan wrote both functions and chose the spare-cell and tie rules. Claude then reviewed them and made an unwalkable goal raise instead of hang.
- **Files:** `heist_env/guard.py`, `configs/env/heist.yaml`, `tests/`, `CLAUDE.md`.
- **Human checks:** Ethan reviewed the diff; pytest, Black and flake8 passed locally. Aiden approved PR #47.
- **PR:** [#47](https://github.com/aidend04/COMP4900-MARL-PROJECT/pull/47)

### AI-038

**Guard queue**

- **Date:** 2026-11-03
- **Contributor:** Ethan Abraham
- **Tool:** Anthropic, Claude Code (desktop app); model: Claude Opus 5.5
- **What Claude did:** Guard queue (card [Queue on Alarms for Search](https://ticktick.com/webapp/#p/6ac65cb7e9aeb90001000072/tasks/6adf747ce9aeb90000000230)): Claude wrote the `Guard` class skeleton with TODOs and the tests. Ethan wrote `hear` and `step`. Claude then reviewed them and found no changes needed.
- **Files:** `heist_env/guard.py`, `tests/test_guard.py`, `CLAUDE.md`.
- **Human checks:** Ethan reviewed the diff; pytest, Black and flake8 passed locally. Aiden approved PR #48.
- **PR:** [#48](https://github.com/aidend04/COMP4900-MARL-PROJECT/pull/48)

### AI-039

**Step function and reset**

- **Date:** 2026-11-04
- **Contributor:** Ethan Abraham
- **Tool:** Anthropic, Claude Code (desktop app); model: Claude Opus 5.5
- **What Claude did:** Step function and reset (card [Step function and reset](https://ticktick.com/webapp/#p/6ac65cb7e9aeb90001000072/tasks/6adf88048f081c311c3a6ab8)): Claude wrote the `step` skeleton with TODOs and the tests. Ethan wrote `__init__`, `reset` and `step`. Claude then reviewed them and fixed the holding flag, the hold lengths and exited agents in the true state.
- **Files:** `heist_env/env.py`, `tests/`, `pyproject.toml`.
- **Human checks:** Ethan reviewed the diff; pytest, Black and flake8 passed locally. Aiden asked for changes on PR #50, then approved it. Aiden approved PR #49.
- **PR:** [#50](https://github.com/aidend04/COMP4900-MARL-PROJECT/pull/50), [#49](https://github.com/aidend04/COMP4900-MARL-PROJECT/pull/49)

### AI-040

**Renderer**

- **Date:** 2026-11-05
- **Contributor:** Aiden D'Souza
- **Tool:** Anthropic, Claude Code (VS Code extension); model: Claude Opus 5.5
- **What Claude did:** Renderer (card [Renderer](https://ticktick.com/webapp/#p/6ac65cb7e9aeb90001000072/tasks/6adf6dbee9aeb90000000072) and its subtasks): Claude wrote the skeleton with TODOs, the tests and the example images. Aiden wrote the functions. Claude then reviewed them and fixed the zone, figure, legend and guard-sight loops and `render()`.
- **Files:** `heist_env/render.py` (now `heist_env/render/`), `heist_env/env.py`, `configs/env/heist.yaml`, `pyproject.toml`, `tests/test_render.py`, `docs/renderer/`, `CLAUDE.md`.
- **Human checks:** Aiden reviewed the diff; pytest, Black and flake8 passed locally. Ethan approved PR #51.
- **PR:** [#51](https://github.com/aidend04/COMP4900-MARL-PROJECT/pull/51)

### AI-041

**Renderer review fixes**

- **Date:** 2026-11-06
- **Contributor:** Aiden D'Souza
- **Tool:** Anthropic, Claude Code (VS Code extension); model: Claude Opus 5.5
- **What Claude did:** Renderer review fixes for Ethan's comments on #51: Claude split the renderer into a package, changed the zone tinting to the colours the team chose, passed `render_fps` to the codebase's video recorder (change 10.7, from Copilot's review) and updated the tests and example images.
- **Files:** `heist_env/render/`, `heist_env/env.py`, `codebase/marlbase/ac/train.py`, `codebase/marlbase/dqn/train.py`, `tests/test_render.py`, `docs/renderer/`, `CLAUDE.md`.
- **Human checks:** Aiden reviewed the diff; pytest, Black and flake8 passed locally. Ethan approved PR #51.
- **PR:** [#51](https://github.com/aidend04/COMP4900-MARL-PROJECT/pull/51)

### AI-042

**Mask padding**

- **Date:** 2026-11-06
- **Contributor:** Aiden D'Souza
- **Tool:** Anthropic, Claude Code (VS Code extension); model: Claude Opus 5.5
- **What Claude did:** Mask padding (card [Bug Fixes](https://ticktick.com/webapp/#p/6ac65cb7e9aeb90001000072/tasks/6aeb4777e9a6f7000000006e), item "Make actions masks padded to 12"): Claude wrote the skeleton, the tests and the CLAUDE.md update. Aiden wrote `pad_masks`, the `env.py` change and the codebase slice; Claude fixed the slice.
- **Files:** `heist_env/masks.py`, `heist_env/env.py`, `codebase/marlbase/ac/model.py`, `tests/`, `CLAUDE.md`.
- **Human checks:** Aiden reviewed the diff; pytest, Black and flake8 passed locally. Ethan approved PR #52.
- **PR:** [#52](https://github.com/aidend04/COMP4900-MARL-PROJECT/pull/52)

### AI-043

**Flattened observations for training**

- **Date:** 2026-11-06
- **Contributor:** Aiden D'Souza
- **Tool:** Anthropic, Claude Code (VS Code extension); model: Claude Opus 5.5
- **What Claude did:** Bug fix (card [Bug Fixes](https://ticktick.com/webapp/#p/6ac65cb7e9aeb90001000072/tasks/6aeb4777e9a6f7000000006e)): Claude found that the training loop could not read the observation tuples, added the codebase's FlattenObservation wrapper to the config, ran a short IA2C smoke run, and wrote the tests.
- **Files:** `configs/env/heist.yaml`, `tests/`, `CLAUDE.md`.
- **Human checks:** Aiden reviewed the diff; pytest, Black and flake8 passed locally. Ethan approved PR #53.
- **PR:** [#53](https://github.com/aidend04/COMP4900-MARL-PROJECT/pull/53)

### AI-044

**Videos with uneven observation lengths**

- **Date:** 2026-11-06
- **Contributor:** Aiden D'Souza
- **Tool:** Anthropic, Claude Code (VS Code extension); model: Claude Opus 5.5
- **What Claude did:** Bug fix (card [Bug Fixes](https://ticktick.com/webapp/#p/6ac65cb7e9aeb90001000072/tasks/6aeb4777e9a6f7000000006e)): Claude found that the codebase's `record_episodes` could not handle observations of different lengths, fixed it (change 10.8) and wrote the test.
- **Files:** `codebase/marlbase/ac/train.py`, `tests/test_codebase_obs.py`, `CLAUDE.md`.
- **Human checks:** Aiden reviewed the diff; pytest, Black and flake8 passed locally. Ethan approved PR #54.
- **PR:** [#54](https://github.com/aidend04/COMP4900-MARL-PROJECT/pull/54)

### AI-045

**Map check: every walkable cell reachable**

- **Date:** 2026-11-06
- **Contributor:** Aiden D'Souza
- **Tool:** Anthropic, Claude Code (VS Code extension); model: Claude Opus 5.5
- **What Claude did:** Map check, stage 1 (card [Bug Fixes](https://ticktick.com/webapp/#p/6ac65cb7e9aeb90001000072/tasks/6aeb4777e9a6f7000000006e), item "Missing check that all walkable tiles are accessible"): Claude wrote the skeleton, the tests and the CLAUDE.md line. Aiden moved Ethan's floor check into `all_walkable_reachable`, widened it to every walkable cell, and called it from `parse_map` and the generator; Claude tidied the imports and comments.
- **Files:** `heist_env/grid_map.py`, `heist_env/map_generator.py`, `tests/test_grid_map.py`, `tests/test_map_generator.py`, `CLAUDE.md`.
- **Human checks:** Aiden reviewed the diff; pytest, Black and flake8 passed locally. Ethan approved PR #56.
- **PR:** [#56](https://github.com/aidend04/COMP4900-MARL-PROJECT/pull/56)

### AI-046

**Map check: overlapping alarm zones**

- **Date:** 2026-11-06
- **Contributor:** Aiden D'Souza
- **Tool:** Anthropic, Claude Code (VS Code extension); model: Claude Opus 5.5
- **What Claude did:** Map check, stage 2 (card [Bug Fixes](https://ticktick.com/webapp/#p/6ac65cb7e9aeb90001000072/tasks/6aeb4777e9a6f7000000006e), item "Missing check for overlapping alarms"): Claude passed the zone radius keys through the map loaders and wrote the tests. Aiden wrote the zone check in `parse_map` with Ethan's alarm functions; Claude removed the generator's old copy of the check and fixed a bug in it.
- **Files:** `heist_env/grid_map.py`, `heist_env/map_generator.py`, `heist_env/env.py`, `tests/`, `CLAUDE.md`.
- **Human checks:** Aiden reviewed the diff; pytest, Black and flake8 passed locally. Ethan approved PR #57.
- **PR:** [#57](https://github.com/aidend04/COMP4900-MARL-PROJECT/pull/57)

### AI-047

**Map check: guard spawn cells**

- **Date:** 2026-11-06
- **Contributor:** Aiden D'Souza
- **Tool:** Anthropic, Claude Code (VS Code extension); model: Claude Opus 5.5
- **What Claude did:** Map check, stage 3 (card [Bug Fixes](https://ticktick.com/webapp/#p/6ac65cb7e9aeb90001000072/tasks/6aeb4777e9a6f7000000006e), item "Add guard_spawn_cells check to load_map"): Claude passed guard_spawn_min_distance through the map loaders and wrote the tests. Aiden wrote the spawn check in `parse_map` with Ethan's `guard_spawn_cells` and removed the generator's early check; Claude fixed the empty-array test in it.
- **Files:** `heist_env/grid_map.py`, `heist_env/map_generator.py`, `heist_env/env.py`, `tests/`, `CLAUDE.md`.
- **Human checks:** Aiden reviewed the diff; pytest, Black and flake8 passed locally. Ethan approved PR #58.
- **PR:** [#58](https://github.com/aidend04/COMP4900-MARL-PROJECT/pull/58)

### AI-048

**Episode metrics**

- **Date:** 2026-11-06
- **Contributor:** Aiden D'Souza
- **Tool:** Anthropic, Claude Code (VS Code extension); model: Claude Opus 5.5
- **What Claude did:** Episode metrics (card [Episode metrics](https://ticktick.com/webapp/#p/6ac65cb7e9aeb90001000072/tasks/6adf88048f08f39505576197)): Claude wrote the skeleton, the codebase wrapper lookup (change 10.9), the config entry, the tests and a short training run to check the CSV. Aiden wrote `flatten_metrics` and the wrapper's `step`; Claude restructured the key-building loop.
- **Files:** `heist_env/metrics.py`, `codebase/marlbase/utils/envs.py`, `configs/env/heist.yaml`, `tests/`, `CLAUDE.md`.
- **Human checks:** Aiden reviewed the diff; pytest, Black and flake8 passed locally. Ethan approved PR #59.
- **PR:** [#59](https://github.com/aidend04/COMP4900-MARL-PROJECT/pull/59)

### AI-049

**Environment tests and speed check**

- **Date:** 2026-11-07
- **Contributor:** Ethan Abraham
- **Tool:** Anthropic, Claude Code (desktop app); model: Claude Opus 5.5
- **What Claude did:** Environment tests and speed check (card [Environment tests and speed check](https://ticktick.com/webapp/#p/6ac65cb7e9aeb90001000072/tasks/6adf88048f081c311c3a6abc)): Claude checked the environment rules against the tests and added three tests for gaps, then wrote the `heist_env/benchmark.py` skeleton and its tests. Ethan wrote `random_actions` and `run_episodes`. Claude then reviewed them and wrote the README speed numbers.
- **Files:** `heist_env/benchmark.py`, `tests/`, `pyproject.toml`, `README.md`.
- **Human checks:** Ethan reviewed the diff; pytest, Black and flake8 passed locally. Aiden approved PR #60.
- **PR:** [#60](https://github.com/aidend04/COMP4900-MARL-PROJECT/pull/60)

### AI-050

**Line-of-sight ties**

- **Date:** 2026-11-09
- **Contributor:** Ethan Abraham
- **Tool:** Anthropic, Claude Code (desktop app); model: Claude Opus 5.5
- **What Claude did:** Line-of-sight ties: Claude explained why the alarm zone on `eval_1_unavoidable_large_alarm` was uneven and suggested checking the line from both ends. Ethan wrote the change. Claude updated the docstrings, the tests and the CLAUDE.md rule.
- **Files:** `heist_env/line_of_sight.py` (docstrings), `tests/`, `CLAUDE.md`.
- **Human checks:** Ethan reviewed the diff; pytest, Black and flake8 passed locally. Aiden approved PR #62.
- **PR:** [#62](https://github.com/aidend04/COMP4900-MARL-PROJECT/pull/62)

### AI-051

**Evaluation maps**

- **Date:** 2026-11-09
- **Contributor:** Aiden D'Souza
- **Tool:** Anthropic, Claude Code (cloud session); model: Not shown (cloud session)
- **What Claude did:** Evaluation maps (card [Hand-craft the 5 evaluation maps](https://ticktick.com/webapp/#p/6ac65cb7e9aeb90001000072/tasks/6adf88048f08640fc3b6b9d1)): Claude checked each map with `load_map` and an avoidability check, rendered them for review, renamed the files to one scheme and listed the six maps in CLAUDE.md. Aiden and Ethan chose the maps; Claude helped design one.
- **Files:** `heist_env/maps/eval_*.txt`, `CLAUDE.md`.
- **Human checks:** Aiden reviewed the diff; pytest, Black and flake8 passed locally. Ethan approved PR #61.
- **PR:** [#61](https://github.com/aidend04/COMP4900-MARL-PROJECT/pull/61)

### AI-052

**GRU on, no parameter sharing**

- **Date:** 2026-11-09
- **Contributor:** Ethan Abraham
- **Tool:** Anthropic, Claude Code (desktop app); model: Claude Opus 5.5
- **What Claude did:** GRU on, no parameter sharing (card [GRU on, no parameter sharing](https://ticktick.com/webapp/#p/6ac65cb7e9aeb90001000072/tasks/6adf88048f08f395055761a4)): Claude wrote step-by-step instructions for the card. Ethan wrote the `heist_ia2c` and `heist_maa2c` configs. Claude then checked the smoke-run printout against the expected network sizes.
- **Files:** `configs/algorithm/heist_ia2c.yaml`, `configs/algorithm/heist_maa2c.yaml`.
- **Human checks:** Ethan reviewed the diff; smoke runs of both configs, pytest, Black and flake8 passed locally. Aiden approved PR #66.
- **PR:** [#66](https://github.com/aidend04/COMP4900-MARL-PROJECT/pull/66)

### AI-053

**Per-agent GRU switch**

- **Date:** 2026-11-09
- **Contributor:** Ethan Abraham
- **Tool:** Anthropic, Claude Code (desktop app); model: Claude Opus 5.5
- **What Claude did:** Per-agent GRU switch (card [Per-agent GRU switch](https://ticktick.com/webapp/#p/6ac65cb7e9aeb90001000072/tasks/6adf88048f081c311c3a6ac2)): Claude wrote step-by-step instructions and the tests. Ethan wrote the switch in the codebase (change 10.2) and the memoryless config. Claude then reviewed them and fixed the shared network's forward pass for groups with and without a GRU.
- **Files:** `codebase/marlbase/utils/models.py`, `codebase/marlbase/configs/algorithm/`, `configs/algorithm/heist_maa2c_memoryless.yaml`, `tests/test_codebase_gru.py`.
- **Human checks:** Ethan reviewed the diff; a memoryless smoke run, pytest, Black and flake8 passed locally. Aiden approved PR #65.
- **PR:** [#65](https://github.com/aidend04/COMP4900-MARL-PROJECT/pull/65)

### AI-054

**Action masks in the rollout**

- **Date:** 2026-11-09
- **Contributor:** Ethan Abraham
- **Tool:** Anthropic, Claude Code (desktop app); model: Claude Opus 5.5
- **What Claude did:** Action masks in the training rollout (card [Action masks reach the actors](https://ticktick.com/webapp/#p/6ac65cb7e9aeb90001000072/tasks/6adf88458f08dc41144799ad), review item 3.4): Claude checked that PR #52 already meets the card, then wrote a test that every action the rollout stores obeys its mask.
- **Files:** `tests/test_codebase_masks.py`.
- **Human checks:** Ethan reviewed the diff; pytest, Black and flake8 passed locally. AI-055 corrects this test. Aiden approved PR #68.
- **PR:** [#68](https://github.com/aidend04/COMP4900-MARL-PROJECT/pull/68)

### AI-055

**Rollout mask test fix**

- **Date:** 2026-11-10
- **Contributor:** Ethan Abraham
- **Tool:** Anthropic, Claude Code (VS Code extension); model: Claude Opus 5.5
- **What Claude did:** Review fix for the rollout mask test (card [Action masks reach the actors](https://ticktick.com/webapp/#p/6ac65cb7e9aeb90001000072/tasks/6adf88458f08dc41144799ad)): Copilot's review found that the AI-054 test compared stored actions with the rollout's own stored masks, so it missed a missing mask refresh. Claude confirmed it and rewrote the test to check actions against the masks the environment returns.
- **Files:** `tests/test_codebase_masks.py`.
- **Human checks:** Ethan reviewed the diff; pytest, Black and flake8 passed locally, and the new test fails on both planted bugs. Aiden approved PR #68.
- **PR:** [#68](https://github.com/aidend04/COMP4900-MARL-PROJECT/pull/68)

### AI-056

**Time-limit wrapper off**

- **Date:** 2026-11-09
- **Contributor:** Ethan Abraham
- **Tool:** Anthropic, Claude Code (desktop app); model: Claude Opus 5.5
- **What Claude did:** Turn off the time-limit wrapper (card [Turn off the time-limit wrapper](https://ticktick.com/webapp/#p/6ac65cb7e9aeb90001000072/tasks/6aebbf548f0849d664e4a208), change 10.3): Claude wrote the TODO in `run.py` and the tests. Ethan wrote the `time_limit=None` change in `run.py`. Claude's review found that `eval.py` still added the wrapper, and fixed it the same way.
- **Files:** `codebase/marlbase/run.py` (TODO only), `codebase/marlbase/eval.py`, `tests/test_codebase_time_limit.py`.
- **Human checks:** Ethan reviewed the diff; pytest, Black and flake8 passed locally. Aiden approved PR #69.
- **PR:** [#69](https://github.com/aidend04/COMP4900-MARL-PROJECT/pull/69)

### AI-057

**Guard on/off switch**

- **Date:** 2026-11-14
- **Contributor:** Ethan Abraham
- **Tool:** Anthropic, Claude Code (desktop app); model: Claude Opus 5.5
- **What Claude did:** Guard on/off switch (card [Add guard on/off switch](https://ticktick.com/webapp/#p/6ac65cb7e9aeb90001000072/tasks/6af77dc58f086af1cb265096)): Claude added the `guard` config key and TODOs in `HeistEnv`, and wrote the tests. Ethan wrote the guard-off path. Claude then reviewed it, added the `_guard_position` helper and updated the docstrings.
- **Files:** `configs/env/heist.yaml`, `heist_env/env.py`, `heist_env/observations/critic_obs.py`, `tests/`.
- **Human checks:** Ethan reviewed the diff; pytest, Black and flake8 passed locally. Aiden approved PR #76.
- **PR:** [#76](https://github.com/aidend04/COMP4900-MARL-PROJECT/pull/76)

### AI-058

**Potential-based reward shaping**

- **Date:** 2026-11-13
- **Contributor:** Aiden D'Souza
- **Tool:** Anthropic, Claude Code (VS Code extension); model: Claude Opus 5.5
- **What Claude did:** Potential-based reward shaping: Claude diagnosed the 0% win rate of the baseline runs, proposed the shaping formula (Ng et al., 1999) and gave step-by-step instructions. Aiden wrote the distance maps, `_potential` and the shaping term. Claude added the config keys, parameters, the `shaping` metric and the tests, and later the steal reward, the hacker's route change, the start-route scaling and the CLAUDE.md update.
- **Files:** `heist_env/env.py`, `heist_env/metrics.py`, `configs/env/heist.yaml`, `configs/algorithm/heist_ia2c.yaml`, `configs/algorithm/heist_maa2c.yaml`, `tests/`, `CLAUDE.md`.
- **Human checks:** Aiden reviewed the diff; pytest, Black and flake8 passed locally. Ethan approved PR #77.
- **PR:** [#77](https://github.com/aidend04/COMP4900-MARL-PROJECT/pull/77)

### AI-059

**MAA2C critic input**

- **Date:** 2026-11-15
- **Contributor:** Ethan Abraham
- **Tool:** Anthropic, Claude Code (desktop app); model: Claude Opus 5.5
- **What Claude did:** MAA2C critic input, change 10.1 (card [Change the MAA2C critic input](https://ticktick.com/webapp/#p/6ac65cb7e9aeb90001000072/tasks/6adf7787e9aeb900000004ab), review item 5.1): Claude planned the card and wrote the skeleton (the `state_space` wiring and the `states` field on `Batch`) and the tests. Ethan wrote the state space, the critic input sizes, `get_value`, the updates and the rollout's state buffer. Claude then reviewed them and fixed `PPONetwork.update` without states.
- **Files:** `codebase/marlbase/ac/model.py`, `codebase/marlbase/ac/train.py`, `codebase/marlbase/ac/eval.py`, `tests/test_codebase_critic.py`.
- **Human checks:** Ethan reviewed the diff; pytest, Black and flake8 passed locally. Aiden approved PR #78.
- **PR:** [#78](https://github.com/aidend04/COMP4900-MARL-PROJECT/pull/78)

### AI-060

**Matching IA2C and MAA2C configs**

- **Date:** 2026-11-15
- **Contributor:** Ethan Abraham
- **Tool:** Anthropic, Claude Code (desktop app); model: Claude Opus 5.5
- **What Claude did:** Match the baseline config (card [Match the baseline config](https://ticktick.com/webapp/#p/6ac65cb7e9aeb90001000072/tasks/6adf778ce9aeb900000004af), review item 5.2): Claude wrote `tests/test_algorithm_configs.py`, which checks that IA2C and MAA2C differ only in the critic, and copied Ethan's IA2C settings into the MAA2C config at his request.
- **Files:** `configs/algorithm/heist_ia2c.yaml`, `configs/algorithm/heist_maa2c.yaml`, `tests/test_algorithm_configs.py`.
- **Human checks:** Ethan reviewed the diff; pytest, Black and flake8 passed locally. Aiden approved PR #79.
- **PR:** [#79](https://github.com/aidend04/COMP4900-MARL-PROJECT/pull/79)

### AI-061

**Steal badge in rendered frames**

- **Date:** 2026-11-16
- **Contributor:** Aiden D'Souza
- **Tool:** Anthropic, Claude Code (VS Code extension); model: Claude Opus 5.5
- **What Claude did:** Steal badge in rendered frames: Claude explained the plan step by step. Aiden started it (the style constant and the drawing). Claude then reviewed it, fixed a typo and missing imports, sized the badge to the disc, passed the flag through the renderer, added a legend row and wrote the tests.
- **Files:** `heist_env/render/`, `heist_env/env.py`, `tests/test_render.py`.
- **Human checks:** Aiden reviewed the diff; pytest, Black and flake8 passed locally. Ethan approved PR #81.
- **PR:** [#81](https://github.com/aidend04/COMP4900-MARL-PROJECT/pull/81)

### AI-062

**EXIT in the shaping route**

- **Date:** 2026-11-16
- **Contributor:** Aiden D'Souza
- **Tool:** Anthropic, Claude Code (VS Code extension); model: Claude Fable 5.2
- **What Claude did:** EXIT as the last step of the shaping route: from the baseline-map runs, Claude found that EXIT earned no shaping, so the hacker was slow to learn it. At Aiden's request, Claude added one step for EXIT to every route, updated and added shaping tests, and updated CLAUDE.md and the config comment.
- **Files:** `heist_env/env.py`, `tests/test_reward_shaping.py`, `configs/env/heist.yaml`, `CLAUDE.md`.
- **Human checks:** Aiden reviewed the diff; pytest, Black and flake8 passed locally. Ethan approved PR #82.
- **PR:** [#82](https://github.com/aidend04/COMP4900-MARL-PROJECT/pull/82)

### AI-063

**Guard stay-or-move patrol**

- **Date:** 2026-11-17
- **Contributor:** Ethan Abraham
- **Tool:** Anthropic, Claude Code (desktop app); model: Claude Opus 5.5
- **What Claude did:** Guard stay-or-move patrol (card [Change guard movement to randomly choose (weighted to movement) moving or staying](https://ticktick.com/webapp/#p/6ac65cb7e9aeb90001000072/tasks/6afc9be2ebdefc00000005ad)): Claude proposed the design and wrote the `patrol_step` skeleton with TODOs, the config wiring and the tests. Ethan wrote `patrol_step` and set the default to 0.5 (agreed with Aiden). Claude then reviewed it and updated the CLAUDE.md patrol rule.
- **Files:** `heist_env/guard.py`, `heist_env/env.py`, `configs/env/heist.yaml`, `tests/`, `CLAUDE.md`.
- **Human checks:** Ethan reviewed the diff; pytest, Black and flake8 passed locally. Aiden approved PR #86.
- **PR:** [#86](https://github.com/aidend04/COMP4900-MARL-PROJECT/pull/86)

### AI-064

**Complete true state**

- **Date:** 2026-11-17
- **Contributor:** Aiden D'Souza
- **Tool:** Anthropic, Claude Code (VS Code extension); model: Claude Opus 5.5, then Claude Fable 5.2
- **What Claude did:** Complete the critics' true state: Claude listed what the true state was missing as to-dos and explained each step. Aiden started the implementation in `critic_obs.py`. Claude then finished it (the communicator-map grids, the message slots, `guard_pace` and the env wiring), fixed the imports and updated the tests.
- **Files:** `heist_env/observations/`, `heist_env/env.py`, `tests/`, `CLAUDE.md`.
- **Human checks:** Aiden reviewed the diff; pytest, Black and flake8 passed locally. Ethan approved PR #84.
- **PR:** [#84](https://github.com/aidend04/COMP4900-MARL-PROJECT/pull/84)

### AI-065

**EXIT masked until the steal**

- **Date:** 2026-11-17
- **Contributor:** Aiden D'Souza
- **Tool:** Anthropic, Claude Code (VS Code extension); model: Claude Fable 5.2
- **What Claude did:** Mask EXIT until the painting is stolen: Claude explained the change and its effect on the hacker. Aiden wrote the two mask lines and the hacker mask's new parameter. Claude passed the stolen flag into the hacker's mask and updated the tests, the benchmark docstring, the README and CLAUDE.md.
- **Files:** `heist_env/masks.py`, `heist_env/benchmark.py`, `tests/`, `README.md`, `CLAUDE.md`.
- **Human checks:** Aiden reviewed the diff; pytest, Black and flake8 passed locally. Ethan approved PR #85.
- **PR:** [#85](https://github.com/aidend04/COMP4900-MARL-PROJECT/pull/85)

### AI-066

**Shaping uses the algorithm's gamma**

- **Date:** 2026-11-17
- **Contributor:** Aiden D'Souza
- **Tool:** Anthropic, Claude Code (VS Code extension); model: Claude Fable 5.2
- **What Claude did:** Reward shaping uses the algorithm's gamma, and the alarm penalty becomes -0.125: Aiden removed `shaping_gamma` and changed the penalty in `configs/env/heist.yaml`. Claude explained the options, then made the rest of the change, including codebase change 10.10, and updated the tests and CLAUDE.md.
- **Files:** `heist_env/env.py`, `heist_env/benchmark.py`, `codebase/marlbase/run.py`, `codebase/marlbase/eval.py`, `codebase/marlbase/utils/envs.py`, `codebase/marlbase/configs/default.yaml`, `configs/`, `tests/`, `CLAUDE.md`.
- **Human checks:** Aiden reviewed the diff; pytest, Black and flake8 passed locally. Ethan approved PR #87.
- **PR:** [#87](https://github.com/aidend04/COMP4900-MARL-PROJECT/pull/87)

### AI-067

**Training run defaults**

- **Date:** 2026-11-17
- **Contributor:** Ethan Abraham
- **Tool:** Anthropic, Claude Code (desktop app); model: Claude Opus 5.5
- **What Claude did:** Training run defaults: Claude added the run length and the checkpoint and video intervals to both Heist algorithm configs, tests for them, and a README section with the training command.
- **Files:** `configs/algorithm/heist_ia2c.yaml`, `configs/algorithm/heist_maa2c.yaml`, `tests/test_algorithm_configs.py`, `README.md`.
- **Human checks:** Ethan reviewed the diff; a short training run and pytest passed locally. Aiden approved PR #83.
- **PR:** [#83](https://github.com/aidend04/COMP4900-MARL-PROJECT/pull/83)

### AI-068

**N-step returns at episode end**

- **Date:** 2026-11-18
- **Contributor:** Aiden D'Souza
- **Tool:** Anthropic, Claude Code (VS Code extension); model: Claude Fable 5.2
- **What Claude did:** Training analysis and codebase change 10.11: Claude read the run logs and probed checkpoints, and found that the n-step returns at an episode's end added the critic's value of a padded step. Claude wrote a findings document, then the fix (`dones_after_end`), its tests and the CLAUDE.md row.
- **Files:** `codebase/marlbase/utils/utils.py`, `codebase/marlbase/ac/model.py`, `tests/test_codebase_nstep.py`, `CLAUDE.md`; the findings document stays on `aiden/fix-nstep-padding`.
- **Human checks:** Aiden reviewed the diff; pytest, Black and flake8 passed locally. Ethan approved PR #88.
- **PR:** [#88](https://github.com/aidend04/COMP4900-MARL-PROJECT/pull/88)

### AI-069

**Gradient and update norms in the log**

- **Date:** 2026-11-18
- **Contributor:** Aiden D'Souza
- **Tool:** Anthropic, Claude Code (VS Code extension); model: Claude Fable 5.2
- **What Claude did:** Codebase change 10.12, after a rerun lost its wins at 22.1M steps: Claude probed the checkpoints around the drop, then added `optimiser_step`, which logs the gradient's size and the parameter change, its tests and the CLAUDE.md row.
- **Files:** `codebase/marlbase/ac/model.py`, `tests/test_codebase_update_log.py`, `CLAUDE.md`.
- **Human checks:** Aiden reviewed the diff; pytest, Black and flake8 passed locally. Ethan approved PR #88.
- **PR:** [#88](https://github.com/aidend04/COMP4900-MARL-PROJECT/pull/88)

### AI-070

**MAPPO config**

- **Date:** 2026-11-18
- **Contributor:** Ethan Abraham
- **Tool:** Anthropic, Claude Code (VS Code extension); model: Claude Opus 5.5
- **What Claude did:** MAPPO config, the first backup: Claude wrote `configs/algorithm/heist_mappo.yaml` from `heist_maa2c.yaml` with the MAPPO base, network class and PPO settings, and tests that the two differ only there.
- **Files:** `configs/algorithm/heist_mappo.yaml`, `tests/test_algorithm_configs.py`.
- **Human checks:** Ethan reviewed the diff; the config tests, Black and flake8 passed locally. Ethan approved PR #88.
- **PR:** [#88](https://github.com/aidend04/COMP4900-MARL-PROJECT/pull/88)

### AI-071

**Hold-release shaping**

- **Date:** 2026-11-19
- **Contributor:** Ethan Abraham
- **Tool:** Anthropic, Claude Code (desktop app); model: Claude Opus 5.5
- **What Claude did:** Hold-release shaping (card [Review Aiden's proposal: stop hacker HACK/RELEASE spam with potential shaping](https://ticktick.com/webapp/#p/6ac65cb7e9aeb90001000072/tasks/6aff56418f08717b50d82352)): Claude explained Aiden's proposal, then wrote the skeleton with TODOs (the `stolen` flag for the ground window, `_finished_hold_step`, `_update_hold_used`, `hold_used` in the true state) and the tests. Ethan wrote the function bodies. Claude then reviewed them, applied small fixes and updated CLAUDE.md.
- **Files:** `heist_env/env.py`, `heist_env/observations/`, `tests/`, `CLAUDE.md`.
- **Human checks:** Ethan wrote and reviewed the implementation; pytest, Black and flake8 passed locally. Ethan approved PR #88.
- **PR:** [#88](https://github.com/aidend04/COMP4900-MARL-PROJECT/pull/88)

### AI-072

**STEAL needs the painting's hold**

- **Date:** 2026-11-20
- **Contributor:** Ethan Abraham
- **Tool:** Anthropic, Claude Code (desktop app); model: Claude Opus 5.5
- **What Claude did:** Ethan's design change: STEAL needs the hacker to hold the painting's alarm, so the hacker is needed even with no alarm penalty. Added the rule to the STEAL mask and `steal`, and updated the tests and CLAUDE.md.
- **Files:** `heist_env/masks.py`, `heist_env/actions.py`, `heist_env/env.py`, `tests/`, `CLAUDE.md`.
- **Human checks:** Pytest, Black and flake8 passed locally. Ethan approved PR #88.
- **PR:** [#88](https://github.com/aidend04/COMP4900-MARL-PROJECT/pull/88)

### AI-073

**Training-run analysis and cherry-pick**

- **Date:** 2026-11-20
- **Contributor:** Aiden D'Souza
- **Tool:** Anthropic, Claude Code (desktop app); model: Claude Fable 5.2
- **What Claude did:** Training-run analysis and the cherry-pick into `main`: Claude read the logs of 66 runs, ran scripted policies, audited the A2C and PPO updates and wrote the report "Heist on a Budget — Training Run Analysis" as a Claude doc, with a checklist of the stacked changes. Aiden and Ethan chose the changes to keep, and Claude cherry-picked them onto a branch from `main`.
- **Files:** Commits from `aiden/fix-nstep-padding`, `aiden/log-update-norms`, `ethan/hold-release-shaping` and `ethan/steal-needs-hold` (AI-068 to AI-072); no new code.
- **Human checks:** Aiden and Ethan chose the changes; pytest, Black and flake8 passed locally on the picked branch. Ethan approved PR #88.
- **PR:** [#88](https://github.com/aidend04/COMP4900-MARL-PROJECT/pull/88)

### AI-074

**Two codebase bugs**

- **Date:** 2026-11-20
- **Contributor:** Ethan Abraham
- **Tool:** Anthropic, Claude Code (desktop app); model: Claude Opus 5.5
- **What Claude did:** Card "Two codebase bugs": changes 10.13 (refresh the target critics every 200 updates, not on an environment-step check) and 10.14 (log only the episodes a rollout trained on). Claude explained both bugs with numbers from the run logs, wrote the skeleton with TODOs, the tests and the CLAUDE.md rows, and reverted formatting-only hunks in `codebase/`. Ethan wrote `update_target`, its counters and calls, and the `running[i]` check.
- **Files:** `codebase/marlbase/ac/model.py`, `codebase/marlbase/ac/train.py`, `tests/`, `CLAUDE.md`.
- **Human checks:** Ethan reviewed the explanation and the tests; pytest, Black and flake8 passed locally. Aiden approved PR #89.
- **PR:** [#89](https://github.com/aidend04/COMP4900-MARL-PROJECT/pull/89)

### AI-075

**Curriculum 1.1: config defaults**

- **Date:** 2026-11-21
- **Contributor:** Aiden D'Souza
- **Tool:** Anthropic, Claude Code (desktop app); model: Claude Fable 5.2
- **What Claude did:** Curriculum step 1.1, config defaults: Claude wrote the roadmap and left to-do comments in the three Heist algorithm configs. Aiden changed `lr` to 1e-4 and `grad_clip` to 0.5. Claude then rewrote the comments, added a test and updated the README and CLAUDE.md.
- **Files:** `configs/algorithm/`, `tests/test_algorithm_configs.py`, `README.md`, `CLAUDE.md`.
- **Human checks:** Aiden made the value changes and reviewed the diff; pytest, Black and flake8 passed locally. Ethan approved PR #90.
- **PR:** [#90](https://github.com/aidend04/COMP4900-MARL-PROJECT/pull/90)

### AI-076

**Curriculum 1.2: hold-start shaping**

- **Date:** 2026-11-21
- **Contributor:** Aiden D'Souza
- **Tool:** Anthropic, Claude Code (desktop app); model: Claude Fable 5.2
- **What Claude did:** Curriculum step 1.2, hold-start shaping: Claude wrote a stub `_hold_start_step` with to-do comments. Aiden wrote its body and added it to `_team_route`. Claude then reviewed it, fixed an inverted hold check, wrote the tests and updated CLAUDE.md and the config comment.
- **Files:** `heist_env/env.py`, `configs/env/heist.yaml`, `tests/`, `CLAUDE.md`.
- **Human checks:** Aiden reviewed Claude's fix and the diff; pytest, Black and flake8 passed locally. Ethan approved PR #91.
- **PR:** [#91](https://github.com/aidend04/COMP4900-MARL-PROJECT/pull/91)

### AI-077

**Curriculum 1.3: hall-alarm cap**

- **Date:** 2026-11-21
- **Contributor:** Aiden D'Souza
- **Tool:** Anthropic, Claude Code (desktop app); model: Claude Fable 5.2
- **What Claude did:** Curriculum step 1.3, the hall-alarm cap: Claude wired the `hall_alarm_cap` key through the config, environment and generator, with to-do comments. Aiden wrote the range check and the capped draw. Claude then reviewed it, fixed a crash when a cap is set, wrote the tests and updated CLAUDE.md.
- **Files:** `heist_env/map_generator.py`, `heist_env/env.py`, `configs/env/heist.yaml`, `tests/`, `CLAUDE.md`.
- **Human checks:** Aiden reviewed Claude's fix and the diff; pytest, Black and flake8 passed locally. Ethan approved PR #92.
- **PR:** [#92](https://github.com/aidend04/COMP4900-MARL-PROJECT/pull/92)

### AI-078

**Curriculum 1.4: load_path**

- **Date:** 2026-11-21
- **Contributor:** Aiden D'Souza
- **Tool:** Anthropic, Claude Code (desktop app); model: Claude Fable 5.2
- **What Claude did:** Curriculum step 1.4, codebase change 10.15 (`algorithm.load_path`): Claude added the config key and a stub `load_checkpoint` with to-do comments. Aiden wrote the function and its call in `main`. Claude then reviewed it, found no bugs, wrote the tests and updated CLAUDE.md and the README.
- **Files:** `codebase/marlbase/ac/train.py`, `codebase/marlbase/configs/default.yaml`, `tests/test_codebase_load_checkpoint.py`, `CLAUDE.md`, `README.md`.
- **Human checks:** Aiden reviewed the diff; pytest, Black and flake8 passed locally. Ethan approved PR #93.
- **PR:** [#93](https://github.com/aidend04/COMP4900-MARL-PROJECT/pull/93)

### AI-079

**Curriculum 1.5: stop_when gate**

- **Date:** 2026-11-21
- **Contributor:** Aiden D'Souza
- **Tool:** Anthropic, Claude Code (desktop app); model: Claude Fable 5.2
- **What Claude did:** Curriculum step 1.5, codebase change 10.16 (`algorithm.stop_when`): Claude chose the config's shape and wrote the skeleton (the `Gate` class, a stub `finish_run`, to-do comments). Aiden wrote the gate methods, `finish_run` and the wiring in `main`. Claude then reviewed it, fixed four bugs, wrote the tests and updated CLAUDE.md and the README.
- **Files:** `codebase/marlbase/utils/gate.py`, `codebase/marlbase/ac/train.py`, `codebase/marlbase/configs/default.yaml`, `tests/test_codebase_gate.py`, `CLAUDE.md`, `README.md`.
- **Human checks:** Aiden reviewed Claude's fixes and the diff; pytest, Black and flake8 passed locally. Ethan approved PR #94.
- **PR:** [#94](https://github.com/aidend04/COMP4900-MARL-PROJECT/pull/94)

### AI-080

**Curriculum 1.6: curriculum driver**

- **Date:** 2026-11-21
- **Contributor:** Ethan Abraham
- **Tool:** Anthropic, Claude Code (desktop app); model: Claude Opus 5.5
- **What Claude did:** Curriculum step 1.6, the curriculum file and driver (card [1.6 Curriculum file and driver](https://ticktick.com/webapp/#p/6ac65cb7e9aeb90001000072/tasks/6b01b6f28f083a94ec1f10f2)): Claude wrote the curriculum config, the `heist_env/curriculum.py` skeleton with TODOs and the tests. Ethan wrote the function bodies. Claude then reviewed them, fixed the file checks, moved the driver to Ethan's v2 layout and applied the Copilot review fixes.
- **Files:** `configs/curriculum/`, `heist_env/curriculum.py`, `tests/test_curriculum.py`, `pyproject.toml`, `README.md`.
- **Human checks:** Ethan wrote the logic and reviewed Claude's fixes; pytest, Black and flake8 passed locally. Aiden approved PR #95.
- **PR:** [#95](https://github.com/aidend04/COMP4900-MARL-PROJECT/pull/95)

### AI-081

**Curriculum 1.7: evaluation script**

- **Date:** 2026-11-21
- **Contributor:** Ethan Abraham
- **Tool:** Anthropic, Claude Code (desktop app); model: Claude Opus 5.5
- **What Claude did:** Curriculum step 1.7, the evaluation script, change 10.4 (card [1.7 Evaluation script (change 10.4)](https://ticktick.com/webapp/#p/6ac65cb7e9aeb90001000072/tasks/6b01b6f28f085913eade4457)): Claude wrote `configs/eval/heist.yaml`, the `heist_env/evaluate.py` skeleton with TODOs and the tests. Ethan wrote the function bodies. Claude then reviewed them, fixed eight bugs, added the per-map `maps.csv` summary and applied the Copilot review fix.
- **Files:** `configs/eval/heist.yaml`, `heist_env/evaluate.py`, `tests/test_evaluate.py`, `CLAUDE.md`, `README.md`.
- **Human checks:** Ethan wrote the logic and reviewed Claude's fixes; pytest, Black and flake8 passed locally, and a trained checkpoint was evaluated on all 7 maps. Aiden approved PR #97.
- **PR:** [#97](https://github.com/aidend04/COMP4900-MARL-PROJECT/pull/97)

### AI-082

**Curriculum 1.10: IPPO config**

- **Date:** 2026-11-21
- **Contributor:** Aiden D'Souza
- **Tool:** Anthropic, Claude Code (desktop app); model: Claude Fable 5.2
- **What Claude did:** Curriculum step 1.10, the IPPO config: Claude made a stub file with to-do comments. Aiden copied the MAPPO config in and turned off the centralised critic. Claude then reviewed it, rebuilt the file after the copy lost its indentation, added tests and updated the README.
- **Files:** `configs/algorithm/heist_ippo.yaml`, `tests/test_algorithm_configs.py`, `README.md`.
- **Human checks:** Aiden reviewed the rebuilt file; pytest, Black and flake8 passed locally, and a short IPPO run passed its gate. Ethan approved PR #96.
- **PR:** [#96](https://github.com/aidend04/COMP4900-MARL-PROJECT/pull/96)

### AI-084

**Curriculum driver fixes**

- **Date:** 2026-11-22
- **Contributor:** Ethan Abraham
- **Tool:** Anthropic, Claude Code (desktop app); model: Claude Opus 5.5
- **What Claude did:** Curriculum driver fixes from Aiden's Nov 22 curriculum tests (items 1, 2 and 5): Claude wrote the skeleton and tests for the manifest replace retry, `--start-from` and `--start-stage`, quoting of odd override values for Hydra, and the `last_stage_min_steps` key; Ethan wrote the implementation. Claude's review then fixed starting at a stage after the first, `prior_steps` with a manifest but no matching entry, quoting of a run of backslashes, and the formatting.
- **Files:** `heist_env/curriculum.py`, `configs/curriculum/`, `tests/test_curriculum.py`, `README.md`.
- **Human checks:** Ethan wrote and reviewed the logic; the curriculum tests, Black and flake8 passed locally. Aiden approved PR #102.
- **PR:** [#102](https://github.com/aidend04/COMP4900-MARL-PROJECT/pull/102)

### AI-086

**Start record fix for --start-from**

- **Date:** 2026-11-22
- **Contributor:** Ethan Abraham
- **Tool:** GitHub Copilot Autofix, then Anthropic, Claude Code (desktop app); model: Not shown (Copilot), Claude Opus 5.5 (Claude Code)
- **What Claude did:** Review finding on PR #102, a `--start-from` run whose start stage fails never saving its start record: Ethan applied Copilot Autofix's two-line fix in `run_seed` (write the manifest right after `start_of` when there is a start and it is not a dry run), and Claude wrote the test that fails the start stage and checks the rerun resumes there from the checkpoint.
- **Files:** `heist_env/curriculum.py` (Copilot), `tests/test_curriculum.py` (Claude).
- **Human checks:** Ethan reviewed the fix; the test fails without it, and the curriculum tests, Black and flake8 passed locally. Aiden approved PR #102.
- **PR:** [#102](https://github.com/aidend04/COMP4900-MARL-PROJECT/pull/102)

### AI-087

**Unavoidable hall alarm share**

- **Date:** 2026-11-22
- **Contributor:** Ethan Abraham
- **Tool:** Anthropic, Claude Code (desktop app); model: Claude Opus 5.5
- **What Claude did:** Aiden's task for a share of training maps with an unavoidable hall alarm (`unavoidable_alarm_share`): Claude wrote the skeleton with to-do steps, the config and environment wiring, the CLAUDE.md wording and the tests. Ethan wrote `is_avoidable` and the generator logic. Claude's review then fixed three bugs.
- **Files:** `heist_env/alarms.py`, `heist_env/map_generator.py`, `heist_env/env.py`, `configs/env/heist.yaml`, `tests/`, `CLAUDE.md`.
- **Human checks:** Ethan reviewed the fixes; pytest, Black and flake8 passed locally. Aiden approved PR #104.
- **PR:** [#104](https://github.com/aidend04/COMP4900-MARL-PROJECT/pull/104)

### AI-088

**Unavoidable alarm away from the entrance**

- **Date:** 2026-11-22
- **Contributor:** Ethan Abraham
- **Tool:** Anthropic, Claude Code (desktop app); model: Claude Opus 5.5
- **What Claude did:** Aiden's design from his #104 review, placing the unavoidable hall alarm away from the entrance (`unavoidable_alarm_min_entrance_distance`): Claude wrote the skeleton with to-do steps, the range checks, the wiring, the CLAUDE.md row and the tests. Ethan wrote the cell scan, the placement and the generator branch. Claude's review then fixed an IndexError and removed two repeated conditions.
- **Files:** `heist_env/map_generator.py`, `heist_env/env.py`, `configs/env/heist.yaml`, `tests/`, `CLAUDE.md`.
- **Human checks:** Ethan reviewed the fixes; pytest, Black and flake8 passed locally. Aiden approved PR #105.
- **PR:** [#105](https://github.com/aidend04/COMP4900-MARL-PROJECT/pull/105)

### AI-089

**Final-run schedule and queue scripts**

- **Date:** 2026-11-24
- **Contributor:** Aiden D'Souza
- **Tool:** Anthropic, Claude Code (desktop app); model: Claude Fable 5.2
- **What Claude did:** Final-run schedule: Claude compared Ethan's final-run plan with the proposal, CLAUDE.md and the TA's feedback and proposed a schedule. On Aiden's request it then wrote the queue scripts (`queue_common.ps1`, `queue_ethan.ps1`, `queue_aiden.ps1`, written entirely by Claude), the single-exit-reward curriculum, fixes for 38 failing tests and the README's run instructions.
- **Files:** `queue_common.ps1`, `queue_ethan.ps1`, `queue_aiden.ps1`, `configs/curriculum/`, `tests/test_evaluate.py`, three restored evaluation maps, `CLAUDE.md`, `README.md`, `.flake8`.
- **Human checks:** Pytest, Black and flake8 passed locally, and the queue was tested against a stand-in for Python. The final runs used these scripts. Aiden approved PR #107.
- **PR:** [#107](https://github.com/aidend04/COMP4900-MARL-PROJECT/pull/107)

### AI-090

**Presentation metrics**

- **Date:** 2026-11-24
- **Contributor:** Aiden D'Souza
- **Tool:** Anthropic, Claude Code (desktop app); model: Claude Fable 5.2
- **What Claude did:** Metrics for the presentation: at Aiden's request Claude proposed and built counts per message type and five details on who was caught and why, in training and evaluation.
- **Files:** `heist_env/radio.py`, `heist_env/env.py`, `heist_env/metrics.py`, `heist_env/evaluate.py`, `tests/`, `CLAUDE.md`. The environment's behaviour is unchanged.
- **Human checks:** Pytest, Black and flake8 passed locally. The final runs logged these metrics. Aiden approved PR #107.
- **PR:** [#107](https://github.com/aidend04/COMP4900-MARL-PROJECT/pull/107)

### AI-091

**Zero-win MAPPO seeds diagnosed**

- **Date:** 2026-11-25
- **Contributor:** Ethan Abraham
- **Tool:** Anthropic, Claude Code (desktop app); model: Claude Opus 5.5
- **What Claude did:** Diagnosed why MAPPO seeds 2 and 3 of the first final run ended at 0% wins: from the logs, a replay video and policy probes, the team had learned to hold the painting's alarm until the time limit. On Ethan's request Claude ran two `guard_still` tests with changed catch and timeout costs and, on his approval, applied the better one to the final configs.
- **Files:** `configs/curriculum/final.yaml`, `final_no_communication.yaml`, `final_full_duplex.yaml`, `final_no_alarm_penalty.yaml` (a timeout costs more than a catch in the guard stages), `configs/curriculum/README.md`.
- **Human checks:** Ethan watched the replay and chose each test; a dry run of each config and the curriculum, config and evaluation tests passed locally. Aiden approved PR #107.
- **PR:** [#107](https://github.com/aidend04/COMP4900-MARL-PROJECT/pull/107)

### AI-092

**Queue order for the restart**

- **Date:** 2026-11-25
- **Contributor:** Aiden D'Souza
- **Tool:** Anthropic, Claude Code (desktop app); model: Claude Fable 5.2
- **What Claude did:** Queue order for the restart. On Aiden's request Claude moved MAPPO seeds 4 and 5 (A08, A09) to the front of Aiden's queue and moved the first start's outputs into `outputs/_archive/` (not in Git).
- **Files:** `queue_aiden.ps1`, `configs/curriculum/README.md`.
- **Human checks:** Aiden reviewed the order; `queue_aiden.ps1 -List` printed the new plan; no tests were run. Aiden approved PR #107.
- **PR:** [#107](https://github.com/aidend04/COMP4900-MARL-PROJECT/pull/107)

### AI-093

**IPPO runs**

- **Date:** 2026-11-29
- **Contributor:** Ethan Abraham
- **Tool:** Anthropic, Claude Code (desktop app); model: Claude Opus 5.5
- **What Claude did:** IPPO runs: on Ethan's request Claude added IPPO seeds 1 to 5 with `final.yaml` to both queues, and watched Ethan's queue hourly (read only).
- **Files:** `queue_ethan.ps1`, `queue_aiden.ps1`, `configs/curriculum/README.md`.
- **Human checks:** Ethan asked for the runs; both queues' `-List`, a `--dry-run` and the config tests passed locally. Aiden approved PR #107.
- **PR:** [#107](https://github.com/aidend04/COMP4900-MARL-PROJECT/pull/107)

### AI-095

**Config defaults follow the full stage**

- **Date:** 2026-11-30
- **Contributor:** Ethan Abraham
- **Tool:** Anthropic, Claude Code (VS Code extension); model: Claude Opus 5.5
- **What Claude did:** Config defaults follow the trained `full` stage: on Ethan's request Claude set `configs/env/heist.yaml` to the final runs' last-stage values, pinned the proposal's values in the earlier curriculum stages so no stage changes, and updated the tests, CLAUDE.md, the curriculum README and config comments.
- **Files:** `configs/env/heist.yaml`, `configs/curriculum/`, `configs/eval/final.yaml` (comment), `CLAUDE.md`, `tests/`.
- **Human checks:** Ethan reviewed the diff; every curriculum stage resolves to the same env before and after; pytest passed apart from one test that also fails without this change, and Black and flake8 passed. Aiden approved PR #107.
- **PR:** [#107](https://github.com/aidend04/COMP4900-MARL-PROJECT/pull/107)

### AI-096

**Repo clean-up**

- **Date:** 2026-12-04
- **Contributor:** Ethan Abraham
- **Tool:** Anthropic, Claude Code (desktop app); model: Claude Opus 5.5
- **What Claude did:** Repo clean-up: on Ethan's request Claude rebuilt `ethan/clean-up` without the run-analysis commits (they stay on `ethan/analyze-output`), rewrote the AI-use rows to one short standard (filling in PR links from GitHub, naming Copilot as AI-055's reviewer and marking the queue scripts as written entirely by Claude), and cut comments that repeat the code, Kanban card and requirement numbers, history notes and people's names from `heist_env/` and `tests/`.
- **Files:** `docs/ai-use.md`, `CLAUDE.md`, comments and docstrings in `heist_env/` and `tests/` (no code changed).
- **Human checks:** Ethan chose each cut and reviewed the diff; pytest, Black and flake8 passed locally. Aiden approved PR #107.
- **PR:** [#107](https://github.com/aidend04/COMP4900-MARL-PROJECT/pull/107)

### AI-097

**Human checks and log layout**

- **Date:** 2026-12-07
- **Contributor:** Ethan Abraham
- **Tool:** Anthropic, Claude Code (desktop app); model: Claude Opus 5.5
- **What Claude did:** Card [Finish the AI log human checks and fix the table layout](https://ticktick.com/webapp/#p/6ac65cb7e9aeb90001000072/tasks/6af294448f080cb36fbab090), from the TA's feedback: Claude turned the log's table into one heading per entry with an index, and rewrote every entry's human checks as results. It read each PR's reviews with the GitHub CLI to record who approved it and whether they asked for changes first, and wrote the proposal-stage checks (AI-002 to AI-008) from what the final proposal and the requirements doc settled.
- **Files:** `docs/ai-use.md`, `CLAUDE.md` (AI-use line).
- **Human checks:** Ethan chose the layout and reviewed the diff; every PR named in the log was checked against GitHub. Aiden approved PR #107.
- **PR:** [#107](https://github.com/aidend04/COMP4900-MARL-PROJECT/pull/107)

### AI-098

**Queue setup step points at `main`**

- **Date:** 2026-12-07
- **Contributor:** Ethan Abraham
- **Tool:** Anthropic, Claude Code (desktop app); model: Claude Opus 5.5
- **What Claude did:** From a review comment on PR #107: the first "Before starting" step told users to pull `aiden/slow-guard-curriculum`, a pre-merge branch a fresh clone won't have. Claude changed it to check out and pull `main`.
- **Files:** `configs/curriculum/README.md`.
- **Human checks:** Ethan passed on the review comment and reviewed the one-line diff; no other file names the old branch. Aiden approved PR #107.
- **PR:** [#107](https://github.com/aidend04/COMP4900-MARL-PROJECT/pull/107)

### AI-099

**Codebase import**

- **Date:** 2026-10-28
- **Contributor:** Ethan Abraham
- **Tool:** Anthropic, Claude Code (client not shown); model: Claude Opus 5.5
- **What Claude did:** Card 1.7, PR 1 of 2: Claude added the MARL book's codebase unchanged from upstream commit 23a5ed2, re-ran its smoke run, ignored its run outputs, excluded `codebase/` from Black and flake8, and documented it in CLAUDE.md. The PR's AI-use section described this but no entry was made; this one was added on 2026-12-09 from the PR and its co-author lines.
- **Files:** `codebase/`, `.gitignore`, `.flake8`, `CLAUDE.md`.
- **Human checks:** Ethan ran the smoke run himself first; Copilot left review comments. Aiden approved PR #10.
- **PR:** [#10](https://github.com/aidend04/COMP4900-MARL-PROJECT/pull/10)

### AI-100

**Codebase setup and repo layout**

- **Date:** 2026-10-28
- **Contributor:** Ethan Abraham
- **Tool:** Anthropic, Claude Code (client not shown); model: Claude Opus 5.5
- **What Claude did:** Card 1.7, PR 2 of 2: Claude removed `hydra-ax-sweeper` from the codebase's requirements, wrote the README's smoke-run section, and set up the repo layout (`heist_env/`, `tests/`, `configs/env/`, `pyproject.toml`). The PR's AI-use section said None; this entry was added on 2026-12-09 from the commits' co-author lines.
- **Files:** `codebase/requirements.txt`, `README.md`, `CLAUDE.md`, `pyproject.toml`, `heist_env/__init__.py`.
- **Human checks:** Copilot left review comments. Aiden approved PR #11.
- **PR:** [#11](https://github.com/aidend04/COMP4900-MARL-PROJECT/pull/11)

### AI-101

**Hall-alarm limit in the map loader**

- **Date:** 2026-10-29
- **Contributor:** Aiden D'Souza
- **Tool:** Anthropic, Claude Code (client not shown); model: Claude Opus 5.5
- **What Claude did:** Claude co-authored the change that makes the map loader reject a map with more than `N_max` hall alarms, and its test. The PR's AI-use section said None apart from the card's writing; this entry was added on 2026-12-09 from the commit's co-author line.
- **Files:** `heist_env/grid_map.py`, `tests/test_grid_map.py`.
- **Human checks:** Ethan approved PR #19.
- **PR:** [#19](https://github.com/aidend04/COMP4900-MARL-PROJECT/pull/19)

### AI-102

**Guard switch and smoke-run order in CLAUDE.md**

- **Date:** 2026-11-13
- **Contributor:** Ethan Abraham
- **Tool:** Anthropic, Claude Code (client not shown); model: Claude Opus 5.5
- **What Claude did:** Claude wrote the CLAUDE.md text for the guard on/off switch, the order of the IA2C smoke runs, and the guard-off fallback on the baseline map. The PR called it a decision record and logged no entry; this one was added on 2026-12-09 from the commits' co-author lines.
- **Files:** `CLAUDE.md`.
- **Human checks:** Copilot left review comments. Aiden approved PR #74.
- **PR:** [#74](https://github.com/aidend04/COMP4900-MARL-PROJECT/pull/74)

### AI-103

**Reward ablations in CLAUDE.md**

- **Date:** 2026-11-14
- **Contributor:** Ethan Abraham
- **Tool:** Anthropic, Claude Code (client not shown); model: Claude Opus 5.5
- **What Claude did:** Claude wrote the CLAUDE.md text for the no-alarm-penalty and single-exit-reward ablations. The PR called it a decision record and logged no entry; this one was added on 2026-12-09 from the commit's co-author line.
- **Files:** `CLAUDE.md`.
- **Human checks:** Copilot left review comments. Aiden approved PR #75.
- **PR:** [#75](https://github.com/aidend04/COMP4900-MARL-PROJECT/pull/75)

### AI-104

**README reproduces a main run**

- **Date:** 2026-12-09
- **Contributor:** Ethan Abraham
- **Tool:** Anthropic, Claude Code (desktop app); model: Claude Opus 5.5
- **What Claude did:** Card [README: install, train, evaluate, reproduce](https://ticktick.com/webapp/#p/6ac65cb7e9aeb90001000072/tasks/6adf88468f084080712c25d4): Claude checked the README against a fresh clone, switched its torch install to the CUDA build every Heist config trains with, added the clone step, and added a section that trains and evaluates MAPPO seed 1. At Ethan's direction, combining seeds into intervals is left to the reader.
- **Files:** `README.md`.
- **Human checks:** Ethan decided the seed-aggregation question; a curriculum `--dry-run` and the evaluation script's `--help` matched the commands; pytest (without the slow tests) passed locally. PR #108 is open as a draft, waiting for Aiden's approval.
- **PR:** [#108](https://github.com/aidend04/COMP4900-MARL-PROJECT/pull/108)

### AI-105

**Code documentation pass**

- **Date:** 2026-12-09
- **Contributor:** Ethan Abraham
- **Tool:** Anthropic, Claude Code (desktop app); model: Claude Opus 5.5
- **What Claude did:** Card [Code documentation pass](https://ticktick.com/webapp/#p/6ac65cb7e9aeb90001000072/tasks/6adf88468f08dc41144799d7): Claude listed every function our codebase changes touch and every `heist_env` module without a docstring, wrote the missing docstrings (each naming its change numbers), fixed two comments labelled 10.10 that belong to 10.8, updated stale docstrings in `evaluate.py` and `curriculum.py`, and added a README table naming the file behind each part of the model.
- **Files:** Docstrings and comments in `codebase/marlbase/` and `heist_env/`, `README.md`. No code changed.
- **Human checks:** Ethan had the `codebase/` part committed on its own; both docstring checks came back clean apart from one nested helper; pytest (without the slow tests), Black and flake8 passed locally. PR #108 is open as a draft, waiting for Aiden's approval.
- **PR:** [#108](https://github.com/aidend04/COMP4900-MARL-PROJECT/pull/108)

### AI-106

**AI-use log completed**

- **Date:** 2026-12-09
- **Contributor:** Ethan Abraham
- **Tool:** Anthropic, Claude Code (desktop app); model: Claude Opus 5.5
- **What Claude did:** Card [Credit contribution statement and AI use log](https://ticktick.com/webapp/#p/6ac65cb7e9aeb90001000072/tasks/6adf88468f08640fc3b6c35a): Claude checked every PR on GitHub against this log, recorded Aiden's approval of PR #107 on nine entries, linked four entries to their second PR, and added AI-099 to AI-103 for the PRs with Claude co-authored commits and no entry.
- **Files:** `docs/ai-use.md`.
- **Human checks:** Every PR's co-author lines, AI-use section and reviews were read with the GitHub CLI; the remaining PRs with no entry used no AI (#1, #3, #4, #70, #71) or were closed without merging (#31, #73, #100, #101, #103). PR #108 is open as a draft, waiting for Aiden's approval.
- **PR:** [#108](https://github.com/aidend04/COMP4900-MARL-PROJECT/pull/108)

### AI-107

**Results archive as a GitHub release**

- **Date:** 2026-12-10
- **Contributor:** Ethan Abraham
- **Tool:** Anthropic, Claude Code (desktop app); model: Claude Opus 5.5
- **What Claude did:** Card [README: install, train, evaluate, reproduce](https://ticktick.com/webapp/#p/6ac65cb7e9aeb90001000072/tasks/6adf88468f084080712c25d4): Claude found the push was failing because the untracked 16 GB `results-archive/` (164 split 7-Zip parts of 100 MiB) exceeds GitHub's file and push limits, uploaded the parts to the [Results archive release](https://github.com/aidend04/COMP4900-MARL-PROJECT/releases/tag/results-archive), linked it from the README, and added `results-archive/` to `.gitignore`. At Ethan's request it then re-cut the same archive into 9 parts of 1,900 MiB (under the 2 GiB release limit) and replaced the 164 release files with them.
- **Files:** `README.md`, `.gitignore`.
- **Human checks:** Ethan chose a GitHub release over Google Drive; all 164 uploaded parts matched the local files by name and size before the release was published. The 9 new parts had the same SHA-256 as the 164 old ones joined, 7-Zip tested them, and the release files matched them by name and size. PR #108 is open as a draft, waiting for Aiden's approval.
- **PR:** [#108](https://github.com/aidend04/COMP4900-MARL-PROJECT/pull/108)

## Keeping the log up to date

1. **Record the use while working.** Include AI assistance with code, debugging, tests, explanations, writing, or slides. Describe the task and how the output influenced the work; avoid vague entries such as “used AI for coding.”
2. **Record the source accurately.** Include the provider, tool, model or version if available, and date. Write `Not shown` when the model is unavailable. Save a prompt summary and, where available, a conversation or transcript reference. Follow any citation format specified by the course.
3. **Connect the evidence.** Link the Kanban card, affected files or sections, and the PR that contains the AI-assisted work. If the work has no PR, write `N/A` and link the relevant artifact, such as slides in the shared Drive folder.
4. **Close the loop before merging.** Fill in the PR link, write the human checks as results in the past tense (what was checked, what passed, who approved the PR), and have the other person review the entry alongside the code. Never leave a check as a plan. Keep earlier entries when adding new ones.
5. **Add the entry in this shape**, and a row for it in the index:

```markdown
### AI-0NN

**Short topic**

- **Date:** YYYY-MM-DD
- **Contributor:** Name
- **Tool:** Provider, tool; model: Model name
- **What Claude did:** One or two sentences, with the card link.
- **Files:** `path/one.py`, `tests/`.
- **Human checks:** Ethan reviewed the diff; pytest, Black and flake8 passed locally. Aiden approved PR #NN.
- **PR:** [#NN](https://github.com/aidend04/COMP4900-MARL-PROJECT/pull/NN)
```

## Reference from the pull request

Add the relevant entry IDs to the PR description so the PR points back to this log:

```markdown
AI use: AI-001, AI-002 — see docs/ai-use.md in this PR.
```

Use only IDs that exist in the log. This gives a traceable path in both directions: **AI-use entry → card / files / PR**, and **PR → AI-use entries**.
