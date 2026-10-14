# CLAUDE.md: Heist Under Degraded Communication

COMP 4900I (Multiagent Aspects of Deep RL, Carleton, Fall 2026) term project by Ethan Abraham and Aiden D'Souza. Instructor: Zinovi Rabinovich.

This file is the source of truth for the project spec. Both of our Claude Code sessions read it. Change it only through a pull request, and update the design doc in the shared Drive folder to match.

## Project in one paragraph

A cooperative heist under degraded communication, built as a custom grid world. A communicator with an outdated map coordinates a hacker and a thief over a shared radio channel against a scripted guard. The team learns to steal the goal without getting caught. The research is about how communication constraints, the hacker's freeze and map staleness affect success, and what communication behaviour the team learns.

## Environment spec (decided)

### Agents

| Agent | In the grid? | Can do | Constraints |
|---|---|---|---|
| Communicator | No | Transmit, receive, update its map | Starts with an outdated map; updates it only from the ground agents' reports |
| Hacker | Yes | Move, transmit, hack a control point (disable an alarm or trip it as a decoy) | Invisible to alarms, visible to the guard; hacking freezes it for k steps; cannot steal the goal |
| Thief | Yes | Move, transmit, steal the goal | The only agent that can steal the goal, needs hacker to disable alarm on goal as goal always has alarm |
| Guard | Yes | Scripted, not learned | See below |

Flow at the very least:
1. Hacker hacks the goal's alarm
2. Thief steals safely
3. Both begin to escape

### Radio rule

- The communicator hears both ground agents, even when they transmit in the same step. There is no collision loss.
- The ground agents hear each other but cannot address each other. Their messages go to the communicator.
- While the communicator is transmitting, neither ground agent can transmit that step. The action is unavailable, not lost.
- When the communicator transmits, both ground agents hear it.
- Message format is fixed. What is learned is when to transmit. Learning what to say is an extension if time allows.

### Guard (scripted)

- Patrols randomly until it hears a tripped alarm.
- Then it takes the shortest path (Dijkstra or A*) to the alarm at 1.5x agent speed, moving 1, 2, 1, 2 cells on alternating steps.
- Catching either ground agent ends the episode as a team loss.

### Map staleness

- The communicator's map is outdated. It learns about alarms and guard positions only from the agents' reports.

### Episode end

- Loss: the guard catches the hacker or the thief.
- Loss: any agent leaves via extraction point before the goal is stolen.
- Win: the thief steals the goal and the agents reach an extraction point safely.

## Learning approach (decided)

- Baseline: Independent A2C. Fewest hyperparameters and cheap updates, but no multi-agent coordination.
- Main solution: A2C with a centralized critic (centralized training, decentralized execution). During training the critic sees the true map and the guard's position. At run time each agent acts only on its own view: what the ground agents see and report, plus the communicator's guidance.
- Backup: PPO with a centralized critic (MAPPO), then QMIX. PPO's clipping is more stable but has more hyperparameters to tune. QMIX's monotonic mixing may struggle with decoy timing (like the climbing game from class).
- All methods are recurrent: each agent runs a GRU over its history of observations and messages.

Key references (details in the design doc's literature review):

- Albrecht, Christianos & Schäfer (2024), *Multi-Agent Reinforcement Learning*, §3.5, §9.3.2, §9.4.2, §9.5.3
- Mnih et al. (2016), A3C (we use the synchronous A2C)
- Lowe et al. (2017), MADDPG (centralized critic)
- Yu et al. (2022), MAPPO
- Rashid et al. (2018), QMIX

## Out of scope for the base project

- Vents (possible later extension)
- Learning message content (Zinovi said a fixed format is fine; extension if time allows)
- A per-agent memory limit (removed)
- A learned guard (possible extension, stub F; Zinovi confirmed we don't have to train it)
- VMAS (Zinovi approved a custom grid)

## Research questions

1. How does heist success rate vary with freeze length k and map staleness?
2. Does the team learn when to transmit, and does the communicator learn when to stay silent so it can receive reports?
3. Does the team learn to use the false-alarm decoy against the scripted guard?

Stub anchor: a mix of B/C (blocked channels) and D (freeze event). F (learning adversary) is a possible extension, not part of the base project.

## Open design questions (not decided yet; do not assume an answer in code)

- [ ] Grid size and map layout(s); fixed or randomized per episode?
- [ ] How map staleness is parameterized (e.g. number or fraction of alarms missing from the old map)
- [ ] Values of k to sweep
- [ ] Can the hacker transmit while frozen? (The brainstorm said hacking equipment blocks the radio.)
- [ ] Does the thief trip alarms? (Implied, since only the hacker is invisible to them.)
- [ ] Guard vision: range and line of sight
- [ ] Observation spaces for each agent
- [ ] Fixed message format: which fields (position, alarm sighting, guard sighting, ...)
- [ ] Reward design (shared team reward? shaping?)
- [ ] RL framework / libraries
- [ ] Where the environment code and tests live in the repo

## Repo workflow

- `main` always works. Never commit to `main` directly.
- Before starting a card: `git checkout main` then `git pull`.
- Branch per card, named `<name>/<topic>`, e.g. `aiden/vmas-baseline`.
- Commit small working steps and push at least daily.
- Open a pull request into `main` when the card is ready; the other person reviews it. Each of us must be able to explain all the code in Q&A.
- Squash and merge, then delete the branch.
- Keep model checkpoints, training runs, datasets and videos out of Git. Add their folders to `.gitignore`.

## Code style and tooling

- Python 3.12.10.
- Format with Black (default line length 88). Run it before every commit.
- Lint with flake8, configured to agree with Black: `max-line-length = 88`, `extend-ignore = E203, W503`.
- Editor: VS Code with the Microsoft Python extension (`ms-python.python`), plus the Microsoft Black Formatter (`ms-python.black-formatter`) and Flake8 (`ms-python.flake8`) extensions.
- Repo layout (where the environment code and tests go) is not decided yet. Don't create a layout without asking.

## How to run and test

TBD once the environment skeleton exists. Fill in: install command, how to run training, how to run tests.

## AI use

- Review every change Claude makes before committing it.
- Log each meaningful use as a new row in `docs/ai-use.md`, following the format and steps in that file (entry ID, date and contributor, tool, purpose, affected files, Kanban card, PR, human review). The course requires us to cite AI use.
- List the entry IDs in the PR description's "AI use" section.

## Where things live

- This repo: code, README, CONTRIBUTING.md, this file, technical notes, `docs/ai-use.md`.
- Shared Google Drive folder "COMP4900 Project": project brief, setup guide, design doc ("MARL - Project Proposal"), slides, recordings.
- TickTick "COMP4900 Project Kanban": tasks and owners.

## Key dates

- Tue Oct 20, 11:59 PM: Preliminary Project Design PDF (plus the video proposal Zinovi confirmed is required)
- Dec 6, 11:59 PM: outcome defence video and slides
- Dec 11, 11:59 PM: Project RnD report and GitHub link