# Training analysis: every run so far, checked against `main`

Nov 18, 2026 · `main` at `25bb5de` · covers Aiden's `outputs/`, Ethan's old `outputs/` and Ethan's `noguard_noalarm_lr1e-4_ckpt1m_seed1` run (about 40 runs).

## Summary

- **One confirmed bug in the training loop.** The n-step returns for the last 15 steps of every episode include the critic's value of a padded step after the episode has ended. It affects IA2C, MAA2C and MAPPO alike.
- **The bug is the most likely reason wins don't last.** Both no-guard, no-penalty runs on current `main` reached about 100% wins and then lost them in the same way, at the point where the error turned negative. This is not proven until a rerun with the fix holds its wins.
- **The environment checked out.** Step-by-step traces of scripted episodes showed the rewards, alarms and guard behaving as CLAUDE.md describes.
- **Two design problems remain after the fix.** Nothing rewards the hacker's hold until the guard is on, and with the spec guard the steal-and-run strategy that every winning run used mostly stops working.
- **Next step:** fix the bug, rerun no guard / no penalty with two seeds, then add the penalty and the guard one at a time (see [Suggested test order](#suggested-test-order)).

Nothing in the repo's code was changed for this analysis.

## Issue 1: returns bootstrap from steps after the episode has ended

### What the code does

`_collect_trajectories` in `codebase/marlbase/ac/train.py` (line 151) sets the done flag only on the one step where an episode ends. The buffer is 432 steps long (`time_limit`), but a baseline episode ends by step 138, so the rest is zero padding with done = False.

`compute_nstep_returns` in `codebase/marlbase/utils/utils.py` (line 38) looks 16 steps ahead (`n_steps`). For the last 15 steps of an episode, that lands on a padded step, whose flag says "not done", so the target critic's value of an all-zero observation is added to the return.

![Timeline of one episode: the last 15 real steps bootstrap from padded steps](img/02-bug-schematic.png)

Upstream mostly avoids this because its environments run every episode to the time limit. Heist episodes end early, and `n_steps` 16 makes the affected window long.

### How big it is

Measured by loading saved checkpoints and comparing the codebase's returns with corrected ones, over 12 episodes per checkpoint:

- 15 steps per episode are affected, always.
- In a 35-step winning episode that is 43% of all steps: the thief's walk home and both EXITs.
- The error averages 0.05 to 0.32 per affected step and reaches −1.55 on single steps. For scale, a win is worth +1.

### What it has to do with the collapse

Both runs below use current `main` (EXIT masked, gamma shaping), no guard, no alarm penalty, lr 1e-4, gradient clipping 0.5.

![Win and steal rate for seeds 1 and 2, with the measured leak at each probed checkpoint](img/01-collapse-and-leak.png)

| Run | Win phase | Leak when the wins go | What the thief does afterwards |
| --- | --- | --- | --- |
| Seed 2 (Aiden) | 100% around 6–9M | mean −0.14 at 8M, −0.30 at 10M | steals, then presses RIGHT into the wall at (6,8) or (7,8) until the timeout |
| Seed 1 (Ethan) | 99% around 20M | mean −0.23 at 21M | steals, then walks to the far corner (8,8) in 12 of 12 episodes |

At 8M in seed 2, the leak moved the mean advantage of the last 15 steps from −0.03 to −0.17. Those steps are the walk home, so the actions that lead to the exit were being pushed down. Two checkpoints later the thief no longer walks home:

![The thief's action shares at the 7M and 10M checkpoints of seed 2](img/03-thief-actions.png)

In every collapsed episode the hacker had already exited correctly, so the EXIT mask works and the hacker is not the problem any more.

**What is and isn't established:** the bug is confirmed, its size is measured, and its sign at both collapses points the right way. Whether it is the whole cause is not established. A rerun with the fix is the test.

### The fix

One line in each `update` method in `codebase/marlbase/ac/model.py` (lines 240 and 328): build the done mask so every step after the end stays done.

```python
# before
batch_done = batch.dones.float().unsqueeze(-1).repeat(1, 1, self.n_agents)

# after: once an episode has ended, every later (padded) step is done too
ended = batch.dones.cumsum(dim=0) > 0
batch_done = ended.float().unsqueeze(-1).repeat(1, 1, self.n_agents)
```

This is a new codebase change (10.11), so it needs a row in CLAUDE.md's table, a unit test, and its own PR.

## Issue 2: nothing teaches the hold until the guard is on

- Every run that won did it with about one alarm trip per episode and no holds. Aiden's penalty −0.01, sight-0 runs reached 80% and 95% wins with `holds` at 0.000.
- In the no-guard, no-penalty runs the hacker stands on the exit for 75–90% of its steps. Shaping pays it the same total for waiting there as for walking to the painting.
- Before the guard arrives, the −0.125 penalty is therefore the only signal for research question 1.

## Issue 3: with the spec guard, steal-and-run mostly stops working

Hand-written policies, 1,000 episodes each on the baseline map. "Dodging" is a crude rule (step away from a guard inside the 5x5 window), so these are floors, not ceilings.

![Win rates of scripted policies under different guard settings](img/04-scripted-policies.png)

- With the spec guard (sight 1, pace 1,2), tripping the painting's alarm is close to fatal: the guard reaches the painting in about 5 steps.
- The hold removes the alert, but a policy that then walks home without watching for the guard is still caught 84% of the time. Guard avoidance matters as much as the hold.
- So with the spec guard the team has to find the hold and the dodging together, with no easier strategy to climb from.

One learned result is better than these scripts: the Nov 14 MAA2C run (guard on, sight 1, penalty 0) reached 29% wins and was still rising, with 36% of its episodes lost to the early exit that is now masked.

## Smaller points

**Entropy 0.01 with the guard on.** In the sight-1 run on current `main`, the summed entropy stays near 6.4 for all 30M steps, close to random. The sight-0 run with the same coefficient did learn, so the coefficient alone is not the cause, but no guard-on, sight-1, −0.125 run with entropy 0.001 exists on current `main` yet.

![Policy entropy over training for three guard-on runs](img/06-entropy.png)

**Target critic refresh.** `step % 200 == 0` is tested on environment steps that advance in multiples of 48, so the target critic refreshes about every 25 updates at irregular gaps. Low priority.

## What each run showed

How episodes ended over the last 10% of each key run, with the steal rate at the end and the best win rate the run ever held.

![Outcome mix, steal rate and best win rate for 14 key runs](img/05-run-outcomes.png)

| Runs | Setting | Result |
| --- | --- | --- |
| Aiden's 9 IA2C baseline-4.3 runs (Nov 11–14) | guard on, `n_steps` 5, little or no shaping | 0 wins; steals (about 20%) only with penalty 0 |
| Aiden's MAA2C 4.3, 10M and 30M | guard on, penalty 0, shaping 0.05 | 10M: steals 60%, caught 99%. 30M: early-exit collapse at 15–21M, then 29% wins by the end |
| Ethan's 4 early MAA2C, matched MAA2C and IA2C; Aiden's IA2C 30M | guard on, −0.25 | 0 wins, caught 61–99%, never steals |
| Ethan's −0.125, sight 0 | guard on | steals 68–84%, caught within a step or two |
| Aiden's −0.01, sight 0, entropy 0.01 (30M and 46.7M) | guard on | 80% and 95% wins, no holds |
| Aiden's −0.01, sight 0, entropy 0.001 (57.5M) | guard on | peak 21%, then EXIT-on-step-1 collapse; ends steal 82%, caught 99% |
| Aiden's −0.15, pace 1,1, sight 1 | guard on | 0 wins, caught 98.5% |
| Ethan's no guard, −0.25 | no guard | timeout 100%; thief never enters the zone |
| No guard, no penalty, before the EXIT mask (Ethan's 3, Aiden's 1) | lr 3e-4 and 1e-4 | peaks 63–75%, lost to early exits and one-sided exits |
| No guard, no penalty, current `main` (seeds 1 and 2) | lr 1e-4 | about 100% wins, then the collapse above; seed 2 ends at steal 0% |
| Aiden's pace 1,1, entropy 0.01, 30M, and the 50M repeat | guard on, −0.125, current `main` | 0 wins, 0 steals, caught 89–94% |
| Aiden's 5 random-map runs | mixed | 0 wins; the only steals (89%) came with no guard and no penalty, before the mask |

The 50M repeat was still running during this analysis. At 13.7M it looked the same as the 30M run.

## Suggested test order

Add one thing at a time, on the baseline map, two seeds each. Move on when the win rate holds at 80% or more over the last 5M steps.

| Step | Change | What to look for |
| --- | --- | --- |
| 1 | Fix the bug; no guard, no penalty (lr 1e-4, clip 0.5) | Both seeds hold 90% or more to the end of the run |
| 2 | Add the −0.125 penalty | Trips per episode fall below 1 while hold steps rise. If the thief stops entering the zone, the penalty is still too high against the +0.5 steal |
| 3 | Guard on, sight 0 | Wins survive the guard; this worked before at −0.01 |
| 4 | Sight 1, pace 1,1 | Holds and dodging appear |
| 5 | Spec pace 1,2 | Same, at full guard speed |
| 6 | Random maps with 0 hall alarms, then the full config | The three smoke runs in CLAUDE.md |

Use entropy 0.001 from step 3 on, with 0.01 only as a comparison.

## Curriculum

The same six steps work as a curriculum: warm-start each stage from the previous stage's checkpoint and move on at the gate instead of after a fixed 30M steps.

- **It conflicts with the spec.** CLAUDE.md says no run starts from a checkpoint or an easier setting. This needs a requirements-doc decision first. IA2C and MAA2C would have to get the same stages and the same total steps.
- **It needs code.** `run.py` cannot load a checkpoint for training. That is a small codebase change.
- **Keep stage 1 short.** The longer it runs, the more firmly the hacker learns to wait on the exit, which is the opposite of the hold.
- **Evaluation doesn't change.** Final checkpoints are still evaluated on the full spec config.

## When to switch to MAPPO

- **Not before the fix.** MAPPO uses the same `compute_nstep_returns`, so it would inherit the bug.
- **Switch early if** step 1 still reaches wins and then loses them in either seed after the fix. That pattern is what PPO's clipped update is meant to address.
- **Otherwise** keep MAA2C until the Nov 21 gate, and switch if it has not passed step 4 by then.
- **Prepare now.** There is no `configs/algorithm/heist_mappo.yaml` yet. Writing it (a copy of `heist_maa2c.yaml` with `PPONetwork`, `num_epochs` 4, `ppo_clip` 0.2) makes the switch one command.

## How this was measured

The scripts are in `outputs/analysis-2026-11-18/` (not in Git; they hold absolute paths to the run folders):

- `summarize.py`: per-run summary of every `results.csv` in ten equal segments.
- `probe.py`: loads a run's checkpoints, plays 12 episodes each in one process, and compares the codebase's n-step returns with corrected ones.
- `oracle.py`: the scripted steal-and-run and hold policies.
- `charts.py`: draws the figures in `img/`.

Run `probe.py` in a single process only. A second set of environment workers next to a live training run stalls on this machine.
