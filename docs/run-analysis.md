# Run analysis: the final runs, stage by stage

Written Nov 30 2026 from the logs and videos in `outputs/` (Ethan's and Aiden's runs merged). It covers the 25 final runs (200 stage logs, 1,102 videos). The archived early runs are in [run-analysis-archive.md](run-analysis-archive.md) (118 runs, 185 logs).

How it was made (AI use: see `docs/ai-use.md`):

1. A script cut every `results.csv` into ten equal step ranges and wrote the means of the main metrics, with each stage's config and `gate.json`, to `outputs/analysis/digests/`.
2. Ten Claude Sonnet sub-agents each read a batch of digests and wrote, for every stage of every run, a grade, behaviour tags and a few sentences (`outputs/analysis/run-notes/`).
3. Checks: every grade was compared with the logged win rate (2 of 385 were wrong and were fixed); every stage of every run has a line; every headline number in sections 1 and 2 was recomputed from the raw `episodes.csv` and `results.csv` files without the scripts; 9 stage notes picked at random were checked number by number against the logs (about 90 numbers, 1 wrong, fixed), and a check of every message count found 1 more (fixed). So expect about 1 number in 100 in the sub-agents' sentences to be off: check a number against the table or the log before quoting it.
4. The tables in this file are made straight from the logs and the videos, not from the agents' text.
5. A decoding script (a working file kept out of Git, `outputs/analysis/video_evidence.py`) decoded every frame of every video back into positions, alarm states and outcomes (section 4). The "Videos" table under each run comes from that.

The charts are in `docs/figures/` (`python -m heist_env.plot_results`). The win rates and intervals come from `python -m heist_env.win_rate` (see the README).

Sections 1, 3 and 4 and the tables are data. Section 2 and the stage sentences also say what the data may mean; those readings are ours to confirm, and none of them is in the slides.

## 1. Results at a glance

Evaluation: each seed's last checkpoint, 500 episodes on each of the 7 maps of `configs/eval/final.yaml` (baseline left out). A seed's win rate is its mean over the 7 maps. The interval is `mean +/- t * s / sqrt(n)` across seeds.

| Run | Seeds | Win rate, 90% CI | Win rate of each seed | Caught | Timeout | Steal |
| --- | --- | --- | --- | --- | --- | --- |
| MAPPO (main) | 5 | 0.26 ± 0.22 | 0.47, 0.00, 0.43, 0.37, 0.00 | 0.60 | 0.15 | 0.50 |
| IPPO | 5 | 0.28 ± 0.07 | 0.28, 0.37, 0.31, 0.17, 0.24 | 0.56 | 0.16 | 0.43 |
| MAA2C | 3 | 0.00 ± 0.00 | 0.00, 0.00, 0.00 | 0.89 | 0.11 | 0.06 |
| IA2C | 3 | 0.00 ± 0.00 | 0.00, 0.00, 0.00 | 0.95 | 0.05 | 0.03 |
| No communication (MAPPO) | 3 | 0.28 ± 0.09 | 0.30, 0.32, 0.23 | 0.66 | 0.05 | 0.53 |
| Full-duplex radio (MAPPO) | 3 | 0.00 ± 0.01 | 0.00, 0.00, 0.01 | 0.76 | 0.23 | 0.29 |
| Memoryless ground agents (MAPPO) | 1 | 0.00 | 0.00 | 0.86 | 0.14 | 0.11 |
| No alarm penalty (MAPPO) | 1 | 0.35 | 0.35 | 0.55 | 0.10 | 0.53 |
| Single exit reward (MAPPO) | 1 | 0.00 | 0.00 | 0.79 | 0.21 | 0.00 |

We report 90% intervals (decided Nov 30: with at most 5 seeds a 95% interval is mostly noise). For reference the 95% half-widths are 0.29 (MAPPO), 0.10 (IPPO), 0.13 (no communication) and 0.02 (full-duplex). IA2C seed 1 won 2 of its 3,500 episodes (0.0006); every other A2C episode was a loss.

Training win rate over the last 1M of the 150M steps (random training maps, 90% CI): MAPPO 0.30 ± 0.26, IPPO 0.39 ± 0.10, MAA2C 0.00, IA2C 0.00, no communication 0.31 ± 0.10, full-duplex 0.02 ± 0.05, memoryless 0.00, no alarm penalty 0.40, single exit reward 0.00.

The full table of secondary metrics is `docs/figures/summary.csv`.

**Without the collapsed seeds (for comparison only).** `docs/figures/working_seeds/` has the same charts with every seed dropped whose evaluation win rate is under 0.05: MAPPO seeds 2 and 5, all MAA2C, IA2C and full-duplex seeds, the memoryless run and the single-exit-reward run. MAPPO's 3 working seeds then win 0.43 ± 0.08 (training: 0.50 ± 0.08), against 0.28 ± 0.07 for IPPO, which loses no seed; the two 90% intervals just touch (0.34 to 0.51 and 0.20 to 0.35). The seeds are picked after seeing their results, so this says what MAPPO reaches when it works, not how often it works: 2 of its 5 seeds ended at 0.00 and none of IPPO's did.

## 2. Main findings (with possible readings)

**The hypothesis.** We said a central critic (CTDE) would learn faster and win more than independent learning under the half-duplex radio. The runs do not support it.

- Within PPO, the two are level: MAPPO 0.26 ± 0.22 against IPPO 0.28 ± 0.07 (90% CI, 5 seeds each). IPPO's interval (0.20 to 0.35) lies inside MAPPO's (0.03 to 0.48). IPPO is the steadier one: all 5 seeds win between 0.17 and 0.37. MAPPO has 3 seeds at 0.37 to 0.47 and 2 seeds at 0.00.
- Within A2C, both fail: MAA2C and IA2C win 0.00 on all 3 seeds each, so the central critic made no visible difference there either.
- The split that matters is PPO against A2C, not central against independent.

**What stops a run.** Three things, in this order of how often they show up:

1. *The hacker never lets go of the painting's alarm.* The team learns to steal early in almost every run (steal 0.79 to 0.97 over the last 1M steps of stage 1 in 22 of the 25 runs), but a win needs both agents to walk back and EXIT, and a holding hacker cannot move. Ten runs are stuck this way in stages 2 and 3: all 6 A2C runs, MAPPO seed 2, the memoryless run, full-duplex seed 2 and no-communication seed 1 (hold steps 100 to 187 of about 205 in the logs). The videos show it directly: all 140 recorded episodes of those runs in stages 2 and 3 run to the time limit; the painting is stolen in 0.87 of them, and in every one of those the alarm is still held on the last frame. The hacker never exits (0 of them); the thief exits alone in 0.30 of them and otherwise is still on the map with the painting. Two examples are in section 4. IPPO seed 1 is a different case: its hacker does release (the alarm is held at the end in 0.11 of its 27 recorded timeouts after a steal), but neither agent reaches the exit, and it does not win until stage 7.
2. *The guard.* The win rate drops at stage 4 in all 13 runs that were winning at the end of stage 3, often to near 0, and only some seeds recover (see `win_rate_by_stage.png`). The seeds that work then level off at 0.4 to 0.5 wins from stage 6 on, and their remaining losses are catches: in the MAPPO evaluation 0.60 of episodes end in a catch, and half the episodes (0.50) end before the steal. In MAPPO's videos of stages 4 to 8 (437 catches), the guard is next to the thief in 0.57 and next to the hacker in 0.48; 0.61 of the catches come before the steal and the alarm is being held in 0.41 of them.
3. *A late collapse.* MAPPO seed 5 held 0.38 wins for the first 6M steps of the last stage and then fell to 0.00 with no change in the environment. Its videos show the same: 0.67 and 0.38 wins in the videos at 3M and 6M steps, then no win in the 28 episodes recorded from 9M on, with the hacker holding 26 to 220 steps per episode on average. Full-duplex seed 1 went the same way (no win in the videos from 15M steps on, hold steps rising to 168).

**Seeds differ more than algorithms do.** With the same code and rewards, MAPPO seeds end anywhere from 0.00 to 0.47. Five seeds give a 90% interval of ± 0.22 for MAPPO, nearly as wide as its mean of 0.26. Only 6 of MAPPO's 35 gated stages passed their gate and 4 of IPPO's 35; no run of any kind passed the stage 5 or stage 7 gate.

**Research question 1, hold length.** The logs give the hold length but not how long the thief needs. The videos give both (928 recorded wins, all runs and stages):

| | Thief's steps inside the painting's zone | Hold that covers the steal | Hold starts before the thief enters | Hold ends after the thief leaves |
| --- | --- | --- | --- | --- |
| All wins | median 7 (5 to 12 for the middle 80%) | median 17 (8 to 46) | median 2 | median 5 |
| MAPPO, stage 8 | median 6 | median 14 | median 2 | median 4 |
| IPPO, stage 8 | median 6 | median 13 | median 1 | median 4 |
| Maps with r = 1 zones | median 5 | median 15 | median 2 | median 6 |
| Maps with r = 2 zones | median 9 | median 19 | median 2 | median 5 |

So in a win the hold is about twice the crossing: it starts a step or two before the thief walks in and ends 4 to 6 steps after the thief has left. The evaluation agrees (median hold 13 for MAPPO, 15 for IPPO in winning episodes, `hold_lengths.png`). The hold being released while the thief is still inside happens in 0.75 of MAPPO's and IPPO's recorded wins of stage 1 (no alarm penalty), 0.42 in stage 2, 0.05 in stage 3 and 0.03 or less after that, so the two penalty stages are where the clean release is learned. On the evaluation's wider and two-alarm maps the mean hold grows to 31 to 147 steps, and in the failing seeds the hold lasts most of the episode.

**Research question 2, when to transmit.** The ground agents learn to stay quiet; the communicator does not. (The videos do not show messages, so this is from the logs alone.)

- In MAPPO's winning episodes the thief sends 1.4 messages and the hacker 0.07 per episode. A message costs a move, and the working seeds stop spending moves on it.
- The communicator transmits on about 0.90 of steps in every run of every algorithm (0.90 MAPPO, 0.96 IPPO, 0.89 MAA2C, 0.91 IA2C). One of its 10 actions is SILENT, so 0.90 is what picking at random gives. It never learned silence or to pick a message for the situation.
- With no radio at all the team wins as often: 0.28 ± 0.09 against MAPPO's 0.26 ± 0.22. So the wins do not depend on messages. (The hacker can still see the steal in its window, because the painting disappears.)
- Dropped messages follow the ground agents' chatter: the communicator's drop rate is 0.06 (MAPPO) and 0.03 (IPPO) but 0.29 (MAA2C) and 0.36 (IA2C), where the thief still transmits on about half its steps.
- Full-duplex did not help: 0.00 ± 0.01. Its 3 seeds failed in the same ways as the others (one never released the hold, two collapsed after the guard), so with 3 seeds this is not proof that removing drops hurts.

**Research question 3, decoys.** The team did not learn to use TRIP. A TRIP happens in 16 of MAPPO's 17,500 evaluation episodes (0.0009 per episode), none of them a win. TRIP is used heavily only in stage 1, where there is no guard and no penalty, and it disappears once the alarm penalty comes in. IA2C still TRIPs 0.48 times per episode at the end, with no wins.

**The one-seed ablations.** Memoryless ground agents: 0.00 (it steals in 0.94 to 0.96 of episodes in stages 1 to 3, but in stages 2 and 3 the hacker holds about 180 of 205 steps and never exits). No alarm penalty: 0.35, inside MAPPO's seed range, with 3.1 and 2.4 alarm trips per episode in stages 2 and 3. Single exit reward: 0.00, and it learned nothing at all (steal never above 0.01 in the logs, and no steal in any of its 147 recorded episodes), which shows the shaping and the steal reward are needed. One seed each, so no interval.

**Why the curriculum.** From scratch on random maps with no curriculum, MAPPO learned only with the guard off (0.99 and 0.98 wins in 30M steps). With the guard on from step 0, every run ended at 0.00 wins and 0.87 to 0.99 caught, including the full config (see `no_curriculum_runs.png` and the archive file).

**Maps.** The evaluation maps differ a lot. MAPPO wins 0.50 on the random no-alarm map and 0.07 on `eval_two_alarms_avoidable`; IPPO 0.68 and 0.04 (`win_rate_by_map.png`).

**Possible readings, not yet tested.**

- The stuck state looks like a standoff. Releasing while the thief is inside the zone costs an alarm penalty, so the hacker has a reason to hold until the thief has left; in the stuck runs the thief often never leaves the zone (the IA2C example in section 4), or leaves and exits while the hacker keeps holding anyway (the MAPPO seed 2 example). Nothing in the reward pushes the hacker off a hold except the one step of shaping for a RELEASE.
- The two PPO methods being level, and the no-communication run matching them, both fit a task whose hard parts (release, then avoid the guard) each agent can learn from its own window. That would also explain why the central critic adds nothing here.
- The communicator's 0.90 sending rate fits a policy that got no learning signal: its messages never changed the outcome, so its actions stayed near random.

## 3. Where the logs differ from our notes and slides

- *"2 of 3 MAPPO seeds learned in guard_still to hold the alarm until the time limit" (first start, Nov 24).* The logs show two different things. Seed 3 did collapse in guard_still (0.91 wins at the end of stage 3, 0.01 at the end of stage 4). Seed 2 never won in any stage: it was already holding until the time limit in stages 1 to 3, before any guard. After the restart, stages 1 to 3 of seeds 1, 2 and 3 repeat the first start exactly (the same numbers to three decimals), so seed 2 fails again and the reward fix could not help it. The fix did help seed 3: its guard_still went from 0.01 to 0.59 wins. Seed 1 was fine both times (0.68, then 0.60).
- *"Seeds 1 and 3 then reached 44% to 45% wins after 10M steps of guard_still."* The test logs show 0.46 and 0.43 over the last 1M steps.
- *"Smoke run 1: baseline map with the guard (passed Nov 11)."* No archived IA2C run on the baseline map with the guard at sight 1 has a win. If that run exists, its log is not in `outputs/_archive/`.
- *"The backup gate triggered" (Nov 21).* The archived evidence is: with the guard on, the matched MAA2C and IA2C runs both ended at 0.00 wins (caught 0.996 and 0.984); with the guard off MAA2C did learn but was unstable (seed 2 at 1.00 wins for 12M steps, then 0.00 for the last 9M), while MAPPO under the same settings reached 1.00 by 3 to 6M steps and stayed there. So it is the "fails to learn" half of the gate, not "below IA2C".
- The stage 2 and 3 gates on alarm trips make no sense for the no-alarm-penalty run (it has no reason to avoid trips), so its stage 3 ran the full 15M steps at 0.96 wins.
- The same evaluation map name was used for different map files in some archived evaluations, so archived evaluation numbers are comparable only on the baseline map.

## 4. What the videos show

Every stage saved a video about every 3M steps: 500 frames of the current policy playing episode after episode on fresh random maps. The renderer draws every cell, agent and alarm zone in a fixed colour, so the decoding script reads each frame back exactly: the map (and from it the time limit), where the thief, the hacker and the guard are, whether the thief carries the painting, and each zone's state. A new episode starts when the map changes. The 1,102 videos of the final runs hold 6,125 episodes; the 1,102 that a video cuts off at its last frame are left out, which leaves 5,023 whole episodes (929 wins, 2,924 catches, 1,170 timeouts).

The decoded videos agree with the training logs at the same steps:

| Per episode | Videos | Logs | Correlation across the 1,102 videos |
| --- | --- | --- | --- |
| Win | 0.185 | 0.182 | 0.89 |
| Caught | 0.582 | 0.559 | 0.89 |
| Timeout | 0.233 | 0.259 | 0.90 |
| Painting stolen | 0.471 | 0.483 | 0.85 |
| Steps | 91.7 | 98.6 | 0.84 |
| Hold steps | 44.2 | 49.0 | 0.82 |

Limits: a video is one sample of the policy (4 to 12 episodes) every 3M steps, so one video proves little and the tables below add a stage's videos together; long episodes are under-counted because the cut-off episode is dropped (hence the lower timeout share); messages and the hacker's TRIP are not drawn, so the videos say nothing about research questions 2 and 3; and a catch is told from a timeout by the step count, not seen.

Examples, each 12 frames spread over one episode (the timer in each frame's panel is the episode's step and time limit). I looked at each of these myself; the sentence under each says what is in the frames.

**A win (MAPPO seed 1, stage 8, 39 steps).** Both agents walk from the entrance to the painting; the zone turns green (disabled) at step 11 with the hacker and the thief inside; the thief has the painting at step 14; by step 18 the zone is armed again and both walk back; both are gone at step 39. The guard stays by the hall alarm in the top left the whole time.

![A win](figures/frame_sheets/win_mappo_seed1_stage8.png)

**Stuck holding, the thief exits alone (MAPPO seed 2, stage 3, 214 of 214 steps).** The hacker starts holding at about step 19; the thief has the painting at step 39, walks to the exit and is gone by step 97; the hacker is still on the same cell with the zone disabled in every frame to step 214.

![Stuck holding, the thief exits](figures/frame_sheets/stuck_mappo_seed2_stage3.png)

**Stuck holding, the thief stays (IA2C seed 1, stage 3, 266 of 266 steps).** The hacker holds from about step 24 to the end; the thief has the painting by step 73 and then moves around inside the disabled zone, next to the painting, until the time limit.

![Stuck holding, the thief stays](figures/frame_sheets/stuck_ia2c_seed1_stage3.png)

**A catch after the steal (MAPPO seed 1, stage 8, 31 steps).** The zone is disabled at step 11 and the thief has the painting at step 14. The thief walks off; the hacker keeps holding through step 28 while the guard walks up from the bottom; at step 31 the guard is next to both agents.

![A catch after the steal](figures/frame_sheets/caught_mappo_seed1_stage8.png)

**After the collapse (MAPPO seed 5, stage 8 at 30M steps, 205 of 205 steps).** A hall alarm goes to alert at step 19 with the thief next to it, which calls the guard there. From step 37 the hacker holds the painting's alarm at the top; the thief stays on or next to the entrance for the rest of the episode and never goes to the painting; the guard stays around the hall alarm between them.

![After the collapse](figures/frame_sheets/collapse_mappo_seed5_stage8.png)

**A2C in the last stage (IA2C seed 2, stage 8, 21 steps).** Both agents stay within two cells of the entrance for 20 steps with the guard a few cells away; the painting's zone stays armed; at step 21 the guard's sight reaches them.

![A2C in the last stage](figures/frame_sheets/caught_ia2c_seed2_stage8.png)

**No shaping (single exit reward, stage 8, 83 steps).** The thief and the hacker move around the lower right of the map and never go near the painting at the top; at step 83 the thief walks into the guard's sight.

![No shaping](figures/frame_sheets/random_single_exit_stage8.png)

## 5. Final runs, one by one

Each run below has a table made straight from its logs (`results.csv` and `gate.json`), then a line per stage. The grade is from the win rate over the stage's last 1M steps: LEARNED (0.80 or more), PARTIAL (0.30 to 0.80), WEAK (0.05 to 0.30), FAILED (under 0.05). The tags are explained in section 6. The Videos table under each run counts what the stage's videos show (section 4).

### 5.1 MAPPO, the main runs (5 seeds)

Across the seeds:

| Stage | Gates passed | Mean steps (M) | Win at the end: mean (lowest to highest seed) |
| --- | --- | --- | --- |
| 1_steal_and_return | 1 of 5 | 29.5 | 0.31 (0.00 to 0.80) |
| 2_hold | 0 of 5 | 10.0 | 0.51 (0.00 to 0.95) |
| 3_hold_clean | 1 of 5 | 14.0 | 0.74 (0.00 to 0.96) |
| 4_guard_still | 2 of 5 | 23.0 | 0.33 (0.00 to 0.60) |
| 5_guard_slow | 0 of 5 | 15.0 | 0.42 (0.00 to 0.63) |
| 6_one_hall_alarm | 2 of 5 | 11.9 | 0.37 (0.00 to 0.50) |
| 7_two_hall_alarms | 0 of 5 | 15.0 | 0.33 (0.00 to 0.47) |
| 8_full | no gate | 31.6 | 0.30 (0.00 to 0.54) |

Findings across these seeds:


All numbers below come from the digests. "Last 1M" means the stage's "Last 1M steps" line; "last tenth" means the last row of the stage's tables. Averages over maps are my own arithmetic on the evaluation table.

**Patterns across seeds**

- Only 3 of 5 seeds end as working teams. Full-environment win (last 1M of 8_full): seed 1 0.51, seed 3 0.54, seed 4 0.45, seed 2 0.00, seed 5 0.00 (seed 5 was 0.38 for its first 6M steps of the stage, then collapsed). Mean win over the 8 evaluation maps: seed 1 0.53, seed 3 0.50, seed 4 0.42, seeds 2 and 5 about 0.00. So the main-run mean across 5 seeds has a very wide spread, and a 95% CI over 5 seeds will be large.
- The failure mode in both dead seeds is the same: the hacker holds the alarm for most of the episode and never gets out. Seed 2 shows it from stage 1 (hold_steps 154 to 186 of about 205 in stages 1 to 3, win 0.00 in all of them, steal 0.96 to 0.98). Seed 5 shows it only in stage 8 (hold_steps 34.51 to 108.18, timeout 0.10 to 0.48, win 0.38 to 0.00). Seed 4 shows a milder version in stage 4 (hold_steps 32.77 to 128.32, win 0.27 to 0.06) and recovers in stage 5.
- Stage 1 (no guard, no alarm penalty) is slow for every seed: win is 0.00 for roughly the first 10M steps (seed 5), 12M (seed 3) and 21M (seed 4), and never leaves 0.00 for seeds 1 and 2 (steal 0.96 but timeout 1.00). Only seed 5 passed the stage 1 gate (27.38M steps); seeds 3 and 4 end at 0.33 and 0.42. Stage 1 uses 27M to 30M steps of the 150M for every seed.
- Gates: only 6 of 35 gated stage runs passed (seed 1: stages 4 and 6; seed 3: stages 4 and 6; seed 5: stages 1 and 3; seeds 2 and 4: none). The 5_guard_slow gate (caught <= 0.25) was never met: caught in the last 1M was 0.31, 0.71, 0.32, 0.54 and 0.48 for seeds 1 to 5. The 7_two_hall_alarms gate was never met either (win 0.44, 0.00, 0.46, 0.38, 0.36). Stage 2 and stage 3 gates failed on alarm_trips for the seeds that win (for example seed 4 stage 2 has win 0.93 but alarm_trips 1.17 against 0.30).
- The three working seeds plateau at about 0.5 win from stage 6 on. Win in 8_full barely moves over 25M to 41M extra steps (seed 1 0.44 to 0.51, seed 3 0.46 to 0.54, seed 4 0.40 to 0.45). The remaining losses are catches (caught 0.42, 0.42, 0.48 in the last 1M of 8_full) and timeouts are small (0.07, 0.05, 0.08). The limit is the guard, not the hold or exit.
- Evaluation is very uneven across maps even for the good seeds. Baseline and eval_rand_511533_no_alarms are 0.76 to 0.95; the two-alarm avoidable map is 0.06 (seed 1), 0.20 (seed 3) and 0.06 (seed 4); with a long hold (146.58, 58.90 and 120.06 mean_hold_length) and long steps_to_win (186.42, 89.76, 179.34). The wider maps (r = 2 alarm zones) are where the hold gets long and the win rate drops.
- Algorithm and compute notes: seeds 1 to 3 were run from `C:/Users/ethan/...` and seeds 4 and 5 from `C:/Users/aiden/...` (load_path in the digests). It is likely a harmless split of the work, but it means the seeds ran on two machines.
- Possible data problem: seed 3 stage 6 and seed 5 stage 3 gate means sit exactly on the threshold (win 0.5; alarm_trips 0.2), which fits a gate that fires as soon as the window average reaches the value. The stage 3 and stage 6 gates therefore end the stage as soon as the number is first hit, not at a stable level.
- Entropy stays high in the dead seeds (seed 2: 4.54 in the last 1M of 8_full; seed 5: 3.15) against 1.46 to 2.42 for seeds 1, 3 and 4. Seed 5's entropy rises again from 2.52 to 3.16 as the collapse deepens.

**Answers to the extra questions**

**1. Hold length.** Last 1M of 8_full, hold_steps / holds: seed 1 14.81 / 0.79 = 18.77 steps per hold; seed 2 48.74 / 0.85 = 57.47; seed 3 14.38 / 0.88 = 16.29; seed 4 28.20 / 0.86 = 32.68; seed 5 105.11 / 0.78 = 134.06. Evaluation mean_hold_length over the 8 maps: seed 1 8.49 (baseline) to 146.58 (two-alarm avoidable), mostly 11.89 to 22.06; seed 2 26.81 to 97.75; seed 3 8.48 to 58.90, mostly 11.54 to 14.91; seed 4 11.86 to 120.06; seed 5 69.74 to 223.43. For the three working seeds, a hold is 16 to 33 steps, about a quarter to a third of a 53 to 73 step episode (ep_len in the last tenth: 56.11, 53.61, 72.98), so the hold is released fairly soon after the steal on normal maps, and the hold grows to 31 to 147 steps on the large r = 2 maps and two-alarm maps where wins are rare. In seeds 2 and 5 the hold lasts most of the episode (hold_steps over ep_len is 0.56 for seed 2 and 0.78 for seed 5 in the last 1M of 8_full) and nobody exits, so the hold is kept far too long. The digests do not give the steps the thief needs to cross the zone, so I cannot say whether the working seeds' holds match the crossing time.

**2. Communication (8_full, last tenth).** Messages per episode, thief / hacker / communicator, with comm_sent / ep_len: seed 1 1.04 / 0.04 / 55.73, 55.73 / 56.11 = 0.99; seed 2 32.60 / 9.81 / 84.30, 84.30 / 91.44 = 0.92; seed 3 0.32 / 0.03 / 51.06, 51.06 / 53.61 = 0.95; seed 4 4.11 / 0.19 / 52.12, 52.12 / 72.98 = 0.71 (about 0.93 two tenths earlier); seed 5 28.22 / 0.25 / 123.28, 123.28 / 135.43 = 0.91. So the communicator transmits on 0.71 to 0.99 of steps in every seed and never learned to stay silent; in the winning seeds the ground agents are nearly silent (under 1.1 messages for seeds 1 and 3, 4.11 for seed 4). The drops follow the ground agents' chatter: communicator drops per episode (first tenth to last tenth of 8_full) are seed 1 1.09 to 0.28, seed 3 0.50 to 0.11, seed 4 1.24 to 1.54 (peak 2.30), seed 2 20.67 to 17.87 and seed 5 1.38 to 4.10. Over the curriculum, drops start very high in stage 1 (last 1M tenth: comm_drop 49.29, 27.88, 15.55, 18.73 and 1.96 for seeds 1 to 5, thief_sent 61.48, 56.42, 18.24, 23.41, 2.96) and fall to about 1 in stages 4 to 8 for seeds 1, 3 and 4. The evaluation drop rate is at most 0.01 (seed 1), 0.003 (seed 3) and 0.04 (seed 4) but 0.13 to 0.23 for seed 2 and 0.04 to 0.15 for seed 5. The ground agents therefore learned to be quiet, and quiet is what the working seeds do, but the communicator's near-constant sending is not selective.

**3. Decoys (TRIP).** Not used at the end by any seed. TRIP per episode in 8_full is 0.000 in the last 1M for seeds 1, 3, 4 and 5 and 0.003 for seed 2; the range over the stage is 0.000 to 0.005. mean_trip_count in the evaluation is 0.000 on most maps and at most 0.008 (seed 2, eval_one_alarm_avoidable), 0.004 (seed 4 and seed 5) and 0.002 (seed 1 and seed 3). TRIP was used heavily only in stage 1, where it costs nothing (last 1M TRIP 11.42, 0.31, 1.25, 2.40 and 0.13 for seeds 1 to 5, with 0.00 wins in seeds 1 and 2), which looks like random flailing, and it vanishes as soon as the alarm penalty comes in (stage 2 last 1M TRIP 1.73, 0.00, 0.24, 0.08, 0.06). The team did not learn to use false-alarm decoys.

**4. Bottleneck stage per seed.**
- Seed 1: stage 2_hold and stage 3 (the hacker holds 101.39 steps per episode and win is 0.00 in stage 2; it learns to release in stage 3, win 0.87). After that the plateau is stage 7 and 8 (0.44 and 0.51), limited by catches (0.45 and 0.42). Gate passes: stages 4 and 6.
- Seed 2: stage 1, and every stage after it, because the hacker never releases (hold_steps 154.33 in stage 1, 179.96 in stage 2, 185.88 in stage 3). No win in any stage. The guard stages add catches (0.94 caught in stage 4, 0.71 in stage 5), but the root fault is in stages 1 to 3.
- Seed 3: stage 1 (first wins only after about 12M steps and 0.33 at the end, gate failed) and the guard stages 5 to 7 (0.62, 0.50, 0.47). It never collapses.
- Seed 4: stage 4_guard_still (win peaks at 0.27 then falls to 0.06 as the hold-until-timeout behaviour returns; timeout 0.59 in the last 1M) and then stage 5 (win under 0.02 for 9M steps) before recovering. Stage 7 (0.38) and stage 8 (0.45) are the plateau.
- Seed 5: stage 8_full, where the collapse happens after 6M steps; before that stage 7 (0.36) is its lowest working stage and stage 4 (0.00 win from 2.5M to 10M) its worst stage before the collapse.
- Seeds differ mainly in whether the hacker ever learns to release and whether that release survives a change in the environment. In seed 2 the stage 5 change (steal reward removed, patrolling guard) drives steal from 0.64 to 0.31 in the first tenth and 0.02 by 4.5 to 6M; seed 5's collapse in stage 8 happens with no change to the environment at all (the only env difference from stage 7 is unavoidable_alarm_share going from 0 to null).

#### curriculum/final/heist_mappo/seed1

*Purpose:* Main MAPPO run (centralised critic, seed 1) trained through the 8-stage final curriculum for 150M steps, to test whether the team learns to steal, hold the alarm, avoid the guard and get both agents out.

**What happened:** Seed 1 learns the full heist, but only to about 0.51 win on random full-environment maps, with 0.42 of episodes ending in a catch. The ground agents almost never use the radio and never use TRIP at the end, and the evaluation is very uneven across maps (0.94 on baseline, 0.06 on the two-alarm map).

| Stage | Steps (M) | Gate | Win | Caught | Timeout | Steal | Alarm trips | Hold steps | Episode steps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1_steal_and_return | 30.0 | not passed | 0.00 | 0.00 | 1.00 | 0.96 | 11.69 | 41.0 | 206.9 |
| 2_hold | 10.0 | not passed | 0.00 | 0.00 | 1.00 | 0.97 | 0.35 | 101.4 | 205.4 |
| 3_hold_clean | 15.0 | not passed | 0.87 | 0.00 | 0.13 | 0.94 | 0.18 | 20.8 | 90.5 |
| 4_guard_still | 21.7 | passed | 0.60 | 0.27 | 0.13 | 0.77 | 0.05 | 53.5 | 93.2 |
| 5_guard_slow | 15.0 | not passed | 0.63 | 0.31 | 0.06 | 0.76 | 0.06 | 19.1 | 57.6 |
| 6_one_hall_alarm | 8.5 | passed | 0.50 | 0.36 | 0.14 | 0.61 | 0.26 | 33.5 | 77.1 |
| 7_two_hall_alarms | 15.0 | not passed | 0.44 | 0.45 | 0.11 | 0.63 | 0.37 | 26.0 | 71.2 |
| 8_full | 34.7 | none | 0.51 | 0.42 | 0.07 | 0.66 | 0.46 | 14.8 | 53.7 |

Win, caught, timeout and steal are shares of episodes over the stage's last 1M steps.

- **1_steal_and_return** (FAILED; steals-never-exits, gate-failed-cap, TRIP-noise, chatty-communicator, flat): Steal rises from 0.13 in the first tenth to 0.96 at the end, but win stays 0.00 and every episode times out (timeout 1.00, ep_len about 205). The team sets off 11.69 alarms per episode (no penalty here) and the hacker uses TRIP 11.42 times per episode by the end, with 14.24 holds per episode, which looks like flailing. The communicator sends 188.41 messages per episode in the last tenth against an ep_len of 206.07, and the gate (win 0.8) fails at the 30M cap.
- **2_hold** (FAILED; steals-never-exits, hold-until-timeout, gate-failed-cap, alarm-sloppy): The alarm penalty drops alarm_trips from 2.29 in the first tenth to 0.35 in the last, and TRIP falls from 18.13 to 1.73. Steal is 0.97 but win is 0.00 with timeout 1.00: the hacker holds 101.39 steps of a 205.42 step episode (1.15 holds), so it holds for most of the time and nobody exits. The gate fails on both win and alarm_trips (0.35 against 0.30).
- **3_hold_clean** (LEARNED; improving, gate-failed-cap): Win climbs from 0.00 to 0.86 in the last 1M (0.85 in the last tenth) while timeout falls from 1.00 to 0.15 and ep_len from 205.52 to 92.76. hold_steps falls from 125.92 to 21.57 per episode with about 1.0 holds per episode, so the hacker learns to release after the steal and stop sitting on the alarm. The gate is missed narrowly (win 0.86 against 0.90) at the 15M cap, and alarm_trips stays at 0.19.
- **4_guard_still** (PARTIAL; shock-recovered, improving, collapse-recovered, catch-limited, gate-passed): The guard is added and win drops from 0.86 to 0.14 in the first tenth, with 0.81 of episodes ending in a catch. Win climbs to 0.54 by 13 to 15M, dips to 0.36 at 17.4 to 19.6M (timeout 0.36, hold_steps 99.88, ep_len 128.54), then recovers to 0.60 in the last 1M. The gate (win 0.60, timeout 0.12, caught 0.28) passes at 21.75M, so the stage stops early.
- **5_guard_slow** (PARTIAL; catch-limited, improving, gate-failed-cap): Patrolling guard and a catch cost of -1.5. Win starts at 0.49 (down from 0.60) and rises slowly to 0.63 at the end. Caught falls from 0.43 to 0.31 and timeout stays low at 0.06, so losses are catches. The gate fails only on caught (0.31 against 0.25) at the 15M cap.
- **6_one_hall_alarm** (PARTIAL; catch-limited, flat, gate-passed): Win starts at 0.44, dips to 0.40 and ends at 0.50 in the last 1M, with caught about 0.36 and alarm_trips rising from 0.21 to 0.27. hold_steps falls from 45.03 to 33.53. The gate (win 0.50, timeout 0.14) passes at 8.46M.
- **7_two_hall_alarms** (PARTIAL; catch-limited, alarm-sloppy, gate-failed-cap): Win starts at 0.37 and ends at 0.44, with caught rising from 0.41 to 0.45 and alarm_trips 0.35 to 0.36. Timeout drops from 0.22 to 0.11, so more episodes finish but more of them end in a catch. The gate fails on win (0.44 against 0.50) at the 15M cap.
- **8_full** (PARTIAL; catch-limited, alarm-sloppy, improving, no-gate, quiet-ground, chatty-communicator): Win rises slowly from 0.44 to 0.51 over 34.7M steps and is flat at about 0.50 from 17M on. Caught stays near 0.42, alarm_trips about 0.44, TRIP 0.00, and ep_len falls from 69.64 to 53.70. Hold: 14.81 hold_steps over 0.79 holds is about 18.77 steps per hold. In the last tenth the thief sends 1.04 messages, the hacker 0.04, and the communicator 55.73 against an ep_len of 56.11, so it transmits almost every step. Communicator drops fall from 1.09 to 0.28 per episode.

**Evaluation:** Baseline is 0.94 win but the other maps are low or uneven: eval_no_alarms 0.61, eval_one_alarm_avoidable 0.20, eval_one_alarm_avoidable_large 0.57, eval_two_alarms_avoidable 0.06 (caught 0.69, timeout 0.25, mean_hold_length 146.58, steps_to_win 186.42). The random maps give 0.36 (two alarms), 0.89 (no alarms) and 0.61 (one alarm). mean_trip_count is 0.00 on 7 maps and 0.002 on the two-alarm map, ground agents send 0.01 to 5.16 messages, and the communicator drop rate is at most 0.01.

Videos (decoded frame by frame; whole episodes only):

| Stage | Videos | Episodes | Win | Caught | Timeout | Painting stolen | Mean steps holding the painting's alarm | Timeouts with that alarm still held at the end | Timeouts with the thief already out |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1_steal_and_return | 9 | 17 | 0 | 0 | 17 | 16 | 69 of 204 | 6 of 17 | 0 of 17 |
| 2_hold | 3 | 5 | 0 | 0 | 5 | 4 | 40 of 227 | 0 of 5 | 0 of 5 |
| 3_hold_clean | 4 | 9 | 5 | 0 | 4 | 8 | 29 of 162 | 0 of 4 | 0 of 4 |
| 4_guard_still | 7 | 39 | 20 | 15 | 4 | 27 | 31 of 76 | 2 of 4 | 1 of 4 |
| 5_guard_slow | 4 | 33 | 18 | 14 | 1 | 23 | 26 of 55 | 0 of 1 | 0 of 1 |
| 6_one_hall_alarm | 2 | 10 | 3 | 4 | 3 | 5 | 13 of 89 | 0 of 3 | 0 of 3 |
| 7_two_hall_alarms | 4 | 23 | 9 | 12 | 2 | 14 | 18 of 72 | 0 of 2 | 0 of 2 |
| 8_full | 11 | 89 | 46 | 37 | 6 | 57 | 16 of 52 | 2 of 6 | 0 of 6 |


#### curriculum/final/heist_mappo/seed2

*Purpose:* Main MAPPO run (centralised critic, seed 2) trained through the 8-stage final curriculum for 150M steps, to test whether the team learns to steal, hold the alarm, avoid the guard and get both agents out.

**What happened:** Seed 2 never wins a single episode in any stage or in the evaluation (mean_win 0.00 on all 8 maps). The hacker learns to keep holding the alarm for almost the whole episode instead of releasing it, so nobody exits in the no-guard stages, and once the guard arrives the team is caught in 0.94 of episodes by the end.

| Stage | Steps (M) | Gate | Win | Caught | Timeout | Steal | Alarm trips | Hold steps | Episode steps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1_steal_and_return | 30.0 | not passed | 0.00 | 0.00 | 1.00 | 0.96 | 3.29 | 154.3 | 205.8 |
| 2_hold | 10.0 | not passed | 0.00 | 0.00 | 1.00 | 0.95 | 0.18 | 180.0 | 204.0 |
| 3_hold_clean | 15.0 | not passed | 0.00 | 0.00 | 1.00 | 0.98 | 0.02 | 185.9 | 205.2 |
| 4_guard_still | 25.0 | not passed | 0.00 | 0.94 | 0.06 | 0.64 | 0.03 | 39.7 | 60.0 |
| 5_guard_slow | 15.0 | not passed | 0.00 | 0.71 | 0.29 | 0.39 | 0.02 | 89.8 | 125.3 |
| 6_one_hall_alarm | 15.0 | not passed | 0.00 | 0.90 | 0.10 | 0.33 | 0.21 | 79.8 | 114.1 |
| 7_two_hall_alarms | 15.0 | not passed | 0.00 | 0.80 | 0.20 | 0.30 | 0.27 | 85.1 | 119.6 |
| 8_full | 25.0 | none | 0.00 | 0.94 | 0.06 | 0.43 | 0.38 | 48.7 | 86.8 |

Win, caught, timeout and steal are shares of episodes over the stage's last 1M steps.

- **1_steal_and_return** (FAILED; steals-never-exits, hold-until-timeout, gate-failed-cap, chatty-communicator): Steal rises from 0.05 to 0.96 but win is 0.00 and timeout 1.00 in every tenth. From 6M on the hacker holds 170 to 178 of about 205 steps per episode with about 1.0 holds, and TRIP falls to near 0. In the last 1M the policy gets noisier again (holds 5.02, alarm_trips 3.29, TRIP 0.31). The communicator sends 184.96 messages per episode in the last tenth against ep_len 205.73.
- **2_hold** (FAILED; steals-never-exits, hold-until-timeout, gate-failed-cap): Alarm penalty cuts alarm_trips from 1.05 to 0.18, which meets the 0.30 limit, but win stays 0.00 and timeout 1.00. The hacker holds 179.96 of 204.01 steps per episode (0.997 holds) in the last 1M, so it holds from the steal to the time limit. The gate fails on win only.
- **3_hold_clean** (FAILED; steals-never-exits, hold-until-timeout, gate-failed-cap): Steal reaches 0.98 and alarm_trips falls to 0.02, but win is 0.00 for the whole stage, with hold_steps 185.88 of ep_len 205.23. The hacker never releases, so the thief cannot get the team out. Seed 1 learned to release in this stage; seed 2 did not.
- **4_guard_still** (FAILED; catch-limited, gate-failed-cap, declining): Guard added; win 0.00 throughout. Timeout drops from 0.35 to 0.06 as the hacker shortens holds (hold_steps 70.79 down to 41.88, ep_len 94.23 to 61.25), but caught rises from 0.65 to 0.94. By the end the thief is caught in 0.81 of episodes, 0.60 while carrying the painting.
- **5_guard_slow** (FAILED; never-steals, catch-limited, shock-recovered, gate-failed-cap): Steal drops from 0.64 to 0.31 in the first tenth and to 0.02 by 4.5 to 6M (the steal reward is now 0), then recovers to 0.37 at the end. Win is 0.00; caught is 0.50 to 0.70 and timeout 0.29 to 0.50, with hold_steps about 90 to 112. The hacker caught while holding is about 0.14 to 0.18 of episodes.
- **6_one_hall_alarm** (FAILED; catch-limited, declining, gate-failed-cap): Win stays 0.00; caught rises from 0.70 to 0.89 and timeout falls from 0.30 to 0.11, with steal about 0.31 to 0.36. The thief is caught in 0.71 of episodes in the last tenth. Shaping stays near 0.42, so the team is no closer to the route than in stage 5.
- **7_two_hall_alarms** (FAILED; catch-limited, flat, gate-failed-cap): Win stays 0.00, caught goes from 0.89 to 0.79 and timeout from 0.11 to 0.21. Steal is 0.21 to 0.29 and alarm_trips 0.27 in the last 1M. Entropy rises from 4.21 to 4.49, which suggests the policy is getting more random, not less.
- **8_full** (FAILED; catch-limited, flat, no-gate, chatty-communicator): Win is 0.00 for all 25M steps; caught climbs from 0.88 to 0.94 and steal from 0.32 to 0.43. Hold: 48.74 hold_steps over 0.85 holds is about 57.47 steps per hold. In the last tenth the thief sends 32.60 messages per episode, the hacker 9.81 and the communicator 84.30 against ep_len 91.44 (about 0.92 of steps), with 17.87 communicator drops.

**Evaluation:** Win is 0.00 on all 8 maps and caught is 0.84 to 0.98. Steal is 0.79 on baseline and 0.76 on eval_rand_511533_no_alarms but only 0.08 on the two-alarm avoidable map. The communicator drop rate is 0.13 to 0.23 on every map, much higher than seed 1 (at most 0.01), and mean_trip_count is at most 0.01.

Videos (decoded frame by frame; whole episodes only):

| Stage | Videos | Episodes | Win | Caught | Timeout | Painting stolen | Mean steps holding the painting's alarm | Timeouts with that alarm still held at the end | Timeouts with the thief already out |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1_steal_and_return | 9 | 19 | 0 | 0 | 19 | 16 | 149 of 197 | 18 of 19 | 1 of 19 |
| 2_hold | 3 | 7 | 0 | 0 | 7 | 7 | 172 of 195 | 7 of 7 | 2 of 7 |
| 3_hold_clean | 4 | 9 | 0 | 0 | 9 | 8 | 180 of 203 | 9 of 9 | 8 of 9 |
| 4_guard_still | 8 | 52 | 0 | 46 | 6 | 28 | 50 of 65 | 6 of 6 | 3 of 6 |
| 5_guard_slow | 4 | 10 | 0 | 3 | 7 | 2 | 153 of 178 | 7 of 7 | 0 of 7 |
| 6_one_hall_alarm | 4 | 12 | 0 | 9 | 3 | 8 | 85 of 151 | 2 of 3 | 0 of 3 |
| 7_two_hall_alarms | 4 | 18 | 0 | 16 | 2 | 5 | 33 of 93 | 0 of 2 | 0 of 2 |
| 8_full | 8 | 34 | 0 | 32 | 2 | 13 | 38 of 92 | 1 of 2 | 0 of 2 |


#### curriculum/final/heist_mappo/seed3

*Purpose:* Main MAPPO run (centralised critic, seed 3) trained through the 8-stage final curriculum for 150M steps, to test whether the team learns to steal, hold the alarm, avoid the guard and get both agents out.

**What happened:** Seed 3 is the slowest to learn the basics (first wins after 18M steps in stage 1) but ends as a working team, at 0.54 win in the full environment with 0.42 of episodes ending in a catch. It uses almost no radio from the ground agents and no TRIP at the end.

| Stage | Steps (M) | Gate | Win | Caught | Timeout | Steal | Alarm trips | Hold steps | Episode steps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1_steal_and_return | 30.0 | not passed | 0.33 | 0.00 | 0.67 | 0.88 | 5.38 | 21.7 | 163.4 |
| 2_hold | 10.0 | not passed | 0.69 | 0.00 | 0.31 | 0.91 | 1.56 | 15.9 | 116.8 |
| 3_hold_clean | 15.0 | not passed | 0.91 | 0.00 | 0.09 | 0.96 | 0.29 | 26.2 | 80.8 |
| 4_guard_still | 18.3 | passed | 0.59 | 0.31 | 0.09 | 0.73 | 0.11 | 28.3 | 65.1 |
| 5_guard_slow | 15.0 | not passed | 0.62 | 0.32 | 0.07 | 0.74 | 0.09 | 20.6 | 58.2 |
| 6_one_hall_alarm | 5.8 | passed | 0.50 | 0.41 | 0.09 | 0.66 | 0.29 | 26.9 | 72.5 |
| 7_two_hall_alarms | 15.0 | not passed | 0.47 | 0.44 | 0.09 | 0.63 | 0.39 | 25.0 | 66.2 |
| 8_full | 40.8 | none | 0.54 | 0.42 | 0.04 | 0.69 | 0.56 | 14.4 | 52.0 |

Win, caught, timeout and steal are shares of episodes over the stage's last 1M steps.

- **1_steal_and_return** (PARTIAL; steals-never-exits, alarm-sloppy, chatty-communicator, improving, gate-failed-cap): Win is 0.00 for the first 12M steps (steal 0.79 to 0.93, hold_steps 137 down to 40) and then climbs to 0.09 at 18 to 21M and 0.33 in the last 1M as the hacker releases. alarm_trips is 5.38 and TRIP 1.25 per episode in the last 1M because alarms carry no penalty here. The communicator sends 158.35 messages per episode in the last tenth against ep_len 164.36. The 0.80 gate fails at the 30M cap.
- **2_hold** (PARTIAL; improving, alarm-sloppy, gate-failed-cap): Win starts at 0.34 and rises to 0.69 in the last 1M; timeout falls from 0.66 to 0.31 and ep_len from 162.41 to 116.78. The alarm penalty brings alarm_trips from 3.22 to 1.56, still far above the 0.30 gate. Ground-agent messages fall from 18.04 and 13.49 to 5.75 and 2.16 per episode.
- **3_hold_clean** (LEARNED; improving, gate-failed-cap): Win rises from 0.68 to 0.91 in the last 1M, and alarm_trips falls from 0.92 to 0.29, so the gate is missed only on alarm_trips (0.29 against 0.20). ep_len falls from 116.71 to 82.15 and hold_steps stays about 22 to 27 with about 1.2 holds per episode.
- **4_guard_still** (PARTIAL; shock-recovered, improving, catch-limited, gate-passed): Guard added; win drops from 0.91 to 0.19 and caught is 0.75 in the first tenth. Win climbs steadily to 0.59 and caught falls to 0.32, and the gate (win 0.60, timeout 0.09, caught 0.31) passes at 18.32M. Unlike seed 1 there is no mid-stage collapse.
- **5_guard_slow** (PARTIAL; improving, catch-limited, gate-failed-cap): Win starts at 0.50 and rises slowly to 0.62. Caught falls from 0.43 to 0.32 and timeout is about 0.06, so losses are catches. The gate fails only on caught (0.32 against 0.25) at the 15M cap.
- **6_one_hall_alarm** (PARTIAL; flat, catch-limited, gate-passed): Win starts at 0.45 and is 0.50 in the last 1M with caught about 0.41 to 0.46 and alarm_trips about 0.29 to 0.38. The gate (win 0.50, timeout 0.09) passes quickly at 5.83M.
- **7_two_hall_alarms** (PARTIAL; improving, catch-limited, alarm-sloppy, gate-failed-cap): Win starts at 0.37 and rises slowly to 0.47 in the last 1M, just under the 0.50 gate. Caught is 0.44 and alarm_trips 0.39. Messages from the ground agents shrink to about 1.02 (thief) and 0.19 (hacker) per episode.
- **8_full** (PARTIAL; improving, catch-limited, alarm-sloppy, no-gate, quiet-ground, chatty-communicator): Win rises from 0.46 to 0.54 over 40.8M steps, and timeout falls from 0.11 to 0.05. Caught stays about 0.41 to 0.44 and alarm_trips rises from 0.35 to 0.56. Hold: 14.38 hold_steps over 0.88 holds is about 16.29 steps per hold. In the last tenth the thief sends 0.32 messages, the hacker 0.03 and the communicator 51.06 against ep_len 53.61, so it transmits on nearly every step. TRIP is 0.00 and communicator drops fall from 0.50 to 0.11.

**Evaluation:** Baseline is 0.95 win and eval_rand_511533_no_alarms 0.86, but maps with alarms are low: eval_one_alarm_avoidable 0.25, eval_two_alarms_avoidable 0.20, eval_rand_232090_two_alarms 0.23, with caught 0.64 to 0.73. mean_hold_length is 8.48 to 14.91 on most maps but 33.75 on the large one-alarm map and 58.90 on the two-alarm map. mean_trip_count is 0.00 on 7 maps (0.002 on one), the thief sends 0.12 to 0.54 messages and the communicator drop rate is at most 0.003.

Videos (decoded frame by frame; whole episodes only):

| Stage | Videos | Episodes | Win | Caught | Timeout | Painting stolen | Mean steps holding the painting's alarm | Timeouts with that alarm still held at the end | Timeouts with the thief already out |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1_steal_and_return | 9 | 19 | 1 | 0 | 18 | 15 | 58 of 197 | 6 of 18 | 2 of 18 |
| 2_hold | 3 | 8 | 4 | 0 | 4 | 8 | 30 of 150 | 1 of 4 | 2 of 4 |
| 3_hold_clean | 4 | 17 | 14 | 0 | 3 | 15 | 26 of 102 | 1 of 3 | 1 of 3 |
| 4_guard_still | 6 | 37 | 21 | 12 | 4 | 32 | 30 of 67 | 3 of 4 | 1 of 4 |
| 5_guard_slow | 4 | 36 | 24 | 11 | 1 | 27 | 20 of 49 | 0 of 1 | 0 of 1 |
| 6_one_hall_alarm | 1 | 7 | 4 | 3 | 0 | 6 | 19 of 60 | none | none |
| 7_two_hall_alarms | 4 | 37 | 15 | 21 | 1 | 22 | 22 of 48 | 1 of 1 | 0 of 1 |
| 8_full | 13 | 110 | 51 | 54 | 5 | 69 | 17 of 54 | 2 of 5 | 0 of 5 |


#### curriculum/final/heist_mappo/seed4

*Purpose:* Main MAPPO run (centralised critic, seed 4) trained through the 8-stage final curriculum for 150M steps, to test whether the team learns to steal, hold the alarm, avoid the guard and get both agents out.

**What happened:** Seed 4 learns the no-guard stages well (0.96 win by stage 3) but stage 4 goes badly: wins peak at 0.27 and fall back to 0.06 as the hacker goes back to holding. It recovers in stage 5 and ends the full environment at 0.45 win, the lowest of the three seeds that win, with 0.48 caught.

| Stage | Steps (M) | Gate | Win | Caught | Timeout | Steal | Alarm trips | Hold steps | Episode steps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1_steal_and_return | 30.0 | not passed | 0.42 | 0.00 | 0.58 | 0.93 | 6.74 | 28.0 | 159.1 |
| 2_hold | 10.0 | not passed | 0.93 | 0.00 | 0.07 | 0.99 | 1.17 | 13.6 | 77.2 |
| 3_hold_clean | 15.0 | not passed | 0.96 | 0.00 | 0.04 | 0.99 | 0.25 | 20.6 | 68.9 |
| 4_guard_still | 25.0 | not passed | 0.06 | 0.35 | 0.59 | 0.74 | 0.04 | 128.3 | 149.5 |
| 5_guard_slow | 15.0 | not passed | 0.39 | 0.54 | 0.07 | 0.69 | 0.10 | 46.5 | 86.1 |
| 6_one_hall_alarm | 15.0 | not passed | 0.43 | 0.53 | 0.05 | 0.62 | 0.31 | 25.5 | 67.4 |
| 7_two_hall_alarms | 15.0 | not passed | 0.38 | 0.53 | 0.09 | 0.57 | 0.42 | 31.5 | 73.2 |
| 8_full | 25.0 | none | 0.45 | 0.48 | 0.08 | 0.64 | 0.33 | 28.2 | 72.9 |

Win, caught, timeout and steal are shares of episodes over the stage's last 1M steps.

- **1_steal_and_return** (PARTIAL; steals-never-exits, alarm-sloppy, chatty-communicator, improving, gate-failed-cap): Win is 0.00 for the first 21M steps (steal 0.78 to 0.95), then rises to 0.12 at 24 to 27M and 0.42 in the last 1M as hold_steps falls from 136.54 to 29.84. With no alarm penalty the team sets off 6.74 alarms and uses TRIP 2.40 times per episode in the last 1M. The communicator sends 154.73 messages per episode in the last tenth against ep_len 172.30. The 0.80 gate fails at the cap.
- **2_hold** (LEARNED; improving, gate-failed-cap): Win rises from 0.47 to 0.93, timeout falls from 0.53 to 0.07 and ep_len from 150.55 to 77.16. The gate misses only on alarm_trips (1.17 against 0.30), which falls from 4.06 to 1.17. Ground-agent messages fall to 1.27 (thief) and 0.57 (hacker) per episode.
- **3_hold_clean** (LEARNED; flat, gate-failed-cap): Win is 0.93 to 0.96 with one dip to 0.86 at 3.0 to 4.5M (hold_steps 48.06). alarm_trips falls from 0.78 to 0.25, just above the 0.20 limit, so the gate fails on that alone. In the last 1M win is 0.96 and ep_len 68.90.
- **4_guard_still** (WEAK; shock-recovered, collapse, hold-until-timeout, catch-limited, gate-failed-cap): Guard added; win falls from 0.96 to 0.04 in the first tenth with caught 0.71. Win climbs to 0.27 at 12.5 to 15M, then collapses to 0.06 in the last 1M as timeout rises from 0.03 to 0.59 and hold_steps from 32.77 to 128.32 (ep_len 148.95). Caught falls from 0.81 to 0.35 only because the hacker holds again instead of acting.
- **5_guard_slow** (PARTIAL; shock-recovered, improving, catch-limited, gate-failed-cap): Win is under 0.02 for the first 9M steps (timeout 0.42 to 0.48, hold_steps 102 to 108), then climbs to 0.39 in the last 1M as timeout drops to 0.07 and hold_steps to 46.48. Caught stays 0.51 to 0.57, so the gate fails on win and caught (0.54). The hacker caught while holding is 0.18 to 0.20 early and 0.11 at the end.
- **6_one_hall_alarm** (PARTIAL; improving, catch-limited, gate-failed-cap): Win starts at 0.25 and rises to 0.43 in the last 1M, with caught about 0.53 to 0.61. alarm_trips is 0.31 in the last 1M. The gate (win 0.50) is missed at the 15M cap.
- **7_two_hall_alarms** (PARTIAL; flat, catch-limited, gate-failed-cap): Win is 0.31 at the start and 0.38 at the end, flat from about 7.5M. Caught is 0.53 and alarm_trips 0.42 in the last 1M. The gate fails on win (0.38 against 0.50).
- **8_full** (PARTIAL; catch-limited, improving, no-gate, quiet-ground): Win moves from 0.40 to 0.45 over 25M steps, with caught falling from 0.53 to 0.48 and alarm_trips from 0.45 to 0.34. Hold: 28.20 hold_steps over 0.86 holds is about 32.68 steps per hold. In the last tenth the thief sends 4.11 messages and the hacker 0.19; the communicator sends 52.12 against ep_len 72.98 (about 0.71 of steps), down from about 0.93 two tenths earlier. TRIP is 0.00 and communicator drops are 1.54.

**Evaluation:** Baseline is 0.76 win, eval_rand_511533_no_alarms 0.77, and the rest are 0.06 to 0.41: eval_no_alarms 0.41, eval_one_alarm_avoidable 0.35, eval_two_alarms_avoidable 0.06 (timeout 0.22, mean_hold_length 120.06, steps_to_win 179.34). mean_trip_count is 0.00 on 7 maps and 0.002 on one. The thief sends 0.96 to 12.55 messages per episode and the drop rate is 0.01 to 0.04, higher than seeds 1 and 3.

Videos (decoded frame by frame; whole episodes only):

| Stage | Videos | Episodes | Win | Caught | Timeout | Painting stolen | Mean steps holding the painting's alarm | Timeouts with that alarm still held at the end | Timeouts with the thief already out |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1_steal_and_return | 9 | 18 | 1 | 0 | 17 | 14 | 55 of 209 | 3 of 17 | 0 of 17 |
| 2_hold | 3 | 15 | 13 | 0 | 2 | 15 | 18 of 88 | 1 of 2 | 1 of 2 |
| 3_hold_clean | 4 | 24 | 24 | 0 | 0 | 24 | 29 of 76 | none | none |
| 4_guard_still | 8 | 33 | 5 | 20 | 8 | 20 | 66 of 96 | 5 of 8 | 3 of 8 |
| 5_guard_slow | 4 | 12 | 1 | 5 | 6 | 7 | 98 of 145 | 5 of 6 | 3 of 6 |
| 6_one_hall_alarm | 4 | 21 | 6 | 13 | 2 | 10 | 27 of 79 | 1 of 2 | 1 of 2 |
| 7_two_hall_alarms | 4 | 24 | 9 | 14 | 1 | 15 | 31 of 71 | 1 of 1 | 0 of 1 |
| 8_full | 8 | 47 | 24 | 17 | 6 | 36 | 27 of 76 | 0 of 6 | 2 of 6 |


#### curriculum/final/heist_mappo/seed5

*Purpose:* Main MAPPO run (centralised critic, seed 5) trained through the 8-stage final curriculum for 150M steps, to test whether the team learns to steal, hold the alarm, avoid the guard and get both agents out.

**What happened:** Seed 5 is the cleanest run through stage 3 (the only seed to pass the stage 1 gate) and reaches 0.36 to 0.38 win with the guard in stages 7 and early 8. Then in the full environment the policy collapses at about 7 to 13M steps: win goes to 0.00, the hacker holds for about 105 of 134 steps, and the final checkpoint wins 0.00 to 0.002 on all 8 evaluation maps.

| Stage | Steps (M) | Gate | Win | Caught | Timeout | Steal | Alarm trips | Hold steps | Episode steps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1_steal_and_return | 27.4 | passed | 0.80 | 0.00 | 0.20 | 0.96 | 2.84 | 15.0 | 103.6 |
| 2_hold | 10.0 | not passed | 0.95 | 0.00 | 0.05 | 0.99 | 1.07 | 12.5 | 71.2 |
| 3_hold_clean | 10.2 | passed | 0.96 | 0.00 | 0.04 | 1.00 | 0.21 | 35.6 | 86.4 |
| 4_guard_still | 25.0 | not passed | 0.39 | 0.58 | 0.04 | 0.64 | 0.12 | 29.7 | 68.4 |
| 5_guard_slow | 15.0 | not passed | 0.48 | 0.49 | 0.03 | 0.71 | 0.07 | 29.2 | 68.4 |
| 6_one_hall_alarm | 15.0 | not passed | 0.43 | 0.50 | 0.08 | 0.64 | 0.21 | 33.4 | 78.1 |
| 7_two_hall_alarms | 15.0 | not passed | 0.36 | 0.54 | 0.10 | 0.59 | 0.37 | 30.6 | 77.2 |
| 8_full | 32.4 | none | 0.00 | 0.53 | 0.47 | 0.54 | 0.18 | 105.1 | 134.3 |

Win, caught, timeout and steal are shares of episodes over the stage's last 1M steps.

- **1_steal_and_return** (LEARNED; steals-never-exits, improving, gate-passed): Win is 0.00 for about 10M steps (steal 0.73 to 0.96, hold_steps 126 to 172), then climbs through 0.14 at 13.7 to 16.4M to 0.76 in the last tenth as hold_steps falls from 106.63 to 16.77. The gate (win 0.80) passes at 27.38M. alarm_trips is still 2.84 per episode in the last 1M because there is no penalty.
- **2_hold** (LEARNED; improving, gate-failed-cap): Win starts at 0.83 (kept from stage 1) and rises to 0.95, with alarm_trips falling from 2.20 to 1.07. The gate misses only on alarm_trips (1.07 against 0.30). Ground-agent messages fall to about 1.1 (thief) and 0.30 (hacker) per episode.
- **3_hold_clean** (LEARNED; flat, gate-passed): Win stays 0.94 to 0.97 while alarm_trips falls from 0.72 to 0.21. The gate (win 0.96, alarm_trips 0.20) passes at 10.21M, early. hold_steps rises from 18.55 to 44.38 in the middle of the stage and back to 35.57, with ep_len up from 74.53 to 86.38.
- **4_guard_still** (PARTIAL; shock-recovered, collapse-recovered, catch-limited, gate-failed-cap): Guard added; win falls from 0.96 to 0.04 and is 0.00 from 2.5M to 10M, with timeout 0.28 to 0.48 and hold_steps 70 to 87. It recovers from 12.5M (0.04) to 0.39 in the last 1M with caught 0.58 (0.82 to 0.84 at the worst, 12.5 to 17.5M). The thief sends 51.12 messages per episode at 7.5 to 10M, then falls to 4.04 by the end.
- **5_guard_slow** (PARTIAL; improving, catch-limited, gate-failed-cap): Win starts at 0.31 and rises steadily to 0.48 in the last 1M, with timeout about 0.03 and caught falling from 0.65 to 0.49. The gate misses narrowly on win (0.49 against 0.50) and clearly on caught (0.48 against 0.25).
- **6_one_hall_alarm** (PARTIAL; improving, catch-limited, gate-failed-cap): Win starts at 0.32 and rises to 0.43 in the last 1M, with caught 0.50 and alarm_trips 0.21. hold_steps falls from 50.32 to 33.45. The gate (win 0.50) is not met.
- **7_two_hall_alarms** (PARTIAL; flat, catch-limited, gate-failed-cap): Win is 0.31 at the start and 0.36 at the end, mostly flat, with caught 0.55 and alarm_trips 0.37. The gate (win 0.50) fails at the cap, and the stage gives the lowest win of the seeds that finish it.
- **8_full** (FAILED; collapse, hold-until-timeout, catch-limited, no-gate, chatty-communicator): Win starts at 0.38 and holds for about 6M steps, then falls to 0.27 (6.5 to 9.7M), 0.02 (9.7 to 13M) and 0.00 for the last 19M steps. As it falls, timeout rises from 0.10 to 0.48 and hold_steps from 34.51 to 108.18 (about 134.06 steps per hold in the last 1M, 105.11 over 0.78 holds). In the last tenth the thief sends 28.22 messages, the hacker 0.25 and the communicator 123.28 against ep_len 135.43 (about 0.91 of steps), with 4.10 communicator drops per episode (1.38 in the first tenth). Hacker caught while holding rises from 0.08 to 0.17.

**Evaluation:** Win is 0.00 on 7 maps and 0.002 on eval_rand_511533_no_alarms; every episode ends in a catch (0.35 to 0.63) or timeout (0.37 to 0.65). mean_hold_length is 69.74 to 223.43, the hacker holds for most of the episode, and mean_trip_count is at most 0.004. The thief sends up to 46.02 messages on eval_one_alarm_avoidable and the communicator drop rate is 0.04 to 0.15.

Videos (decoded frame by frame; whole episodes only):

| Stage | Videos | Episodes | Win | Caught | Timeout | Painting stolen | Mean steps holding the painting's alarm | Timeouts with that alarm still held at the end | Timeouts with the thief already out |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1_steal_and_return | 9 | 22 | 7 | 0 | 15 | 18 | 64 of 166 | 6 of 15 | 2 of 15 |
| 2_hold | 3 | 18 | 17 | 0 | 1 | 18 | 11 of 75 | 0 of 1 | 0 of 1 |
| 3_hold_clean | 3 | 18 | 18 | 0 | 0 | 18 | 30 of 77 | none | none |
| 4_guard_still | 8 | 42 | 8 | 27 | 7 | 22 | 55 of 84 | 6 of 7 | 0 of 7 |
| 5_guard_slow | 4 | 22 | 12 | 9 | 1 | 19 | 38 of 78 | 0 of 1 | 0 of 1 |
| 6_one_hall_alarm | 4 | 16 | 8 | 7 | 1 | 10 | 34 of 94 | 1 of 1 | 0 of 1 |
| 7_two_hall_alarms | 4 | 22 | 7 | 12 | 3 | 13 | 29 of 84 | 1 of 3 | 0 of 3 |
| 8_full | 10 | 42 | 7 | 24 | 11 | 20 | 62 of 99 | 9 of 11 | 3 of 11 |


### 5.2 IPPO: MAPPO without the central critic (5 seeds)

Across the seeds:

| Stage | Gates passed | Mean steps (M) | Win at the end: mean (lowest to highest seed) |
| --- | --- | --- | --- |
| 1_steal_and_return | 1 of 5 | 29.8 | 0.18 (0.00 to 0.80) |
| 2_hold | 0 of 5 | 10.0 | 0.29 (0.00 to 0.94) |
| 3_hold_clean | 1 of 5 | 14.1 | 0.61 (0.00 to 0.93) |
| 4_guard_still | 2 of 5 | 21.9 | 0.25 (0.00 to 0.60) |
| 5_guard_slow | 0 of 5 | 15.0 | 0.23 (0.00 to 0.56) |
| 6_one_hall_alarm | 0 of 5 | 15.0 | 0.25 (0.00 to 0.49) |
| 7_two_hall_alarms | 0 of 5 | 15.0 | 0.30 (0.08 to 0.44) |
| 8_full | no gate | 29.2 | 0.39 (0.28 to 0.52) |

Findings across these seeds:

Batch final_ippo: 5 IPPO seeds (independent critics), final 8-stage curriculum, 150M steps each.

- IPPO is weak and slow overall. Last-1M win in 8_full: seed1 0.28, seed2 0.52, seed3 0.49, seed4 0.30, seed5 0.38 (mean 0.39, computed). On the 7 non-baseline eval maps the per-seed mean win is 0.28, 0.37, 0.31, 0.17, 0.24 (mean 0.28, computed). Baseline map eval wins: 0.61, 0.85, 0.97, 0.73, 0.73.
- Gates almost never pass. Only seed2 stage 4 (win 0.60), seed3 stage 4 (win 0.60), seed5 stage 1 (win 0.80) and seed5 stage 3 (win 0.935) pass. Every seed fails the stage 5, 6 and 7 gates, so every run ends up spending the whole step cap on those stages.
- Seeds differ mostly in how early they learn to exit. Seed1 and seed4 never win in stage 1 (steal 0.91 and 0.94, timeout 1.00); seed2 and seed3 get wins late in stage 2 or at the end of stage 1; seed5 wins at 0.80 in stage 1 and 0.93 to 0.94 in stages 2 and 3. Seed1 has win 0.00 through stage 6 (it first wins in stage 7).
- Bottlenecks per seed. Seed1: stage 1 (steals, never exits) and then stages 4 to 6, where it is caught in 0.95 to 0.98 of episodes. Seed2: stage 1 and 2 (win 0.00 then 0.08), then plateau about 0.5 from stage 5 on, catch-limited (caught 0.34 to 0.42). Seed3: stage 1 and 2, plateau 0.45 to 0.56 from stage 4 on (caught 0.31 to 0.43). Seed4: stage 4 and 5, wins collapse to 0.003 and 0.00 with the hacker holding about 0.75 of the episode. Seed5: stage 4, win 0.93 to 0.04 at the shock, 0.00 from 2.5 to 15M, last 1M 0.058; stage 5 is 0.073.
- Guard transition shock (stage 3 to stage 4): last-1M win goes seed1 0.001 to 0.000, seed2 0.793 to 0.600 (start 0.233), seed3 0.838 to 0.603 (start 0.157), seed4 0.468 to 0.003 (start 0.088), seed5 0.934 to 0.058 (start 0.044). Seeds 2 and 3 recover within the stage, seeds 4 and 5 do not. This is the main separation between good and bad seeds; seed5 had the best pre-guard policy and lost the most.
- Hold-until-timeout pattern shows up whenever the guard is on and the thief stops stealing: seed1 stage 5 (hold_steps 102.19 of ep_len 149.98, steal 0.005), seed4 stage 4/5 (88.03 of 115.43, then 104.00 of 138.98), seed5 stage 4 (158.87 of 179.78 at its worst) and stage 5 (85.49 of 121.95). Seed4 also showed it at stage 2 (hold_steps up to 178 of 205). Stage 5 sets the steal reward to 0 and the catch to -1.5; steal in the last 1M of stage 5 is 0.005, 0.649, 0.709, 0.180, 0.549 for seeds 1 to 5, so seeds 1 and 4 effectively stop stealing.
- Evaluation: all seeds are poor on maps with unavoidable-looking alarm geometry. eval_two_alarms_avoidable wins are 0.00, 0.06, 0.05, 0.01, 0.09 (seeds 1 to 5); eval_one_alarm_avoidable_large 0.42, 0.19, 0.27, 0.08, 0.04. The best maps are the random no-alarm map (0.68, 0.84, 0.58, 0.55, 0.72) and baseline.
- Possible data oddity: seed3 eval_no_alarms win is 0.32 while the random no-alarm map is 0.58, and seed4 eval_no_alarms is 0.03 vs 0.55; the hand-made 12x12 no-alarm map is harder than the random ones for most seeds (0.11, 0.63, 0.32, 0.03, 0.26), though training never uses fixed maps. Not a logging bug, just generalisation to that layout.
- Stage totals add to 150M for each seed because the stage 8 length is the remainder: seed1 24.9M, seed2 33.5M, seed3 32.1M, seed4 25.0M, seed5 30.5M. Seed5's stage 1 and 3 ended early on gates, giving later stages more steps, but seed5 stage 3 also had the shortest stage at 10.4M.

Extra questions

1. Hold length. 8_full last 1M, hold_steps / holds: seed1 55.15/1.02 = 53.91 steps per hold; seed2 14.74/1.03 = 14.27; seed3 25.03/0.86 = 29.21; seed4 23.70/0.89 = 26.71; seed5 31.03/0.86 = 36.21 (ratios computed from the digest numbers). Evaluation mean_hold_length on baseline: seed1 40.92, seed2 7.88, seed3 10.97, seed4 13.91, seed5 12.72. On the 7 other maps it ranges seed1 36.50 to 183.36, seed2 7.44 to 44.23, seed3 18.91 to 171.09, seed4 23.27 to 92.07, seed5 18.80 to 76.98. The longest holds (100 or more) are on eval_one_alarm_avoidable_large (121.62, 128.16, 92.07, 76.98 for seeds 1, 3, 4, 5) and eval_two_alarms_avoidable (183.36, 171.09 for seeds 1, 3) with timeouts of 0.58 and 0.42, which is the hold-until-timeout pattern rather than a hold sized to the crossing. Seed2 is the one seed with short holds everywhere (7 to 15 steps) and the best win rate; short, bounded holds fit the research question 1 behaviour best, but none of the IPPO seeds shows hold length adapting to zone size (seed2 7.44 on the large-zone map vs 9.52 on eval_no_alarms).

2. Communication. At the end of 8_full (last tenth) the communicator sends comm_sent / ep_len = 98.54/99.68 = 0.99 (seed1), 58.93/59.65 = 0.99 (seed2), 64.17/65.52 = 0.98 (seed3), 79.14/81.27 = 0.97 (seed4), 73.11/79.70 = 0.92 (seed5): it transmits almost every step in every seed and never learns to stay silent (this was already 0.93 or more of ep_len in stage 1 with 186 to 190 messages per episode). In seeds 1 to 4 the content is mostly GO_EXIT (for example seed1 c_exit_T 43.56 + c_exit_H 37.82 of 98.54; seed2 26.97+16.04 of 58.93; seed3 18.37+26.53 of 64.17; seed4 15.73+20.50 of 79.14); seed5 spreads over all types. Ground agents send little at the end: thief_sent / hacker_sent per episode in the last tenth are 12.23/0.82 (seed1), 2.78/0.04 (seed2), 3.73/0.17 (seed3), 5.67/0.82 (seed4), 8.04/0.23 (seed5); hacker is nearly silent in all seeds (quiet-ground holds for the hacker in every seed and for the thief in seeds 2 and 3). Drops: in stage 1 the first tenth has comm_drop 56.99, 42.81, 52.22, 52.29, 58.04 per episode (seeds 1 to 5) and thief_drop 26.60 (seed1) because both sides talk constantly; by the end of 8_full comm_drop is 6.51, 1.46, 1.42, 2.49, 4.22 and the thief's drops are about half to a third of what it sends (e.g. seed1 6.11 of 12.23, seed2 1.42 of 2.78). Drops fall mostly because the ground agents learn to send less, not because the communicator sends less. Evaluation communicator_drop_rate is 0.00 to 0.10 (highest for seed5, 0.02 to 0.10).

3. Decoys. No. TRIP is used heavily early (stage 1, no guard, so the action is useless: last 1M TRIP 3.97, 13.47, 3.22, 12.34, 0.51 for seeds 1 to 5) and decays to about zero by 8_full (last 1M 0.01, 0.00, 0.00, 0.00, 0.00). Evaluation mean_trip_count is at most 0.01 (seed1 on eval_one_alarm_avoidable 0.01). No seed shows a TRIP-with-wins pattern; the only mid-training TRIP spikes with wins are in guard-free stages 2 and 3 (seed3 stage 3 about 0.08 to 0.68, seed4 stage 3 up to 2.07) where it cannot help, and seed1 stage 6 (TRIP 1.03 per episode with win 0.00 and caught 0.95) which looks like noise.

4. Bottleneck stage per seed. Seed1: stage 1 (win 0.00 through stage 6, first non-zero at stage 7 with 0.08). Seed2: stage 2 (win 0.08), then the plateau about 0.5 in stages 5 to 8 with caught 0.34 to 0.42; gate fail at stages 5, 6, 7 (stage 5 fails on caught 0.34 vs 0.25). Seed3: stage 1 (0.09) and 2 (0.43), then plateau 0.44 to 0.56; stage 5 fails on caught (0.40 vs 0.25). Seed4: stage 1 and 2 (win 0.00), and stage 4 and 5 (collapse to 0.003 and 0.00 with hold-until-timeout). Seed5: stage 4 (0.058) and 5 (0.073). Seeds that learn to exit in stage 1 (seed5) lose it at the guard; seeds that learn late (2 and 3) are the ones that are robust to the guard, which may mean a policy that learned while the guard was trained into it from random behaviour was more robust than one tuned on a no-guard task for a long time.

#### curriculum/final/heist_ippo/seed1

*Purpose:* Final-curriculum run of IPPO (PPO with an independent per-agent critic, seed 1), the independent-critic comparison point for the project's main MAPPO runs.

**What happened:** The team learns to steal early but does not get both agents out until stage 7: wins are 0.00 for stages 1 to 6 (all stage gates failed) and reach only 0.28 in the full environment. The communicator transmits on almost every step the whole run and the hacker never uses TRIP at the end.

| Stage | Steps (M) | Gate | Win | Caught | Timeout | Steal | Alarm trips | Hold steps | Episode steps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1_steal_and_return | 30.0 | not passed | 0.00 | 0.00 | 1.00 | 0.91 | 6.51 | 7.4 | 206.9 |
| 2_hold | 10.0 | not passed | 0.00 | 0.00 | 1.00 | 0.96 | 1.25 | 24.1 | 205.5 |
| 3_hold_clean | 15.0 | not passed | 0.00 | 0.00 | 1.00 | 0.96 | 0.15 | 40.2 | 205.2 |
| 4_guard_still | 25.0 | not passed | 0.00 | 0.98 | 0.02 | 0.77 | 0.12 | 27.6 | 55.7 |
| 5_guard_slow | 15.0 | not passed | 0.00 | 0.44 | 0.56 | 0.01 | 0.01 | 102.2 | 150.0 |
| 6_one_hall_alarm | 15.0 | not passed | 0.00 | 0.95 | 0.05 | 0.33 | 0.11 | 35.8 | 106.8 |
| 7_two_hall_alarms | 15.0 | not passed | 0.08 | 0.82 | 0.10 | 0.47 | 0.21 | 28.1 | 92.2 |
| 8_full | 24.9 | none | 0.28 | 0.56 | 0.16 | 0.52 | 0.21 | 55.1 | 99.8 |

Win, caught, timeout and steal are shares of episodes over the stage's last 1M steps.

- **1_steal_and_return** (FAILED; steals-never-exits, alarm-sloppy, TRIP-noise, gate-failed-cap, chatty-communicator): Steal share climbs from 0.00 (0 to 3M) to 0.92 (last 1M 0.91) but win stays 0.00 and every episode times out (ep_len about 205). The thief trips alarms heavily (1.08 per episode at the start, peak 25.98 at 6 to 9M, 6.51 in the last 1M) and the hacker TRIPs 3.97 times per episode at the end although there is no guard. Entropy stays high (6.02 to 5.51) and the communicator sends 190.57 messages per episode at the end (about 0.92 of ep_len).
- **2_hold** (FAILED; steals-never-exits, alarm-sloppy, TRIP-noise, flat, gate-failed-cap): Alarm penalty of -0.125 makes alarm_trips drop from 3.19 to 1.25 per episode (gate wants 0.30 or less) and TRIP from 8.08 to 2.70, but win is 0.00 all stage and timeout 1.00. Steal is 0.96 at the end. Hold_steps grows from 6.12 to 24.12 with about 1.23 holds per episode, so the hacker holds once but the pair still never exits.
- **3_hold_clean** (FAILED; steals-never-exits, hold-until-timeout, flat, gate-failed-cap): Alarm trips fall from 0.60 to 0.14 (below the 0.20 gate) with steal 0.97, but win is 0.00 (0.001 in the last 1M) and timeout 1.00. The hacker holds about once per episode for 40.19 steps in the last 1M (61.04 at the start), yet nothing converts the steal into an exit within 205 steps.
- **4_guard_still** (FAILED; catch-limited, shock-recovered, flat, gate-failed-cap): Guard on: the first tenth is 0.975 caught with ep_len 36.97, and win stays 0.00 for the whole stage (last 1M caught 0.98, timeout 0.02). Steal rises from 0.41 to 0.77, so the agents still take the painting and are then caught; the hacker is caught in 0.72 of episodes and the thief in 0.29 in the last tenth, and 0.63 of episodes are caught while the guard is searching. Episodes are now 55.67 steps long.
- **5_guard_slow** (FAILED; never-steals, hold-until-timeout, flat, gate-failed-cap): With steal reward 0 and catch -1.5, steal collapses from 0.41 to 0.005 and TRIP from 0.15 to 0.004. Caught 0.44 and timeout 0.56 in the last 1M, and hold_steps is 102.19 of an ep_len of 149.98 with 0.79 holds, so the hacker sits in one long hold while the thief does not steal. Hacker caught while holding is 0.16.
- **6_one_hall_alarm** (FAILED; catch-limited, TRIP-noise, improving, gate-failed-cap): Win is 0.00 (0.001 last 1M) and caught climbs from 0.51 to 0.95 as timeout falls from 0.49 to 0.05. Steal recovers from 0.003 to 0.33 and TRIP rises to 1.03 per episode in the last 1M with no wins, which looks like noise rather than a decoy. Ep_len shrinks from 146.33 to 106.80.
- **7_two_hall_alarms** (WEAK; catch-limited, improving, gate-failed-cap): Win appears for the first time, from 0.00 to 0.08 (last 1M 0.083), while caught falls from 0.96 to 0.82 and steal rises from 0.27 to 0.47. TRIP falls from 0.80 to 0.38. Gate (win 0.50) is far away at the cap.
- **8_full** (WEAK; catch-limited, improving, no-gate, chatty-communicator): Win rises steadily from 0.10 to 0.28 (last 1M 0.279) and caught falls from 0.81 to 0.56, but timeout rises from 0.09 to 0.25 around 10 to 12.5M before settling at 0.16. TRIP falls to 0.01. Hold_steps is 55.15 per episode with 1.02 holds in the last 1M, about 54 steps per hold, and entropy falls from 4.11 to 2.32.

**Evaluation:** Baseline map wins 0.61 but the 7 other maps average 0.28 (computed): best are the random no-alarm map 0.68 and one-alarm random map 0.47, worst are eval_two_alarms_avoidable 0.00 (timeout 0.58) and eval_rand_232090_two_alarms 0.05. Mean hold length is 36.50 to 183.36 steps on the 7 maps (40.92 on baseline), so the hacker holds very long on alarm maps; trips by the hacker are almost zero (mean_trip_count at most 0.01). Communicator sends 75.35 to 219.08 messages per episode with drop rate 0.01 to 0.03.

Videos (decoded frame by frame; whole episodes only):

| Stage | Videos | Episodes | Win | Caught | Timeout | Painting stolen | Mean steps holding the painting's alarm | Timeouts with that alarm still held at the end | Timeouts with the thief already out |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1_steal_and_return | 9 | 17 | 0 | 0 | 17 | 15 | 31 of 204 | 3 of 17 | 0 of 17 |
| 2_hold | 3 | 5 | 0 | 0 | 5 | 5 | 24 of 227 | 0 of 5 | 1 of 5 |
| 3_hold_clean | 4 | 7 | 0 | 0 | 7 | 7 | 54 of 220 | 1 of 7 | 1 of 7 |
| 4_guard_still | 8 | 67 | 0 | 62 | 5 | 49 | 25 of 53 | 3 of 5 | 0 of 5 |
| 5_guard_slow | 4 | 12 | 0 | 9 | 3 | 1 | 71 of 108 | 3 of 3 | 0 of 3 |
| 6_one_hall_alarm | 4 | 20 | 0 | 19 | 1 | 0 | 15 of 81 | 0 of 1 | 0 of 1 |
| 7_two_hall_alarms | 4 | 24 | 4 | 19 | 1 | 10 | 14 of 70 | 0 of 1 | 0 of 1 |
| 8_full | 8 | 32 | 6 | 20 | 6 | 14 | 35 of 109 | 1 of 6 | 0 of 6 |


#### curriculum/final/heist_ippo/seed2

*Purpose:* Final-curriculum run of IPPO (PPO with an independent per-agent critic, seed 2), the independent-critic comparison point for the project's main MAPPO runs.

**What happened:** Slow to learn to exit (win 0.00 through stage 1), then learns fast in stages 2 and 3 (win 0.79), passes only the stage 4 gate, and plateaus near 0.5 wins from stage 5 on, limited by catches (about 0.40). Best of the five seeds on the 7 random and hand-made evaluation maps (mean 0.37, computed).

| Stage | Steps (M) | Gate | Win | Caught | Timeout | Steal | Alarm trips | Hold steps | Episode steps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1_steal_and_return | 30.0 | not passed | 0.00 | 0.00 | 1.00 | 0.95 | 7.53 | 24.1 | 205.8 |
| 2_hold | 10.0 | not passed | 0.08 | 0.00 | 0.92 | 0.95 | 0.46 | 70.9 | 198.6 |
| 3_hold_clean | 15.0 | not passed | 0.79 | 0.00 | 0.21 | 0.87 | 0.17 | 30.3 | 97.4 |
| 4_guard_still | 16.5 | passed | 0.60 | 0.31 | 0.09 | 0.72 | 0.05 | 32.4 | 69.7 |
| 5_guard_slow | 15.0 | not passed | 0.52 | 0.34 | 0.13 | 0.65 | 0.09 | 14.2 | 71.6 |
| 6_one_hall_alarm | 15.0 | not passed | 0.49 | 0.39 | 0.11 | 0.62 | 0.34 | 19.2 | 68.2 |
| 7_two_hall_alarms | 15.0 | not passed | 0.42 | 0.42 | 0.16 | 0.55 | 0.36 | 29.3 | 76.1 |
| 8_full | 33.5 | none | 0.52 | 0.40 | 0.08 | 0.65 | 0.45 | 14.7 | 56.9 |

Win, caught, timeout and steal are shares of episodes over the stage's last 1M steps.

- **1_steal_and_return** (FAILED; steals-never-exits, alarm-sloppy, TRIP-noise, gate-failed-cap, chatty-communicator): Steal rises from 0.27 to 0.95 but win stays 0.00 with timeout 1.00 and ep_len about 205 for all 30M steps. Alarm trips are 5.15 at the start, 14.27 at 6 to 9M and 7.53 in the last 1M, and TRIP climbs to 13.47 per episode with no guard, so it is flailing. Communicator sends 188.45 messages per episode at the end and the hacker sends 68.58 (drop 43.46).
- **2_hold** (WEAK; hold-until-timeout, improving, gate-failed-cap): Alarm penalty on: alarm_trips falls from 2.01 to 0.46 (gate 0.30). Hold_steps jumps to 168 to 178 of a 205-step episode from 1 to 7M (win 0.00, one hold per episode), then falls to 70.89 and win appears late: 0.01 at 8 to 9M and 0.08 in the last 1M (timeout 0.92). TRIP falls from 6.78 to 0.09 and rises again to 1.63 at the end.
- **3_hold_clean** (PARTIAL; improving, gate-failed-cap): Win climbs steadily from 0.15 to 0.78 (last 1M 0.793) and timeout falls from 0.85 to 0.22, just short of the 0.90 gate, with alarm trips about 0.17 (within the 0.20 limit). Ep_len drops from 190.72 to 97.45 and hold_steps from 89.46 to 30.27. Messages fall sharply: thief_sent 56.79 to 5.19 and comm_sent 167.39 to 99.77.
- **4_guard_still** (PARTIAL; shock-recovered, improving, gate-passed): Guard on: win falls from 0.79 to 0.23 in the first tenth, with caught 0.71. It then rises every tenth to 0.60 (gate 0.60 passed after 16.5M of 25M steps), caught falls to 0.31 and timeout stays at 0.09. Steal 0.72 and hold_steps 32.45.
- **5_guard_slow** (PARTIAL; flat, catch-limited, gate-failed-cap): Win starts at 0.47 (from 0.60) and stays between 0.47 and 0.57 (last 1M 0.524), meeting the win gate but not the catch limit (caught 0.34 vs 0.25). Steal is 0.65 even with steal reward 0 and the hacker does not TRIP (0.00). Hold_steps 14.24 per episode; ground messages are almost zero (thief_sent 1.85).
- **6_one_hall_alarm** (PARTIAL; improving, catch-limited, gate-failed-cap): Win rises from 0.35 to 0.49 (last 1M 0.491, gate 0.50 missed narrowly), caught falls from 0.49 to 0.39, timeout from 0.17 to 0.11. Alarm trips about 0.30 per episode and TRIP 0.00. Steal rises from 0.47 to 0.61.
- **7_two_hall_alarms** (PARTIAL; flat, catch-limited, gate-failed-cap): Win stays 0.38 to 0.42 (last 1M 0.423), caught 0.42, timeout 0.16 (gate needs 0.15 or less and win 0.50). Alarm trips fall from 0.50 to 0.35 per episode. Hold_steps 29.26 with about 1.20 holds.
- **8_full** (PARTIAL; improving, catch-limited, no-gate, chatty-communicator): Win rises from 0.41 to 0.51 (last 1M 0.518) over 33.5M steps, timeout falls from 0.17 to 0.08, caught stays 0.40. Hold_steps falls from 23.33 to 14.74 per episode (about 14 steps per hold), ep_len from 75.54 to 56.86, and TRIP is 0.00. Alarm trips stay near 0.43 to 0.47. Thief sends 2.78 messages per episode and the hacker 0.09 in the last tenth, while the communicator sends 58.93.

**Evaluation:** Best of the batch: baseline 0.85, random no-alarm map 0.84, eval_no_alarms 0.63, one-alarm random map 0.57, but alarm maps are poor (eval_one_alarm_avoidable 0.14, eval_two_alarms_avoidable 0.06 with caught 0.85, and 1.31 alarm trips). Mean hold length is short, 7.44 to 15.02 steps, except 44.23 on eval_two_alarms_avoidable. Communicator sends 34.05 to 130.07 messages per episode with drop rate at most 0.06.

Videos (decoded frame by frame; whole episodes only):

| Stage | Videos | Episodes | Win | Caught | Timeout | Painting stolen | Mean steps holding the painting's alarm | Timeouts with that alarm still held at the end | Timeouts with the thief already out |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1_steal_and_return | 9 | 19 | 0 | 0 | 19 | 18 | 80 of 197 | 6 of 19 | 0 of 19 |
| 2_hold | 3 | 7 | 0 | 0 | 7 | 7 | 110 of 195 | 3 of 7 | 1 of 7 |
| 3_hold_clean | 4 | 14 | 10 | 0 | 4 | 14 | 42 of 120 | 0 of 4 | 1 of 4 |
| 4_guard_still | 5 | 28 | 7 | 16 | 5 | 13 | 29 of 78 | 0 of 5 | 0 of 5 |
| 5_guard_slow | 4 | 35 | 19 | 14 | 2 | 27 | 19 of 50 | 0 of 2 | 0 of 2 |
| 6_one_hall_alarm | 4 | 25 | 12 | 10 | 3 | 16 | 17 of 69 | 0 of 3 | 0 of 3 |
| 7_two_hall_alarms | 4 | 26 | 13 | 11 | 2 | 14 | 22 of 59 | 1 of 2 | 0 of 2 |
| 8_full | 11 | 80 | 31 | 41 | 8 | 44 | 13 of 59 | 2 of 8 | 0 of 8 |


#### curriculum/final/heist_ippo/seed3

*Purpose:* Final-curriculum run of IPPO (PPO with an independent per-agent critic, seed 3), the independent-critic comparison point for the project's main MAPPO runs.

**What happened:** Wins appear at the very end of stage 1 and reach 0.84 in stage 3 (no gate passed there), then the guard stages cap wins near 0.45 to 0.56; only stage 4 passes its gate. Full environment ends at 0.49 with catches 0.41. Strong on the baseline map (0.97 in eval) but weak on the hand-made alarm maps.

| Stage | Steps (M) | Gate | Win | Caught | Timeout | Steal | Alarm trips | Hold steps | Episode steps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1_steal_and_return | 30.0 | not passed | 0.09 | 0.00 | 0.91 | 0.96 | 6.41 | 11.5 | 197.5 |
| 2_hold | 10.0 | not passed | 0.43 | 0.00 | 0.57 | 0.94 | 1.78 | 32.7 | 149.8 |
| 3_hold_clean | 15.0 | not passed | 0.84 | 0.00 | 0.16 | 0.93 | 0.39 | 28.5 | 93.9 |
| 4_guard_still | 17.9 | passed | 0.60 | 0.31 | 0.09 | 0.71 | 0.08 | 25.6 | 69.4 |
| 5_guard_slow | 15.0 | not passed | 0.56 | 0.40 | 0.04 | 0.71 | 0.06 | 25.0 | 64.2 |
| 6_one_hall_alarm | 15.0 | not passed | 0.45 | 0.43 | 0.12 | 0.60 | 0.16 | 40.1 | 80.6 |
| 7_two_hall_alarms | 15.0 | not passed | 0.44 | 0.41 | 0.15 | 0.58 | 0.20 | 38.1 | 79.6 |
| 8_full | 32.1 | none | 0.49 | 0.41 | 0.10 | 0.62 | 0.29 | 25.0 | 63.6 |

Win, caught, timeout and steal are shares of episodes over the stage's last 1M steps.

- **1_steal_and_return** (WEAK; steals-never-exits, alarm-sloppy, TRIP-noise, improving, gate-failed-cap): Steal rises from 0.005 to 0.95 by 12M but win is 0.00 until 24M, then 0.002 and 0.056 and 0.094 in the last 1M (gate 0.80 missed). Alarm trips peak at 19.24 (12 to 15M) and fall to 6.41, TRIP peaks at 9.62 and ends at 3.22. Hold_steps goes from 114.24 (3 to 6M) to 11.53.
- **2_hold** (PARTIAL; improving, hold-until-timeout, gate-failed-cap): Win rises from 0.09 to 0.43 and timeout falls from 0.91 to 0.57. Alarm trips fall from 3.49 to about 1.1 (4 to 5M) but climb again to 1.78, far above the 0.30 gate. Hold_steps peaks at 93.25 (4 to 5M) and ends at 32.75; TRIP falls from 3.18 to 1.34.
- **3_hold_clean** (LEARNED; improving, gate-failed-cap): Win climbs from 0.44 to 0.84 (last 1M 0.838) and timeout falls from 0.56 to 0.16, but it misses the 0.90 win gate and the 0.20 trip limit (alarm_trips 0.39 in last 1M, 1.02 at start). Ep_len falls from 148.19 to 93.86 and TRIP falls to 0.08. The communicator sends fewer messages (146.53 to 93.54) and the thief drops from 21.68 to 4.11 per episode.
- **4_guard_still** (PARTIAL; shock-recovered, improving, gate-passed): Guard on: win falls from 0.84 to 0.16 and caught rises to 0.82; it dips further to 0.14 at 3.6 to 5.4M with timeout 0.20 before recovering. Win rises to 0.59 (last 1M 0.603), caught 0.31, timeout 0.09, so the gate passes at 17.85M of 25M steps. TRIP is about 0.00.
- **5_guard_slow** (PARTIAL; flat, catch-limited, gate-failed-cap): Win starts at 0.46 and ends at 0.54 (last 1M 0.557), caught 0.40 (gate 0.25 missed), timeout 0.05 (fine). Steal is 0.71 although the steal reward is 0; thief caught 0.20 and hacker caught 0.22 in the last tenth. Ground messages are low (thief_sent 3.36 at the end).
- **6_one_hall_alarm** (PARTIAL; flat, gate-failed-cap): Win 0.37 at the start with a dip to 0.33 (4.5 to 6M) and 0.44 at the end (last 1M 0.446, gate 0.50 missed); caught 0.54 to 0.43, timeout 0.09 to 0.13. Hold_steps 37.50 to 40.43 and holds 1.24 to 1.51, so the hacker holds more than once per episode, and alarm trips fall from 0.29 to 0.16.
- **7_two_hall_alarms** (PARTIAL; flat, gate-failed-cap): Win is 0.35 to 0.43 (last 1M 0.443), caught 0.47 to 0.42, timeout 0.18 to 0.15 (gate 0.15, win 0.50 not met). Alarm trips about 0.21 to 0.30. Hold_steps 38.10 with 1.08 holds in the last 1M.
- **8_full** (PARTIAL; improving, no-gate, chatty-communicator): Win rises slowly from 0.43 to 0.49 (last 1M 0.494), caught 0.44 to 0.40, timeout 0.13 to 0.10. Hold_steps 29.71 to 26.91 (25.03 last 1M) with 0.86 holds, ep_len 76.19 to 65.52. TRIP is 0.00 and ground agents send under 4 messages per episode while the communicator sends 64.17.

**Evaluation:** Highest baseline of the batch (0.97, caught 0.03) and strong results only on baseline and the random maps (no alarms 0.58, one alarm 0.56); eval_no_alarms is only 0.32 and eval_two_alarms_avoidable 0.05 (timeout 0.42, mean hold length 171.09). Mean hold length is 18.91 to 171.09 on the 7 maps (10.97 baseline), longest on alarm maps with timeouts. Communicator sends 39.47 to 171.33 messages per episode with drop rate 0.01 to 0.03; mean over the 7 non-baseline maps is 0.31 (computed).

Videos (decoded frame by frame; whole episodes only):

| Stage | Videos | Episodes | Win | Caught | Timeout | Painting stolen | Mean steps holding the painting's alarm | Timeouts with that alarm still held at the end | Timeouts with the thief already out |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1_steal_and_return | 9 | 18 | 0 | 0 | 18 | 15 | 59 of 201 | 7 of 18 | 0 of 18 |
| 2_hold | 3 | 7 | 2 | 0 | 5 | 7 | 91 of 178 | 2 of 5 | 1 of 5 |
| 3_hold_clean | 4 | 13 | 8 | 0 | 5 | 12 | 31 of 130 | 0 of 5 | 0 of 5 |
| 4_guard_still | 5 | 38 | 13 | 24 | 1 | 21 | 30 of 54 | 1 of 1 | 1 of 1 |
| 5_guard_slow | 4 | 31 | 20 | 9 | 2 | 23 | 19 of 61 | 0 of 2 | 0 of 2 |
| 6_one_hall_alarm | 4 | 20 | 11 | 7 | 2 | 14 | 21 of 78 | 0 of 2 | 1 of 2 |
| 7_two_hall_alarms | 4 | 25 | 10 | 13 | 2 | 16 | 12 of 71 | 0 of 2 | 0 of 2 |
| 8_full | 10 | 79 | 40 | 32 | 7 | 52 | 16 of 57 | 2 of 7 | 0 of 7 |


#### curriculum/final/heist_ippo/seed4

*Purpose:* Final-curriculum run of IPPO (PPO with an independent per-agent critic, seed 4), the independent-critic comparison point for the project's main MAPPO runs.

**What happened:** The worst IPPO seed. Wins are 0.00 in stages 1 and 2, reach 0.47 in stage 3, then collapse to 0.00 when the guard arrives (stages 4 and 5, the hacker sits in long holds), and recover only slowly to 0.30 in the full environment.

| Stage | Steps (M) | Gate | Win | Caught | Timeout | Steal | Alarm trips | Hold steps | Episode steps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1_steal_and_return | 30.0 | not passed | 0.00 | 0.00 | 1.00 | 0.94 | 14.47 | 35.3 | 206.2 |
| 2_hold | 10.0 | not passed | 0.00 | 0.00 | 1.00 | 0.96 | 0.39 | 139.4 | 204.3 |
| 3_hold_clean | 15.0 | not passed | 0.47 | 0.00 | 0.53 | 0.94 | 0.18 | 37.5 | 143.6 |
| 4_guard_still | 25.0 | not passed | 0.00 | 0.60 | 0.40 | 0.64 | 0.02 | 88.0 | 115.4 |
| 5_guard_slow | 15.0 | not passed | 0.00 | 0.49 | 0.51 | 0.18 | 0.01 | 104.0 | 139.0 |
| 6_one_hall_alarm | 15.0 | not passed | 0.11 | 0.66 | 0.23 | 0.46 | 0.16 | 32.7 | 96.6 |
| 7_two_hall_alarms | 15.0 | not passed | 0.22 | 0.65 | 0.13 | 0.46 | 0.29 | 31.6 | 82.3 |
| 8_full | 25.0 | none | 0.30 | 0.55 | 0.14 | 0.55 | 0.34 | 23.7 | 81.7 |

Win, caught, timeout and steal are shares of episodes over the stage's last 1M steps.

- **1_steal_and_return** (FAILED; steals-never-exits, alarm-sloppy, TRIP-noise, gate-failed-cap, chatty-communicator): Steal rises from 0.001 to 0.94 but win is 0.00 and timeout 1.00 throughout. In the last 1M the thief sets off 14.47 alarms per episode, the hacker TRIPs 12.34 times and starts 17.88 holds, so late in the stage trips, TRIP and holds all rise again (alarm_trips 5.30 at 18 to 21M to 14.33 at 27 to 30M). The communicator sends 186.87 messages per episode.
- **2_hold** (FAILED; hold-until-timeout, flat, gate-failed-cap): Win is 0.002 in the last 1M with timeout 1.00. After 1M steps hold_steps jumps to 163.54 and stays 164 to 178 of a 205-step episode (139.45 at the end) with about 1.1 holds, so the hacker holds nearly the whole episode. Steal is 0.96, alarm_trips fall from 2.79 to 0.39 and TRIP from 12.08 to 0.91.
- **3_hold_clean** (PARTIAL; improving, TRIP-noise, gate-failed-cap): Win climbs from 0.02 to 0.47 (last 1M 0.468), timeout 0.98 to 0.53, with alarm trips 0.17 to 0.21 (gate met). Hold_steps falls from 138.97 to 37.46 (about 1.21 holds). TRIP rises to 2.07 per episode (4.5 to 6M) and ends at 0.80 with the guard off, so these TRIPs do nothing useful.
- **4_guard_still** (FAILED; shock-recovered, collapse, hold-until-timeout, gate-failed-cap): Guard on: win drops from 0.47 to 0.09, peaks at 0.11 (5 to 7.5M) and then collapses to 0.00 from 12.5M (last 1M 0.003). Timeout rises from 0.07 to 0.54 (0.40 last 1M), ep_len from 50.29 to 131.27, and hold_steps from 21.29 to 107.19 (88.03 of ep_len 115.43 in the last 1M), so the hacker holds most of the episode. Caught falls from 0.84 to 0.46 then rises to 0.56 at the end, and the thief starts sending much more (thief_sent 24.54 in the last tenth vs 4.04 mid-stage).
- **5_guard_slow** (FAILED; never-steals, hold-until-timeout, flat, gate-failed-cap): Win is 0.00 for the whole stage. Steal falls from 0.45 to 0.18, timeout is 0.51 and caught 0.49 in the last 1M, and hold_steps is about 100 to 109 of an ep_len near 139 (103.999 in the last 1M). Thief_sent is 65.81 per episode in the last tenth with drops of 26.88 and the hacker rarely sends (7.47).
- **6_one_hall_alarm** (WEAK; catch-limited, improving, gate-failed-cap): Win rises from 0.00 to 0.13 (last 1M 0.107). Caught rises from 0.49 to 0.79 (7.5 to 9M) and falls back to 0.66; timeout falls from 0.51 to 0.23. Steal rises from 0.16 to 0.46 and hold_steps falls from 114.39 to 35.45. Thief_sent falls from 71.31 to 12.43.
- **7_two_hall_alarms** (WEAK; catch-limited, improving, gate-failed-cap): Win rises from 0.08 to 0.22 (last 1M 0.222), timeout 0.24 to 0.13, caught stays 0.64 to 0.68. Steal rises from 0.37 to 0.46. Gate (win 0.50) not met.
- **8_full** (PARTIAL; catch-limited, improving, no-gate): Win rises from 0.24 to 0.31 (last 1M 0.304) and plateaus after 10M, caught 0.63 to 0.55, timeout stays about 0.13 to 0.14. Hold_steps falls from 34.41 to 23.70 and TRIP is 0.00. Thief_sent is 5.67 and the communicator 79.14 per episode in the last tenth.

**Evaluation:** Worst seed on the 7 maps (mean 0.17, computed): eval_no_alarms 0.03 (caught 0.81), eval_two_alarms_avoidable 0.01 (caught 0.88), eval_rand_232090_two_alarms 0.06; baseline 0.73 and random no-alarm map 0.55 are the best. Mean hold length is 23.27 to 92.07 steps on the 7 maps (13.91 baseline). Hacker sends more on eval (0.46 to 2.55 messages per episode) than at the end of training, and communicator sends 51.07 to 168.43 messages per episode with drop rate 0.01 to 0.04.

Videos (decoded frame by frame; whole episodes only):

| Stage | Videos | Episodes | Win | Caught | Timeout | Painting stolen | Mean steps holding the painting's alarm | Timeouts with that alarm still held at the end | Timeouts with the thief already out |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1_steal_and_return | 9 | 18 | 0 | 0 | 18 | 14 | 60 of 210 | 4 of 18 | 1 of 18 |
| 2_hold | 3 | 6 | 0 | 0 | 6 | 5 | 167 of 216 | 5 of 6 | 2 of 6 |
| 3_hold_clean | 4 | 10 | 3 | 0 | 7 | 9 | 54 of 161 | 1 of 7 | 2 of 7 |
| 4_guard_still | 8 | 39 | 2 | 26 | 11 | 19 | 62 of 86 | 9 of 11 | 7 of 11 |
| 5_guard_slow | 4 | 11 | 0 | 5 | 6 | 2 | 120 of 143 | 6 of 6 | 0 of 6 |
| 6_one_hall_alarm | 4 | 13 | 2 | 9 | 2 | 4 | 21 of 123 | 0 of 2 | 0 of 2 |
| 7_two_hall_alarms | 4 | 17 | 4 | 9 | 4 | 7 | 20 of 98 | 0 of 4 | 0 of 4 |
| 8_full | 8 | 36 | 12 | 19 | 5 | 25 | 19 of 87 | 0 of 5 | 1 of 5 |


#### curriculum/final/heist_ippo/seed5

*Purpose:* Final-curriculum run of IPPO (PPO with an independent per-agent critic, seed 5), the independent-critic comparison point for the project's main MAPPO runs.

**What happened:** The only seed that learned early: it passes stage 1 and stage 3 gates (win 0.80, 0.93) and reaches 0.94 in stage 2, then the guard in stage 4 breaks it (win 0.04 to 0.06) and it climbs back only to 0.38 in the full environment. The guard transition is its bottleneck.

| Stage | Steps (M) | Gate | Win | Caught | Timeout | Steal | Alarm trips | Hold steps | Episode steps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1_steal_and_return | 29.1 | passed | 0.80 | 0.00 | 0.20 | 0.97 | 3.22 | 10.6 | 102.8 |
| 2_hold | 10.0 | not passed | 0.94 | 0.00 | 0.06 | 0.99 | 0.89 | 24.9 | 82.9 |
| 3_hold_clean | 10.4 | passed | 0.93 | 0.00 | 0.07 | 0.99 | 0.20 | 59.7 | 109.0 |
| 4_guard_still | 25.0 | not passed | 0.06 | 0.72 | 0.22 | 0.51 | 0.07 | 71.8 | 92.8 |
| 5_guard_slow | 15.0 | not passed | 0.07 | 0.61 | 0.32 | 0.55 | 0.06 | 85.5 | 121.9 |
| 6_one_hall_alarm | 15.0 | not passed | 0.21 | 0.69 | 0.11 | 0.51 | 0.33 | 45.9 | 84.7 |
| 7_two_hall_alarms | 15.0 | not passed | 0.31 | 0.62 | 0.07 | 0.55 | 0.45 | 30.5 | 70.4 |
| 8_full | 30.5 | none | 0.38 | 0.54 | 0.08 | 0.60 | 0.39 | 31.0 | 77.9 |

Win, caught, timeout and steal are shares of episodes over the stage's last 1M steps.

- **1_steal_and_return** (LEARNED; improving, gate-passed, alarm-sloppy): Win is 0.00 for 6M, then rises from 0.06 (8.7 to 11.6M) to 0.75 (26.1 to 29.0M; last 1M 0.800), gate passed at 29.06M of 30M steps. Steal rises from 0.12 to 0.97 and ep_len falls from 204.89 to 109.57. Alarm trips peak at 12.37 and end at 3.22; TRIP peaks at 4.97 and ends at 0.51. Messages drop sharply: thief_sent 73.54 to 3.19 and comm_sent 177.99 to 100.01.
- **2_hold** (LEARNED; improving, gate-failed-cap): Starts at win 0.84 (from 0.80) and rises to 0.94 (last 1M 0.937). Alarm trips fall from 2.60 to 0.89, which misses the 0.30 gate so the stage runs to its cap. Hold_steps 11.05 to 24.90 and ep_len 94.30 to 82.89; ground agents send about 2 messages per episode.
- **3_hold_clean** (LEARNED; flat, gate-passed): Win stays 0.90 to 0.95 (last 1M 0.934), and alarm trips fall from 0.60 to 0.20, so the gate passes at 10.43M of 15M steps. Hold_steps rises from 27.61 to 59.75 (1.07 holds), so the hacker holds longer per hold as trips shrink, and ep_len grows from 84.00 to 108.98.
- **4_guard_still** (WEAK; shock-recovered, collapse, hold-until-timeout, gate-failed-cap): Guard on: win falls from 0.93 to 0.04 at the start and is 0.00 from 2.5M to 15M. Steal collapses from 0.38 to 0.002 (12.5 to 15M), timeout rises to 0.85, and hold_steps reaches 158.87 of a 179.78-step episode. After 17.5M steal recovers to 0.48 and caught climbs to 0.67 with the thief caught in 0.56 of episodes (carrying 0.21), so the last 1M is win 0.058, caught 0.72, timeout 0.22. Ground messages swing (thief_sent 55.10 at 15 to 17.5M to 5.94 at the end).
- **5_guard_slow** (WEAK; catch-limited, timeout-limited, hold-until-timeout, improving, gate-failed-cap): Win falls from 0.04 to 0.00 (6 to 7.5M) and recovers to 0.07 (last 1M 0.073). Steal is 0.41 to 0.55, caught 0.79 to 0.61, timeout 0.17 to 0.32; hold_steps is 85.49 of an ep_len of 121.95 in the last 1M. Thief sends 9.05 to 53.76 messages per episode (peak 9 to 10.5M) then 26.39, about half of them dropped.
- **6_one_hall_alarm** (WEAK; catch-limited, improving, gate-failed-cap): Win is under 0.04 for 12M steps and then jumps to 0.10 and 0.20 over the last 3M (last 1M 0.206). Timeout falls from 0.35 to 0.11 while caught rises from 0.62 to 0.69, and hold_steps falls from 100.48 to 48.29. Steal 0.37 to 0.50 and thief_caught 0.36.
- **7_two_hall_alarms** (PARTIAL; catch-limited, improving, gate-failed-cap): Win rises from 0.16 to 0.31 (last 1M 0.310), caught 0.73 to 0.62, timeout 0.11 to 0.07 (this one gate condition is met). Alarm trips stay about 0.43 to 0.57. Around 9 to 12M the communicator sends GO_EXIT to the thief 61.07 and 64.13 times per episode, and 10.00 of the thief's 11.93 messages are dropped, while entropy dips to 1.19.
- **8_full** (PARTIAL; catch-limited, improving, no-gate): Win rises from 0.31 to 0.38 (last 1M 0.381), caught 0.60 to 0.54, timeout 0.09 to 0.08. Alarm trips stay high (0.39 to 0.47, 0.37 at the end) and TRIP is 0.00. Hold_steps about 26 to 32 per episode. The communicator sends 73.11 messages per episode in the last tenth with ep_len 79.70, the lowest share of any seed.

**Evaluation:** Baseline 0.73 and the random no-alarm map 0.72 are fine; the others are weak (eval_no_alarms 0.26, eval_one_alarm_avoidable_large 0.04, eval_one_alarm_avoidable 0.09, eval_two_alarms_avoidable 0.09 with 1.31 alarm trips), mean 0.24 on the 7 maps (computed). Mean hold length is 18.80 to 76.98 steps (12.72 baseline). Highest communicator drop rates of the five seeds (0.02 to 0.10), with the thief sending 4.81 to 12.53 messages per episode on most maps.

Videos (decoded frame by frame; whole episodes only):

| Stage | Videos | Episodes | Win | Caught | Timeout | Painting stolen | Mean steps holding the painting's alarm | Timeouts with that alarm still held at the end | Timeouts with the thief already out |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1_steal_and_return | 9 | 21 | 7 | 0 | 14 | 18 | 43 of 170 | 4 of 14 | 4 of 14 |
| 2_hold | 3 | 17 | 17 | 0 | 0 | 17 | 18 of 75 | none | none |
| 3_hold_clean | 3 | 17 | 17 | 0 | 0 | 17 | 38 of 80 | none | none |
| 4_guard_still | 8 | 29 | 0 | 17 | 12 | 3 | 100 of 119 | 12 of 12 | 1 of 12 |
| 5_guard_slow | 4 | 16 | 0 | 12 | 4 | 6 | 85 of 105 | 4 of 4 | 1 of 4 |
| 6_one_hall_alarm | 4 | 17 | 1 | 13 | 3 | 5 | 43 of 100 | 2 of 3 | 0 of 3 |
| 7_two_hall_alarms | 4 | 21 | 2 | 18 | 1 | 8 | 27 of 89 | 0 of 1 | 0 of 1 |
| 8_full | 10 | 73 | 22 | 48 | 3 | 37 | 18 of 58 | 0 of 3 | 0 of 3 |


### 5.3 MAA2C (3 seeds)

Across the seeds:

| Stage | Gates passed | Mean steps (M) | Win at the end: mean (lowest to highest seed) |
| --- | --- | --- | --- |
| 1_steal_and_return | 0 of 3 | 30.0 | 0.00 (0.00 to 0.00) |
| 2_hold | 0 of 3 | 10.0 | 0.00 (0.00 to 0.00) |
| 3_hold_clean | 0 of 3 | 15.0 | 0.00 (0.00 to 0.00) |
| 4_guard_still | 0 of 3 | 25.0 | 0.00 (0.00 to 0.00) |
| 5_guard_slow | 0 of 3 | 15.0 | 0.00 (0.00 to 0.00) |
| 6_one_hall_alarm | 0 of 3 | 15.0 | 0.00 (0.00 to 0.00) |
| 7_two_hall_alarms | 0 of 3 | 15.0 | 0.00 (0.00 to 0.00) |
| 8_full | no gate | 25.0 | 0.00 (0.00 to 0.00) |

Findings across these seeds:


- All three seeds have win = 0.00 in every stage (all 8 stages) and on all 8 evaluation maps. No gate ever passed (gate.json passed=false for stages 1 to 7, null for stage 8). MAA2C learned nothing that scores a win.
- The failure starts in stage 1, which has no guard, no hall alarms and no alarm penalty. Steal reaches 0.86 (seed 1), 0.44 (seed 2) and 0.90 (seed 3) by the end of stage 1, yet timeout stays 1.00. The team takes the painting but never gets both agents out. This looks like a stage 1 or environment/exit-logic problem rather than a guard problem, and is worth checking against the IA2C/MAPPO batches (and for a possible bug that stops both agents using EXIT).
- A likely cause of "steals but never exits": hold_steps is 153 to 157 of ep_len about 206 in stage 1 (seeds 1 and 3), and 167 to 175 in stages 2 and 3 of all seeds, with about 1 hold per episode. The hacker holds the alarm almost to the timeout, and a holding hacker can only HACK or RELEASE, so it cannot walk to the exit.
- Q1, where each seed stops: all three stop in stage 1 (steal-only, no exit). Stages 2 and 3 are flat at steal about 0.88 to 0.93 with hold-until-timeout. From stage 4 (guard on) the behaviour changes to getting caught (caught 0.86, 0.90, 0.89 in the last 1M, gate wants 0.35 or less). Stages 6 to 8 are catch-limited: caught 0.85 to 0.93 and steal only 0.13 to 0.16 in stage 8.
- Seeds behave almost identically. Differences: seed 2 has a worse stage 1 end (steal 0.44, alarm_trips 1.46 versus 1.04 and 2.01 in the others); seed 3 has a steal collapse in stage 3 (0.39 at 6-7.5M, recovers to 0.93) and seed 1 a late dip in stage 3 (steal 0.68 in last tenth, 0.59 last 1M); seed 2 shows a shock in stage 8 (caught falls to 0.57 and timeout rises to 0.43 at 5-7.5M, then back to 0.87 and 0.13).
- Q2, hold length in 8_full (hold_steps / holds, last tenth): seed 1 62.22 / 0.78 = 80.2 steps; seed 2 72.47 / 0.78 = 93.0; seed 3 72.11 / 0.82 = 87.8. Evaluation mean_hold_length ranges over the maps: seed 1 43.06 to 124.44; seed 2 48.79 to 142.76; seed 3 41.92 to 113.97. Holds are long because the episode ends in a catch while the hacker is holding, not because the hold is timed to the thief's crossing (no wins to compare against).
- Q3, communication at the end of 8_full (last tenth): thief sends 40.86 / 44.12 / 44.32 messages per episode (seeds 1/2/3), hacker 11.65 / 9.71 / 5.96, communicator 80.92 / 90.05 / 83.60. Communicator share of steps = comm_sent / ep_len = 80.92/90.43 = 0.89, 90.05/101.14 = 0.89, 83.60/93.04 = 0.90, so the communicator transmits on almost every step (chatty-communicator). The thief sends on about 0.45 of steps (0.45, 0.44, 0.48), hacker 0.06 to 0.13. Drop rate is high: comm_drop about 22.49, 21.73, 20.80 per episode, and evaluation communicator_drop_rate 0.20 to 0.45. No sign of learned silence; the team has not learned when to stay quiet.
- Q4, TRIP: not used by the end. In 8_full TRIP is 0.001 to 0.003 per episode in all seeds (last 1M: 0.001, 0.001, 0.001); in evaluation mean_trip_count is 0.000 to 0.006. TRIP was higher only in early stage 1 (1.12 to 2.15 per episode before 9M steps) when steal was near 0, which is random flailing (TRIP-noise), and it decays as steal rises.
- Data note: the digests show an eval map list with eval_rand_* names (232090_two_alarms, 511533_no_alarms, 678681_one_alarm) plus eval_one_alarm_avoidable_large, not the 7 maps the spec names. Eval caught share is very high (0.74 to 0.98) so evaluation has no wins to compare maps with; use steal (baseline 0.40, 0.72, 0.47) as the only signal. Alarm penalty in stage 3 is -0.5 (vs the spec's -0.125 baseline) and later stages return to -0.125, which is as the brief says.

#### curriculum/final/heist_maa2c/seed1

*Purpose:* Final-curriculum run of MAA2C (A2C with a centralised critic on the true state), seed 1, trained through all 8 stages for 150M steps.

**What happened:** The run never won a single episode in any stage, including stage 1 with no guard and no alarm penalty. The team steals the painting in most episodes of stages 1 to 3 but nobody exits, then from stage 4 the guard catches the team in 0.85 to 0.93 of episodes.

| Stage | Steps (M) | Gate | Win | Caught | Timeout | Steal | Alarm trips | Hold steps | Episode steps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1_steal_and_return | 30.0 | not passed | 0.00 | 0.00 | 1.00 | 0.88 | 0.91 | 160.0 | 206.9 |
| 2_hold | 10.0 | not passed | 0.00 | 0.00 | 1.00 | 0.92 | 0.27 | 172.7 | 205.5 |
| 3_hold_clean | 15.0 | not passed | 0.00 | 0.00 | 1.00 | 0.59 | 0.17 | 135.8 | 205.3 |
| 4_guard_still | 25.0 | not passed | 0.00 | 0.86 | 0.14 | 0.36 | 0.07 | 46.2 | 65.4 |
| 5_guard_slow | 15.0 | not passed | 0.00 | 0.37 | 0.63 | 0.05 | 0.01 | 42.3 | 151.2 |
| 6_one_hall_alarm | 15.0 | not passed | 0.00 | 0.85 | 0.15 | 0.19 | 0.19 | 66.2 | 88.7 |
| 7_two_hall_alarms | 15.0 | not passed | 0.00 | 0.90 | 0.10 | 0.14 | 0.35 | 67.8 | 88.7 |
| 8_full | 25.0 | none | 0.00 | 0.94 | 0.06 | 0.14 | 0.37 | 62.0 | 90.4 |

Win, caught, timeout and steal are shares of episodes over the stage's last 1M steps.

- **1_steal_and_return** (FAILED; never-steals, steals-never-exits, hold-until-timeout, alarm-sloppy, collapse-recovered, gate-failed-cap): Early on the team never steals (steal 0.00 to 0.07 in the first 9M) and the hacker TRIPs 1.37 to 2.15 times per episode, which looks like random flailing. Steal rises to 0.79 at 12-15M, falls to 0.35 at 18-21M, and recovers to 0.86 at 27-30M. Win stays 0.00 and every episode times out (timeout 1.00): hold_steps is 153.15 of ep_len 206.07 at the end, so the hacker holds the alarm most of the episode and the team never gets both agents out. Alarm trips are still 1.04 per episode (alarm penalty is off here). Gate failed at the 30M cap.
- **2_hold** (FAILED; steals-never-exits, hold-until-timeout, flat, gate-failed-cap): Alarm penalty -0.125 turns on. Steal is already 0.91 at the start and 0.92 at the end, with alarm_trips falling from 0.71 to 0.27 (the gate wants 0.30 or less), but win is 0.00 and timeout 1.00 all stage. Hold_steps goes 162.04 to 172.70 of ep_len about 205, with about 1.0 hold per episode, so the hacker still holds until the time runs out. Gate failed on win.
- **3_hold_clean** (FAILED; steals-never-exits, hold-until-timeout, collapse, gate-failed-cap): Alarm penalty rises to -0.5. Steal stays near 0.91 for 13.5M steps, then drops to 0.68 in the last tenth (13.5-15M) and to 0.59 over the last 1M, with hold_steps falling from 174.83 to 146.60 and entropy rising from 4.29 to 4.51. Alarm trips ease from 0.23 to 0.16 (gate wants 0.20 or less), but win is 0.00 and timeout 1.00 all stage.
- **4_guard_still** (FAILED; catch-limited, never-steals, flat, gate-failed-cap): The guard turns on and the team goes from timing out with a steal to being caught: caught is 0.79 in the first tenth and 0.86 in the last 1M (gate wants 0.35 or less), with timeout 0.14. Steal drops to 0.31 to 0.36 and ep_len to about 65. The thief is caught in 0.54 and the hacker in 0.32 of episodes in the last tenth. No wins at any point.
- **5_guard_slow** (FAILED; timeout-limited, catch-limited, never-steals, gate-failed-cap): Guard patrol, higher catch and timeout penalties, and steal reward 0. Caught starts at 0.67 and settles near 0.37 while timeout climbs to 0.63, and steal falls from 0.22 to 0.05 (last 1M steal 0.06). The hacker is caught most (0.26 of episodes, 0.05 while holding) versus 0.13 for the thief. Entropy rises to 5.48. Win stays 0.00.
- **6_one_hall_alarm** (FAILED; catch-limited, gate-failed-cap): One hall alarm allowed. Caught climbs from 0.41 to 0.84 and timeout falls from 0.59 to 0.16 (last 1M caught 0.85, timeout 0.15), so the team stops timing out but is caught instead. Steal creeps from 0.03 to 0.20. Thief caught reaches 0.57. No wins.
- **7_two_hall_alarms** (FAILED; catch-limited, flat, gate-failed-cap): Two hall alarms allowed. Caught is 0.84 at the start and 0.90 at the end, timeout 0.10 (the timeout part of the gate passes, the win part never does). Steal stays at 0.13 to 0.15 and alarm_trips about 0.35. The thief is caught in about 0.70 of episodes, 0.22 of the time while the guard is searching.
- **8_full** (FAILED; catch-limited, flat, no-gate): Full environment, no gate. Nothing changes from stage 7: caught 0.90 at the start and 0.93 at the end, timeout 0.07, steal 0.14, ep_len 90.40, alarm_trips 0.37. TRIP is 0.001 per episode. Win is 0.00 for all 24.9M steps.

**Evaluation:** Win is 0.00 on all 8 maps over 500 episodes each. Caught is 0.85 to 0.98 and timeout 0.02 to 0.15; steal is 0.00 to 0.05 on most maps, with higher values only on baseline (0.40) and eval_rand_511533_no_alarms (0.28). Mean hold length is 43.06 to 124.44 steps, communicator drop rate 0.25 to 0.45, and trip count is about 0.

Videos (decoded frame by frame; whole episodes only):

| Stage | Videos | Episodes | Win | Caught | Timeout | Painting stolen | Mean steps holding the painting's alarm | Timeouts with that alarm still held at the end | Timeouts with the thief already out |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1_steal_and_return | 9 | 17 | 0 | 0 | 17 | 5 | 55 of 204 | 7 of 17 | 0 of 17 |
| 2_hold | 3 | 5 | 0 | 0 | 5 | 5 | 201 of 227 | 5 of 5 | 0 of 5 |
| 3_hold_clean | 4 | 7 | 0 | 0 | 7 | 6 | 186 of 220 | 7 of 7 | 2 of 7 |
| 4_guard_still | 8 | 58 | 0 | 49 | 9 | 20 | 46 of 63 | 9 of 9 | 5 of 9 |
| 5_guard_slow | 4 | 13 | 0 | 8 | 5 | 3 | 35 of 121 | 2 of 5 | 0 of 5 |
| 6_one_hall_alarm | 4 | 17 | 0 | 13 | 4 | 1 | 17 of 93 | 1 of 4 | 0 of 4 |
| 7_two_hall_alarms | 4 | 24 | 0 | 24 | 0 | 2 | 13 of 69 | none | none |
| 8_full | 8 | 46 | 0 | 44 | 2 | 7 | 17 of 70 | 1 of 2 | 0 of 2 |


#### curriculum/final/heist_maa2c/seed2

*Purpose:* Final-curriculum run of MAA2C (A2C with a centralised critic on the true state), seed 2, trained through all 8 stages for 150M steps.

**What happened:** The run never won in any stage, including the guard-free stage 1. The team learns to steal (0.91 in stages 2 and 3) but never gets both agents out, then the guard stages end in catches (0.87 to 0.90 of episodes by stages 4 and 7).

| Stage | Steps (M) | Gate | Win | Caught | Timeout | Steal | Alarm trips | Hold steps | Episode steps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1_steal_and_return | 30.0 | not passed | 0.00 | 0.00 | 1.00 | 0.44 | 1.66 | 82.9 | 205.8 |
| 2_hold | 10.0 | not passed | 0.00 | 0.00 | 1.00 | 0.91 | 0.42 | 167.3 | 204.0 |
| 3_hold_clean | 15.0 | not passed | 0.00 | 0.00 | 1.00 | 0.88 | 0.16 | 169.6 | 205.2 |
| 4_guard_still | 25.0 | not passed | 0.00 | 0.90 | 0.10 | 0.30 | 0.11 | 37.9 | 57.0 |
| 5_guard_slow | 15.0 | not passed | 0.00 | 0.53 | 0.47 | 0.16 | 0.03 | 41.1 | 133.1 |
| 6_one_hall_alarm | 15.0 | not passed | 0.00 | 0.87 | 0.13 | 0.18 | 0.21 | 60.9 | 94.1 |
| 7_two_hall_alarms | 15.0 | not passed | 0.00 | 0.88 | 0.12 | 0.12 | 0.32 | 68.9 | 90.7 |
| 8_full | 25.0 | none | 0.00 | 0.87 | 0.13 | 0.11 | 0.32 | 75.8 | 102.8 |

Win, caught, timeout and steal are shares of episodes over the stage's last 1M steps.

- **1_steal_and_return** (FAILED; never-steals, steals-never-exits, hold-until-timeout, alarm-sloppy, collapse-recovered, gate-failed-cap): Steal is 0.00 to 0.08 for the first 9M steps with 1.28 to 1.81 hacker TRIPs per episode (flailing). It rises to 0.78 at 12-15M, then bounces between 0.42 and 0.69 and ends at 0.44. Alarm trips peak at 4.62 per episode (21-24M) and are 1.46 at the end. Win is 0.00 and timeout 1.00 all stage, with hold_steps 111.57 of ep_len 205.73 at the end.
- **2_hold** (FAILED; steals-never-exits, hold-until-timeout, alarm-sloppy, gate-failed-cap): Alarm penalty -0.125 on. Steal goes from 0.79 to 0.91 and alarm_trips from 1.01 to 0.42 (gate wants 0.30 or less). Win is 0.00 and timeout 1.00; hold_steps is 167.32 of ep_len 204.01, so the hacker holds almost to the end of every episode.
- **3_hold_clean** (FAILED; steals-never-exits, hold-until-timeout, gate-failed-cap): Penalty -0.50. Steal dips to 0.81 at 1.5-4.5M, recovers to 0.90, and is 0.89 at the end; alarm_trips fall from 0.33 to 0.14 (the 0.20 trip part of the gate passes). Win is 0.00 and timeout 1.00; hold_steps 171.49 of ep_len 204.87 in the last tenth.
- **4_guard_still** (FAILED; catch-limited, gate-failed-cap): The guard turns on and caught is 0.80 at the start and 0.90 at the end (gate wants 0.35 or less), timeout 0.10. Steal sits at about 0.30 and ep_len falls from 71.99 to 56.78. The thief is caught more as the stage goes (0.43 to 0.60) and the hacker less (0.38 to 0.31). Win 0.00.
- **5_guard_slow** (FAILED; timeout-limited, catch-limited, never-steals, gate-failed-cap): Caught drops from 0.70 to 0.39 in the first 4.5M while timeout rises to 0.61, then caught drifts back to 0.52 and timeout down to 0.48 (last 1M caught 0.53, timeout 0.47). Steal is 0.20 at the start and 0.16 at the end. Entropy rises from 4.44 to 5.40. Hacker is caught in about 0.30 of episodes, thief about 0.23 at the end.
- **6_one_hall_alarm** (FAILED; catch-limited, gate-failed-cap): One hall alarm allowed. Caught climbs from 0.52 to 0.86 and timeout falls from 0.48 to 0.14 (last 1M caught 0.87, timeout 0.13). Steal rises from 0.09 to 0.19. Alarm_trips 0.21 in the last 1M. Win stays 0.00.
- **7_two_hall_alarms** (FAILED; catch-limited, flat, gate-failed-cap): Caught goes from 0.87 to 0.89 and timeout stays near 0.11 (gate timeout part passes). Steal is about 0.12 to 0.13 and alarm_trips about 0.34. Thief caught 0.65 to 0.68. No wins.
- **8_full** (FAILED; catch-limited, shock-recovered, no-gate): Caught is 0.92 at the start, then dips to 0.57 at 5-7.5M while timeout rises to 0.43 and steal falls to 0.05 (ep_len 135.34). It then returns: caught 0.87 and timeout 0.13 in the last 2.5M, steal 0.11. Hold_steps rises to 102.35 during the dip. Win is 0.00 throughout.

**Evaluation:** Win is 0.00 on every one of 8 maps. Caught is 0.74 to 0.94 and timeout 0.06 to 0.26, with the highest timeouts on the two one-alarm avoidable maps (0.26 each). Steal is high only on baseline (0.72); other maps 0.00 to 0.16. Mean hold length is 48.79 to 142.76 steps and communicator drop rate 0.26 to 0.42.

Videos (decoded frame by frame; whole episodes only):

| Stage | Videos | Episodes | Win | Caught | Timeout | Painting stolen | Mean steps holding the painting's alarm | Timeouts with that alarm still held at the end | Timeouts with the thief already out |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1_steal_and_return | 9 | 19 | 0 | 0 | 19 | 9 | 89 of 197 | 11 of 19 | 0 of 19 |
| 2_hold | 3 | 7 | 0 | 0 | 7 | 6 | 154 of 195 | 7 of 7 | 1 of 7 |
| 3_hold_clean | 4 | 9 | 0 | 0 | 9 | 9 | 184 of 203 | 9 of 9 | 1 of 9 |
| 4_guard_still | 8 | 61 | 0 | 56 | 5 | 17 | 29 of 50 | 4 of 5 | 1 of 5 |
| 5_guard_slow | 4 | 12 | 0 | 5 | 7 | 0 | 16 of 126 | 2 of 7 | 0 of 7 |
| 6_one_hall_alarm | 4 | 16 | 0 | 13 | 3 | 1 | 14 of 100 | 1 of 3 | 0 of 3 |
| 7_two_hall_alarms | 4 | 24 | 0 | 21 | 3 | 3 | 13 of 79 | 1 of 3 | 0 of 3 |
| 8_full | 8 | 38 | 0 | 33 | 5 | 1 | 15 of 93 | 1 of 5 | 0 of 5 |


#### curriculum/final/heist_maa2c/seed3

*Purpose:* Final-curriculum run of MAA2C (A2C with a centralised critic on the true state), seed 3, trained through all 8 stages for 150M steps.

**What happened:** The run never won, same as the other seeds. It steals in 0.90 to 0.93 of episodes without a guard but the hacker holds until the timeout, and with the guard on the team is caught in 0.65 to 0.92 of episodes.

| Stage | Steps (M) | Gate | Win | Caught | Timeout | Steal | Alarm trips | Hold steps | Episode steps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1_steal_and_return | 30.0 | not passed | 0.00 | 0.00 | 1.00 | 0.90 | 2.01 | 156.6 | 206.2 |
| 2_hold | 10.0 | not passed | 0.00 | 0.00 | 1.00 | 0.92 | 0.45 | 167.1 | 204.7 |
| 3_hold_clean | 15.0 | not passed | 0.00 | 0.00 | 1.00 | 0.93 | 0.13 | 175.0 | 205.2 |
| 4_guard_still | 25.0 | not passed | 0.00 | 0.90 | 0.10 | 0.34 | 0.06 | 41.4 | 60.9 |
| 5_guard_slow | 15.0 | not passed | 0.00 | 0.67 | 0.33 | 0.08 | 0.01 | 82.9 | 112.8 |
| 6_one_hall_alarm | 15.0 | not passed | 0.00 | 0.79 | 0.21 | 0.18 | 0.17 | 71.5 | 102.0 |
| 7_two_hall_alarms | 15.0 | not passed | 0.00 | 0.93 | 0.07 | 0.14 | 0.35 | 60.7 | 82.0 |
| 8_full | 25.0 | none | 0.00 | 0.92 | 0.08 | 0.16 | 0.35 | 71.2 | 91.8 |

Win, caught, timeout and steal are shares of episodes over the stage's last 1M steps.

- **1_steal_and_return** (FAILED; never-steals, steals-never-exits, hold-until-timeout, alarm-sloppy, improving, gate-failed-cap): Steal is 0.01 to 0.03 for the first 6M, then climbs to 0.70 at 9-12M, dips to 0.54 at 18-21M and ends at 0.90. TRIP is 1.12 to 1.15 per episode early and 0.09 at the end. Alarm trips are 2.01 per episode at the end (penalty off). Win is 0.00 and timeout 1.00; hold_steps 156.56 of ep_len 205.54, with 2.83 holds per episode.
- **2_hold** (FAILED; steals-never-exits, hold-until-timeout, gate-failed-cap): Penalty -0.125. Steal is 0.87 to 0.94 throughout and alarm_trips fall from 1.05 to 0.45 (gate wants 0.30 or less). Win 0.00, timeout 1.00, hold_steps 167.13 of ep_len 204.65.
- **3_hold_clean** (FAILED; steals-never-exits, hold-until-timeout, collapse-recovered, gate-failed-cap): Penalty -0.50. Steal holds near 0.92 for 4.5M, falls to 0.56 at 4.5-6M and 0.39 at 6-7.5M (alarm_trips spike to 0.51 in the first of those), and recovers to 0.93 by the end. Final alarm_trips 0.13 (that part of the gate passes). Win 0.00, timeout 1.00 throughout.
- **4_guard_still** (FAILED; catch-limited, gate-failed-cap): Guard on. Caught goes from 0.78 to 0.89 and timeout from 0.22 to 0.11 (gate wants caught 0.35 or less). Steal is about 0.33 and ep_len falls from 78.53 to 61.50. Thief caught 0.42 to 0.59, hacker 0.36 to 0.31. Win 0.00.
- **5_guard_slow** (FAILED; catch-limited, timeout-limited, never-steals, gate-failed-cap): Caught is 0.82 at the start and settles near 0.65 while timeout is about 0.35; steal falls from 0.21 to 0.08. The hacker is the one caught (0.47 to 0.51 of episodes, with 0.15 while holding) versus about 0.16 for the thief. Hold_steps rises to about 83 per episode. Win 0.00.
- **6_one_hall_alarm** (FAILED; catch-limited, gate-failed-cap): One hall alarm allowed. Caught goes from 0.58 to 0.79 and timeout from 0.42 to 0.21 (last 1M). Steal about 0.04 to 0.18. Thief caught reaches 0.54. Win 0.00.
- **7_two_hall_alarms** (FAILED; catch-limited, flat, gate-failed-cap): Caught goes from 0.82 to 0.92, timeout from 0.18 to 0.08. Steal about 0.13 to 0.14, alarm_trips about 0.34. Thief caught 0.73 at the end. No wins.
- **8_full** (FAILED; catch-limited, flat, no-gate): Full environment, no gate. Flat from start to end: caught 0.91 then 0.90 (peak 0.94), timeout about 0.08, steal 0.13 to 0.15, ep_len about 91. TRIP is 0.00 to 0.001 per episode. Win 0.00 for 24.97M steps.

**Evaluation:** Win is 0.00 on all 8 maps. Caught is 0.82 to 0.97 and timeout 0.03 to 0.18, the lowest timeouts of the three seeds on most maps. Steal is 0.47 on baseline and eval_rand_511533_no_alarms, 0.00 to 0.02 on the others. Mean hold length is 41.92 to 113.97 steps and communicator drop rate 0.20 to 0.33.

Videos (decoded frame by frame; whole episodes only):

| Stage | Videos | Episodes | Win | Caught | Timeout | Painting stolen | Mean steps holding the painting's alarm | Timeouts with that alarm still held at the end | Timeouts with the thief already out |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1_steal_and_return | 9 | 18 | 0 | 0 | 18 | 10 | 98 of 201 | 11 of 18 | 0 of 18 |
| 2_hold | 3 | 6 | 0 | 0 | 6 | 5 | 167 of 211 | 5 of 6 | 1 of 6 |
| 3_hold_clean | 4 | 8 | 0 | 0 | 8 | 5 | 160 of 203 | 7 of 8 | 0 of 8 |
| 4_guard_still | 8 | 75 | 0 | 69 | 6 | 20 | 29 of 49 | 6 of 6 | 2 of 6 |
| 5_guard_slow | 4 | 15 | 0 | 11 | 4 | 0 | 69 of 97 | 4 of 4 | 0 of 4 |
| 6_one_hall_alarm | 4 | 15 | 0 | 12 | 3 | 0 | 32 of 106 | 0 of 3 | 0 of 3 |
| 7_two_hall_alarms | 4 | 21 | 0 | 20 | 1 | 5 | 21 of 82 | 0 of 1 | 0 of 1 |
| 8_full | 8 | 38 | 0 | 34 | 4 | 7 | 24 of 91 | 2 of 4 | 1 of 4 |


### 5.4 IA2C (3 seeds)

Across the seeds:

| Stage | Gates passed | Mean steps (M) | Win at the end: mean (lowest to highest seed) |
| --- | --- | --- | --- |
| 1_steal_and_return | 0 of 3 | 30.0 | 0.00 (0.00 to 0.00) |
| 2_hold | 0 of 3 | 10.0 | 0.00 (0.00 to 0.00) |
| 3_hold_clean | 0 of 3 | 15.0 | 0.00 (0.00 to 0.00) |
| 4_guard_still | 0 of 3 | 25.0 | 0.00 (0.00 to 0.00) |
| 5_guard_slow | 0 of 3 | 15.0 | 0.00 (0.00 to 0.00) |
| 6_one_hall_alarm | 0 of 3 | 15.0 | 0.00 (0.00 to 0.00) |
| 7_two_hall_alarms | 0 of 3 | 15.0 | 0.00 (0.00 to 0.00) |
| 8_full | no gate | 25.0 | 0.00 (0.00 to 0.00) |

Findings across these seeds:


- All three seeds finish with win 0.00 in every stage and in evaluation (only 2 wins in 500 episodes on two maps, seed 1). No stage gate passed in any seed; every stage ran to its step cap. IA2C never solved even stage 1 (no guard, no alarm penalty): the best last-1M win is 0.001 (seed 2).
- The failure starts in stage 1 and is the same in all seeds: the team learns to steal (steal 0.83 seed 1, 0.65 seed 2, 0.84 peak seed 3) but nobody exits, so timeout is 1.00. In stages 2 and 3 steal is 0.94 / 0.56 to 0.94 / 0.90 at the end, with hold_steps about 175 / 100 to 173 / 164 of 205 per episode. The hacker starts one hold and keeps it nearly all episode, and a holding hacker cannot move or exit. This looks like the main blocker: the hacker never releases and walks to the exit.
- Stage 1 is unstable for seeds 2 and 3: seed 2 steal peaks at 0.82 (9-12M) then falls to 0.17, seed 3 peaks at 0.84 (18-24M) and ends at 0.13 (last 1M 0.03). Alarm trips reach 12 to 21 per episode with no penalty.
- The guard shock (stage 4) turns almost every episode into a catch: caught 0.78 / 0.72 / 0.78 at the start and 0.90 / 0.91 / 0.90 at the end for seeds 1, 2, 3. Steal falls from about 0.94 to 0.3 or less. Stages 5 and 6 are mixed catch and timeout (caught 0.59 to 0.77, timeout 0.23 to 0.41 at their ends) with steal 0.13 to 0.18.
- Stage 7 is where all seeds lose stealing altogether: the hacker begins to TRIP (up to 0.89, 1.12 and 1.29 per episode), caught goes to 0.96 to 0.99, ep_len falls to about 30 to 60 and steal goes to 0.00 to 0.05. Seeds 2 and 3 never recover; seed 1 gets back to steal 0.15 in stage 8 (seed 2 and 3 stay at 0.000).
- The TRIP use in 7 and 8 is TRIP-noise, not a decoy strategy: it comes with zero wins, caught above 0.95, and the hacker is the one caught most (0.53 to 0.80 of episodes in stage 7, 0.46 to 0.73 in stage 8).
- Seed 1 differs from seeds 2 and 3 in stage 8 and evaluation: it keeps long holds (62 steps per hold) and steals on baseline (eval steal 0.72) while seeds 2 and 3 have short holds (2 to 3 steps) and eval steal 0.00.
- Possible data note: seed 1 train steal in stage 8 is 0.145 but eval steal on baseline is 0.716, and eval_no_alarms steal is only 0.04. Eval maps differ from the random training mix, so not necessarily a bug. Stage 7 and 8 of seeds 2, 3 have steal exactly 0.000 in every tenth, which looks like a fully dropped behaviour, not a slow decay.
- Gate means in the stage gate.json (win 0.0, or 0.0009 for seed 2 stage 1) match the digest tables. Stage 8 totals about 25M steps each so the runs sum to about 150M.

**Extra questions**

1. Where each seed stops making progress
   - Seed 1: no progress on win anywhere. Best behaviour is stage 3 (steal 0.94, nobody exits, timeout 1.00: steals-never-exits with hold-until-timeout). After the guard (stage 4) it is catch-limited (0.90 caught). Stage 7 collapses into TRIP and catches (caught 0.96), stage 8 caught 0.98.
   - Seed 2: stops in stage 1 (steals but never exits, win 0.001 last 1M). Stage 3 is the best (steal 0.94, timeout 1.00). After the guard it gets caught (0.91 stage 4, 0.59 plus 0.41 timeout stage 5), stage 6 collapses in the last 3M steps into TRIP and caught 0.95, stages 7 and 8 never steal (caught 0.98).
   - Seed 3: stops in stage 1 (steal peaks at 0.84 then falls to 0.13; no wins). Stage 3 steal 0.90, timeout 1.00. Guard stages: caught 0.90 (stage 4), 0.72 caught and 0.28 timeout (stage 5), 0.77 caught (stage 6). Stages 7 and 8: never steals, caught 0.97 and 0.95.
2. Hold length (hold_steps / holds, 8_full last tenth, last 1M in brackets) and evaluation mean_hold_length
   - Seed 1: 58.65 / 0.93 = 63.1 steps per hold (56.94 / 0.91 = 62.5). Eval mean hold length 43.96 to 109.48 across maps, 47.51 on baseline.
   - Seed 2: 8.62 / 3.46 = 2.5 steps per hold (8.85 / 3.60 = 2.5). Eval 2.29 to 3.11.
   - Seed 3: 8.84 / 4.25 = 2.1 steps per hold (10.19 / 4.38 = 2.3). Eval 1.82 to 2.30.
   - Seeds 2 and 3 hold for a couple of steps only, but they never steal, so this does not show the thief being given time to cross the zone. Seed 1's holds are long (62 steps) and are tied to timeouts earlier (stage 3 hold_steps 178 of 205). No seed shows a hold length tuned to the crossing time.
3. Communication (stage 8, last tenth, per episode; comm_sent / ep_len in brackets)
   - Seed 1: thief 37.28, hacker 4.08, communicator 70.53 (70.53 / 78.68 = 0.90).
   - Seed 2: thief 44.00, hacker 24.25, communicator 71.54 (71.54 / 79.24 = 0.90).
   - Seed 3: thief 48.88, hacker 28.44, communicator 73.47 (73.47 / 79.78 = 0.92).
   - The communicator transmits on about 0.90 of steps in every seed, so it is chatty-communicator. In stages 1 to 3 it is even closer to ep_len (about 185 of 205, 0.90 to 0.94). Ground agents are not quiet either: thief sends 37 to 49 messages per episode in stage 8 (seed 1's hacker is the exception with 4.08), and the drop counts are large (communicator drops 17.2, 28.6, 33.9 per episode). No sign of learned silence.
4. TRIP use at the end
   - Yes, in all seeds, but it is TRIP-noise: stage 8 last 1M is 0.52 (seed 1), 0.50 (seed 2), 0.42 (seed 3) per episode, and eval mean_trip_count is 0.01 to 1.02 (seed 1), 0.29 to 0.90 (seed 2), 0.03 to 0.73 (seed 3). It comes with win 0.00 and caught 0.95 to 0.98, so there is no decoy benefit. In stages 1 to 6 TRIP is high only early on (about 1.3 per episode at the start of stage 1) and falls to near 0.00 once steals appear.

#### curriculum/final/heist_ia2c/seed1

*Purpose:* Final-run IA2C baseline (each agent's critic sees only its own history), seed 1, trained through the 8-stage curriculum for 150M steps.

**What happened:** The team never wins in any stage (win 0.00 or 0.002 everywhere). It learns to steal in stages 1 to 3 (steal about 0.94) but the hacker holds for about 175 of 205 steps and nobody exits, so every episode times out. Once the guard is on, almost every episode ends in a catch, and by stages 7 and 8 the team stops stealing and uses TRIP.

| Stage | Steps (M) | Gate | Win | Caught | Timeout | Steal | Alarm trips | Hold steps | Episode steps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1_steal_and_return | 30.0 | not passed | 0.00 | 0.00 | 1.00 | 0.86 | 25.05 | 85.5 | 206.6 |
| 2_hold | 10.0 | not passed | 0.00 | 0.00 | 1.00 | 0.94 | 0.39 | 174.1 | 205.5 |
| 3_hold_clean | 15.0 | not passed | 0.00 | 0.00 | 1.00 | 0.94 | 0.12 | 177.9 | 205.3 |
| 4_guard_still | 25.0 | not passed | 0.00 | 0.91 | 0.09 | 0.30 | 0.10 | 35.7 | 52.4 |
| 5_guard_slow | 15.0 | not passed | 0.00 | 0.66 | 0.34 | 0.16 | 0.01 | 70.0 | 105.0 |
| 6_one_hall_alarm | 15.0 | not passed | 0.00 | 0.73 | 0.27 | 0.19 | 0.10 | 80.7 | 99.9 |
| 7_two_hall_alarms | 15.0 | not passed | 0.00 | 0.95 | 0.05 | 0.05 | 0.32 | 27.4 | 54.8 |
| 8_full | 24.9 | none | 0.00 | 0.98 | 0.02 | 0.15 | 0.21 | 56.9 | 77.0 |

Win, caught, timeout and steal are shares of episodes over the stage's last 1M steps.

- **1_steal_and_return** (FAILED; steals-never-exits, hold-until-timeout, alarm-sloppy, gate-failed-cap): No guard and no alarm penalty. Steal stays at 0.00 for the first 15M steps, then jumps to 0.72 at 18-21M and ends at 0.83 (last 1M: 0.86). Win stays 0.00 and timeout 1.00 throughout, so the team takes the painting but never gets both agents out. Alarm trips climb to 20.84 per episode (nothing penalises them yet) and hold_steps is 93 of 205 in the last tenth; the gate (win >= 0.8) failed at the 30M cap.
- **2_hold** (FAILED; steals-never-exits, hold-until-timeout, alarm-sloppy, improving, gate-failed-cap): The alarm penalty (-0.125) cuts alarm trips from 6.40 in the first 1M steps to 0.40 at the end (gate wanted <= 0.3) and steal stays high (0.88 to 0.94). The hacker now starts about one hold per episode and keeps it for 146 to 174 steps of 205, so nobody exits and win stays 0.00 with timeout 1.00. TRIP falls from 0.88 to 0.01.
- **3_hold_clean** (FAILED; steals-never-exits, hold-until-timeout, flat, gate-failed-cap): Alarm penalty -0.5. Alarm trips fall from 0.29 to 0.12 (inside the gate's 0.2), but win stays 0.00 and timeout 1.00. Steal is 0.88 to 0.94 and hold_steps 173 to 178 of about 205, with 0.98 holds per episode: the hacker holds almost the whole episode and never releases to leave.
- **4_guard_still** (FAILED; catch-limited, flat, gate-failed-cap): The guard shock turns every episode into a loss: caught 0.78, timeout 0.22 at the start, and caught 0.90 at the end (last 1M: 0.91), win 0.00. Steal drops from 0.94 to 0.34 at the start and ends near 0.30, episodes shorten from 205 to 72 and then 54 steps. Both agents are caught (thief 0.61, hacker 0.31 in the last tenth), and the thief carrying the painting is caught in 0.22.
- **5_guard_slow** (FAILED; catch-limited, timeout-limited, gate-failed-cap): With catch -1.5, timeout -2 and no steal reward, steal falls from 0.21 to 0.06 by 4.5M and recovers only to 0.16. Caught goes 0.82 to 0.56 and back to 0.67, timeout 0.18 to 0.44 and back to 0.33, win 0.00. The hacker is caught in 0.45 of episodes in the last tenth, 0.11 of them while holding.
- **6_one_hall_alarm** (FAILED; catch-limited, flat, gate-failed-cap): One hall alarm allowed. Caught 0.65 to 0.71 and timeout 0.35 to 0.29, steal 0.16 to 0.18, win 0.00. Nothing changes much from the previous stage; alarm trips stay near 0.10 per episode and TRIP at 0.00.
- **7_two_hall_alarms** (FAILED; collapse, catch-limited, TRIP-noise, gate-failed-cap): Starts like stage 6 (caught 0.72, steal 0.11, TRIP 0.00) and then, around 4.5 to 6M steps, the hacker starts to TRIP (0.34 per episode, then 0.89 at 6-7.5M). Caught rises to 0.98 and ep_len drops from 96 to about 33, steal falls to 0.00 to 0.04. The hacker is caught in 0.58 of episodes and the guard is searching in 0.61 of the catches; TRIP never comes with any win.
- **8_full** (FAILED; catch-limited, TRIP-noise, no-gate): Caught 0.95 at the start and 0.98 at the end, win 0.00. Steal creeps from 0.05 to 0.15 and hold_steps from 33 to 59 per episode, while TRIP stays about 0.4 to 0.6 per episode and ep_len grows from 59 to 79. The thief is caught in 0.56 and the hacker in 0.46 of episodes in the last tenth.

**Evaluation:** Win rate is 0.00 on all eight maps except 0.002 on eval_no_alarms and eval_rand_511533_no_alarms (one win each in 500 episodes). Caught is 0.84 to 1.00 and steal is high only on baseline (0.72) and eval_rand_511533_no_alarms (0.52). Mean hold length is long: 47.51 on baseline and 43.96 to 109.48 elsewhere, so the hacker still holds for tens of steps, not just the few steps the thief needs.

Videos (decoded frame by frame; whole episodes only):

| Stage | Videos | Episodes | Win | Caught | Timeout | Painting stolen | Mean steps holding the painting's alarm | Timeouts with that alarm still held at the end | Timeouts with the thief already out |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1_steal_and_return | 9 | 17 | 0 | 0 | 17 | 5 | 54 of 204 | 6 of 17 | 0 of 17 |
| 2_hold | 3 | 5 | 0 | 0 | 5 | 5 | 200 of 227 | 5 of 5 | 0 of 5 |
| 3_hold_clean | 4 | 7 | 0 | 0 | 7 | 7 | 198 of 220 | 7 of 7 | 0 of 7 |
| 4_guard_still | 8 | 67 | 0 | 58 | 9 | 16 | 36 of 55 | 8 of 9 | 1 of 9 |
| 5_guard_slow | 4 | 21 | 0 | 16 | 5 | 0 | 35 of 80 | 3 of 5 | 0 of 5 |
| 6_one_hall_alarm | 4 | 15 | 0 | 10 | 5 | 2 | 35 of 103 | 2 of 5 | 0 of 5 |
| 7_two_hall_alarms | 4 | 41 | 0 | 39 | 2 | 0 | 0 of 43 | 0 of 2 | 0 of 2 |
| 8_full | 8 | 64 | 0 | 64 | 0 | 3 | 8 of 56 | none | none |


#### curriculum/final/heist_ia2c/seed2

*Purpose:* Final-run IA2C baseline (each agent's critic sees only its own history), seed 2, trained through the 8-stage curriculum for 150M steps.

**What happened:** No win in any stage (the best win value anywhere is 0.001 in stage 1). The team learns to steal in stages 1 to 3 but the hacker holds nearly the whole episode so nobody exits; with the guard on it is caught almost always. From the end of stage 6 the team stops stealing at all (steal 0.00) and the hacker uses TRIP about 0.5 times per episode.

| Stage | Steps (M) | Gate | Win | Caught | Timeout | Steal | Alarm trips | Hold steps | Episode steps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1_steal_and_return | 30.0 | not passed | 0.00 | 0.00 | 1.00 | 0.79 | 12.18 | 84.4 | 205.7 |
| 2_hold | 10.0 | not passed | 0.00 | 0.00 | 1.00 | 0.56 | 0.82 | 100.2 | 204.0 |
| 3_hold_clean | 15.0 | not passed | 0.00 | 0.00 | 1.00 | 0.94 | 0.08 | 173.5 | 205.2 |
| 4_guard_still | 25.0 | not passed | 0.00 | 0.91 | 0.09 | 0.33 | 0.06 | 35.9 | 57.0 |
| 5_guard_slow | 15.0 | not passed | 0.00 | 0.59 | 0.41 | 0.13 | 0.01 | 56.7 | 126.1 |
| 6_one_hall_alarm | 15.0 | not passed | 0.00 | 0.95 | 0.05 | 0.00 | 0.11 | 2.6 | 58.6 |
| 7_two_hall_alarms | 15.0 | not passed | 0.00 | 0.97 | 0.03 | 0.00 | 0.06 | 1.9 | 62.6 |
| 8_full | 25.0 | none | 0.00 | 0.98 | 0.02 | 0.00 | 0.05 | 8.9 | 80.5 |

Win, caught, timeout and steal are shares of episodes over the stage's last 1M steps.

- **1_steal_and_return** (FAILED; steals-never-exits, alarm-sloppy, collapse-recovered, gate-failed-cap): No guard, no alarm penalty. Steal rises from 0.01 to 0.82 by 9-12M, collapses to 0.17 at 15-21M, then recovers to 0.65 in the last tenth (last 1M: 0.79). Win is 0.00 (0.001 in the last 1M) and timeout 1.00 all the way. Alarm trips reach 12.18 per episode in the last 1M and hold_steps is 84 of 206.
- **2_hold** (FAILED; steals-never-exits, hold-until-timeout, alarm-sloppy, declining, gate-failed-cap): Alarm penalty -0.125. Alarm trips fall from 3.66 to about 0.5 by 6M and steal stays 0.89 to 0.93, with hold_steps 150 to 170 of 205. At 7-9M the policy slips: steal drops to 0.31, alarm trips rise to 1.24 and the last 1M ends at steal 0.56 and trips 0.82 (gate wanted <= 0.3). Win stays 0.00, timeout 1.00.
- **3_hold_clean** (FAILED; steals-never-exits, hold-until-timeout, improving, gate-failed-cap): Alarm penalty -0.5. Steal dips to 0.72 and 0.69 at 1.5-3M and 4.5-6M and ends at 0.94 (last 1M 0.94). Alarm trips fall from 0.29 to 0.08, within the gate, but the hacker holds 173 of 205 steps and win stays 0.00 and timeout 1.00.
- **4_guard_still** (FAILED; catch-limited, declining, gate-failed-cap): Guard on. Caught goes from 0.72 to 0.91 and timeout from 0.28 to 0.09; win 0.00. Steal falls from 0.94 at the end of stage 3 to 0.35 at the start of stage 4 and ends at 0.33. Thief catches grow from 0.37 to 0.60 of episodes, hacker catches stay about 0.31 to 0.36. Episodes shrink from 84 to 57 steps.
- **5_guard_slow** (FAILED; timeout-limited, catch-limited, gate-failed-cap): Caught 0.72 at the start, timeout 0.28; the mix flips to about half and half (0.49 caught, 0.51 timeout at 1.5-3M) and finishes at caught 0.59, timeout 0.41. Steal falls from 0.22 to 0.10 and ends at 0.13 (last 1M 0.13). Hacker sends grow from 2.48 to 23.97 messages per episode.
- **6_one_hall_alarm** (FAILED; collapse, TRIP-noise, catch-limited, gate-failed-cap): For 12M steps caught rises slowly from 0.55 to 0.76 and steal sits at 0.10 to 0.13. In the last 3M steps the hacker starts to TRIP (0.02 to 0.75 per episode); caught jumps to 0.95, steal falls to 0.01, hold_steps to 6.7 and ep_len from 105 to 62. The hacker is caught in 0.64 of episodes in the last tenth, mostly with the guard searching (0.49).
- **7_two_hall_alarms** (FAILED; never-steals, catch-limited, TRIP-noise, flat, gate-failed-cap): Starts at caught 0.98 and steal 0.00 and stays there (caught 0.96 to 0.99, steal 0.000 in every tenth). TRIP is 1.12 per episode at the start and 0.57 at the end, hold_steps only 0.87 to 3.44. Hacker is caught in about 0.75 of episodes. Hacker sends rise from 13.69 to 23.12 messages per episode.
- **8_full** (FAILED; never-steals, catch-limited, TRIP-noise, no-gate): Same dead end: caught 0.97 to 0.98, steal 0.000, win 0.00 for all 25M steps. TRIP stays 0.46 to 0.56 per episode, holds rise from 1.74 to 3.46 but hold_steps stay under 12. Episodes get longer, 63 to 79 steps.

**Evaluation:** Win is 0.00 on all eight maps and steal is 0.00 on all of them. Caught is 0.96 to 1.00 and timeout at most 0.04. Mean hold length is only 2.29 to 3.11 steps and TRIP 0.29 to 0.90 per episode; the communicator drop rate is high, 0.37 to 0.42.

Videos (decoded frame by frame; whole episodes only):

| Stage | Videos | Episodes | Win | Caught | Timeout | Painting stolen | Mean steps holding the painting's alarm | Timeouts with that alarm still held at the end | Timeouts with the thief already out |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1_steal_and_return | 9 | 19 | 0 | 0 | 19 | 7 | 67 of 197 | 8 of 19 | 0 of 19 |
| 2_hold | 3 | 7 | 0 | 0 | 7 | 4 | 103 of 195 | 4 of 7 | 0 of 7 |
| 3_hold_clean | 4 | 9 | 0 | 0 | 9 | 8 | 166 of 203 | 8 of 9 | 0 of 9 |
| 4_guard_still | 8 | 74 | 0 | 69 | 5 | 10 | 24 of 43 | 5 of 5 | 0 of 5 |
| 5_guard_slow | 4 | 15 | 0 | 10 | 5 | 1 | 37 of 110 | 2 of 5 | 0 of 5 |
| 6_one_hall_alarm | 4 | 11 | 0 | 6 | 5 | 2 | 35 of 147 | 1 of 5 | 0 of 5 |
| 7_two_hall_alarms | 4 | 38 | 0 | 38 | 0 | 0 | 1 of 48 | none | none |
| 8_full | 8 | 46 | 0 | 43 | 3 | 0 | 3 of 79 | 1 of 3 | 0 of 3 |


#### curriculum/final/heist_ia2c/seed3

*Purpose:* Final-run IA2C baseline (each agent's critic sees only its own history), seed 3, trained through the 8-stage curriculum for 150M steps.

**What happened:** No win in any stage (win 0.00 in every row). The team learns to steal late in stage 1, loses it, relearns it in stages 2 and 3 (steal 0.90) but never exits because the hacker holds about 164 of 205 steps. With the guard on it is caught almost always, and from stage 7 on the team no longer steals and the hacker TRIPs about 0.4 to 0.5 times per episode.

| Stage | Steps (M) | Gate | Win | Caught | Timeout | Steal | Alarm trips | Hold steps | Episode steps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1_steal_and_return | 30.0 | not passed | 0.00 | 0.00 | 1.00 | 0.03 | 1.31 | 51.3 | 206.4 |
| 2_hold | 10.0 | not passed | 0.00 | 0.00 | 1.00 | 0.77 | 0.78 | 156.9 | 204.7 |
| 3_hold_clean | 15.0 | not passed | 0.00 | 0.00 | 1.00 | 0.90 | 0.24 | 163.8 | 205.2 |
| 4_guard_still | 25.0 | not passed | 0.00 | 0.94 | 0.06 | 0.11 | 0.41 | 14.7 | 43.8 |
| 5_guard_slow | 15.0 | not passed | 0.00 | 0.72 | 0.28 | 0.15 | 0.02 | 65.0 | 92.5 |
| 6_one_hall_alarm | 15.0 | not passed | 0.00 | 0.77 | 0.23 | 0.17 | 0.13 | 73.3 | 92.9 |
| 7_two_hall_alarms | 15.0 | not passed | 0.00 | 0.97 | 0.03 | 0.00 | 0.09 | 3.6 | 61.4 |
| 8_full | 25.0 | none | 0.00 | 0.95 | 0.05 | 0.00 | 0.05 | 10.2 | 79.3 |

Win, caught, timeout and steal are shares of episodes over the stage's last 1M steps.

- **1_steal_and_return** (FAILED; steals-never-exits, alarm-sloppy, collapse, gate-failed-cap): No guard, no alarm penalty. Steal is 0.00 for 6M steps, climbs to 0.61 at 9-12M, peaks at 0.84 at 18-24M, then falls to 0.13 in the last tenth (last 1M: 0.03). Alarm trips peak at 18.70 per episode. Win 0.00 and timeout 1.00 throughout, so even the best stretch never gets the agents out.
- **2_hold** (FAILED; steals-never-exits, hold-until-timeout, shock-recovered, gate-failed-cap): Starts with steal 0.02 and hold_steps 51, roughly where stage 1 ended. After 7M steps steal climbs (0.28, 0.46, then 0.77 in the last tenth) and hold_steps reach 157 of 205. Alarm trips are 0.78 in the last 1M (gate wanted <= 0.3); win 0.00, timeout 1.00.
- **3_hold_clean** (FAILED; steals-never-exits, hold-until-timeout, improving, gate-failed-cap): Steal rises from 0.64 to 0.91 and alarm trips fall from 0.63 to 0.24 (gate wanted <= 0.2). hold_steps go from 124 to 165, about 0.95 holds per episode, so the hacker sits on one hold. Win 0.00, timeout 1.00.
- **4_guard_still** (FAILED; catch-limited, collapse-recovered, gate-failed-cap): Caught 0.78 at the start; at 10-12.5M timeout goes up to 0.47 and steal down to 0.05 (hold_steps 88, ep_len 111), then caught climbs back to 0.90 at the end. Win 0.00. In the last 1M steal is 0.11 and alarm trips 0.42; comm_sent first rises to 102 per episode and then falls to 46.
- **5_guard_slow** (FAILED; timeout-limited, catch-limited, gate-failed-cap): Caught 0.76 at the start, 0.61 to 0.72 in the middle and 0.72 at the end; timeout 0.24 to 0.39 (0.28 last 1M). Steal drops from 0.14 to 0.05 and recovers to 0.15 once the steal reward is gone. Win 0.00. The hacker is caught in 0.46 of episodes in the last tenth.
- **6_one_hall_alarm** (FAILED; catch-limited, flat, gate-failed-cap): Caught 0.64 at the start and 0.77 at the end, timeout 0.36 to 0.23. Steal 0.10 to 0.18, alarm trips 0.09 to 0.13, TRIP 0.00. Thief catches grow from 0.32 to 0.48 of episodes.
- **7_two_hall_alarms** (FAILED; collapse, catch-limited, TRIP-noise, gate-failed-cap): Steal falls from 0.13 to 0.00 by 4.5M and stays 0.00. TRIP climbs from 0.00 to 1.29 per episode at 4.5-6M and then eases to 0.47, caught goes to 0.99 and ep_len from 100 to 29. The hacker is caught in 0.80 of episodes, with the guard searching in 0.58 to 0.62 of those catches.
- **8_full** (FAILED; never-steals, catch-limited, TRIP-noise, no-gate): Caught 0.97 to 0.95 and steal 0.000 in every tenth; win 0.00. TRIP 0.52 to 0.42 per episode, holds 1.32 to 4.25, hold_steps 2.69 to 8.84. Episodes lengthen from 57 to 80 steps.

**Evaluation:** Win is 0.00 on all eight maps and steal is 0.00 on all of them. Caught is 0.93 to 1.00 on seven maps; eval_no_alarms is the odd one at caught 0.62 and timeout 0.38, with the hacker sending 45.03 messages per episode and the communicator 106.94. Mean hold length is 1.82 to 2.30 steps, TRIP 0.03 to 0.73 per episode, drop rate 0.38 to 0.49.

Videos (decoded frame by frame; whole episodes only):

| Stage | Videos | Episodes | Win | Caught | Timeout | Painting stolen | Mean steps holding the painting's alarm | Timeouts with that alarm still held at the end | Timeouts with the thief already out |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1_steal_and_return | 9 | 18 | 0 | 0 | 18 | 10 | 53 of 201 | 7 of 18 | 0 of 18 |
| 2_hold | 3 | 6 | 0 | 0 | 6 | 0 | 61 of 211 | 3 of 6 | 0 of 6 |
| 3_hold_clean | 4 | 8 | 0 | 0 | 8 | 7 | 152 of 203 | 7 of 8 | 0 of 8 |
| 4_guard_still | 8 | 61 | 0 | 50 | 11 | 9 | 34 of 59 | 10 of 11 | 0 of 11 |
| 5_guard_slow | 4 | 16 | 0 | 9 | 7 | 1 | 65 of 104 | 5 of 7 | 0 of 7 |
| 6_one_hall_alarm | 4 | 20 | 0 | 16 | 4 | 2 | 35 of 88 | 2 of 4 | 0 of 4 |
| 7_two_hall_alarms | 4 | 45 | 0 | 44 | 1 | 0 | 6 of 39 | 1 of 1 | 0 of 1 |
| 8_full | 8 | 65 | 0 | 65 | 0 | 0 | 1 of 56 | none | none |


### 5.5 Ablation: no communication (MAPPO, 3 seeds)

Across the seeds:

| Stage | Gates passed | Mean steps (M) | Win at the end: mean (lowest to highest seed) |
| --- | --- | --- | --- |
| 1_steal_and_return | 0 of 3 | 30.0 | 0.27 (0.00 to 0.56) |
| 2_hold | 0 of 3 | 10.0 | 0.59 (0.00 to 0.95) |
| 3_hold_clean | 0 of 3 | 15.0 | 0.65 (0.00 to 0.97) |
| 4_guard_still | 0 of 3 | 25.0 | 0.07 (0.00 to 0.20) |
| 5_guard_slow | 0 of 3 | 15.0 | 0.06 (0.00 to 0.18) |
| 6_one_hall_alarm | 0 of 3 | 15.0 | 0.06 (0.00 to 0.18) |
| 7_two_hall_alarms | 0 of 3 | 15.0 | 0.13 (0.02 to 0.29) |
| 8_full | no gate | 25.0 | 0.31 (0.24 to 0.35) |

Findings for both radio ablations (no communication and full-duplex):


- Surprise: removing the radio helped. Stage 8 win (last 1M) is 0.25, 0.35, 0.32 for no communication, and 0.00, 0.00, 0.05 for full duplex. Mean win over the 7 non-baseline evaluation maps is 0.30, 0.32, 0.23 (no comm) against 0.00, 0.00, 0.01 (full duplex). Baseline map win is 0.59, 0.68, 0.65 (no comm) against 0.00, 0.00, 0.80 (full duplex).
- No gate passed in any stage of any no-communication seed. Full duplex passed only seed 1's stage 1 (27.5M steps, win 0.80) and stage 3 (7.3M steps). Nobody in either ablation passed a stage 4 to 7 gate. Stage 8 has no gate.
- Message checks. No communication: all message columns (sent, drop, every type) are exactly 0 in all 8 stages of all 3 seeds, and the evaluation shows 0 messages sent and a NaN drop rate. Full duplex: `thief_drop`, `hacker_drop` and `comm_drop` are 0.000 in every row of every stage of all 3 seeds, and the evaluation drop rate is 0.0. Both switches work as intended; no data problem found.
- Common failure in stages 1 to 3: the thief steals (0.94 to 0.99 steal) but the hacker holds 170 to 187 of about 205 steps, so nobody exits and every episode times out. Two runs (NC seed 1 and FD seed 2) never leave this state in stage 1 (win 0.00 at the 30M cap, no-comm seed 1 holds this through stage 3). The other runs break out in stage 1 through a burst of hacker toggling (TRIP up to 84.46 per episode and holds up to 18.05 per episode in no-comm seed 2 at 21M to 24M, the alarm penalty is off there), after which wins appear.
- The guard is the main wall for everyone. When the guard comes in at stage 4, win falls from the stage 3 level (0.97, 0.97 and 0.94 in the three successes) to 0.20 (NC seed 2), 0.01 (NC seed 3), 0.02 (FD seed 1), and 0.39 only for FD seed 3 (which entered at 0.47). Caught is 0.53 to 0.95 in stage 4 for every seed.
- Q1 (no radio): yes, the team still learns steal and exit without any radio. Steal is 0.95 or more by stage 1 in all 3 seeds, and exit is learned in 2 of 3 seeds in the unguarded stages (win 0.97 in stage 3 for seeds 2 and 3; seed 1 never exits until stage 7 to 8, win 0.00 through stage 6). Which stages pass: none. Where it struggles: stage 1 is slow (win at cap 0.00, 0.27, 0.56, gate 0.80); stage 2 and 3 miss on alarm_trips (seed 2: 1.56 then 0.22, seed 3: 1.12 then 0.28 against gates 0.3 and 0.2) even with win 0.80 to 0.97; stage 4 collapses win (0.00, 0.20, 0.01 in the last 1M); stage 5 and 6 are caught-limited (win 0.00 to 0.18); stage 8 recovers to 0.25 to 0.35.
- Q2 (full duplex messages): at the end of stage 8 (last tenth), messages per episode are thief 39.90 / 48.56 / 26.51, hacker 0.05 / 10.17 / 3.30, communicator 120.04 / 101.39 / 97.96 for seeds 1 / 2 / 3. Communicator share of steps (comm_sent / ep_len) is 120.04/131.14 = 0.92, 101.39/110.89 = 0.91, 97.96/106.30 = 0.92. This share is 0.84 to 0.96 in every stage of every seed (seed 2 stage 1: 189.41/205.73 = 0.92), which matches a communicator sending uniformly at random among 10 actions (SILENT only 1 in 10, so 0.90). The team did not learn to stay silent. Thief share of steps in stage 8 is 0.30, 0.44, 0.25 (messages / ep_len), also close to uniform random (3 report actions in 10). In stages 2 to 4, the thief is quieter in seed 1 (about 1 to 3 messages per episode in stage 2), then goes back to high sending in stages 5 to 8. Message types from the communicator are spread across all 9 message actions (roughly 5 to 30 each per episode), so there is no sign of targeted messaging.
- Q3 (hold length and TRIP). Stage 8 last 1M hold_steps / holds: no comm 32.01/0.93 = 34.6 (seed 1), 24.61/0.82 = 30.1 (seed 2), 24.03/0.76 = 31.8 (seed 3); full duplex 108.92/0.81 = 134.6 (seed 1, collapsed), 81.47/0.83 = 97.9 (seed 2), 70.72/0.82 = 86.2 (seed 3). Evaluation mean_hold_length ranges: no comm 23.74 to 70.48 (seed 1), 15.94 to 83.79 (seed 2), 11.13 to 131.76 (seed 3); full duplex 75.14 to 202.35, 40.29 to 140.30, 37.70 to 146.13. So the no-communication runs hold for a short time (about 30 to 35 steps) when they win, and the full-duplex runs hold for most of the episode (hold-until-timeout). TRIP: in the final stage, no comm 0.01 / 0.00 / 0.00 per episode, full duplex 0.00 / 0.00 / 0.04; evaluation mean_trip_count at most 0.06. TRIP use is large only in stage 1 when the penalty is off (up to 84.46 per episode) and looks like exploration. The only possible decoy use is FD seed 3 stage 4, where TRIP rises from 0.00 to 0.20 per episode while win rises from 0.10 to 0.39; this is a hint, not a result.
- Q4 (bottleneck stage per seed). NC seed 1: stage 1 (never exits, win 0.00 at the cap) and then stage 4 to 6 (caught 0.94, 0.67, 0.91). NC seed 2: stage 4, where win falls from 0.97 to 0.20 and stays at 0.18 to 0.29 through stage 7. NC seed 3: stage 4, where win falls from 0.97 to 0.01 (hacker holding, timeout 0.30) and stays at 0.00 to 0.09 through stage 7. FD seed 1: stage 4 (win 0.02), and then a late collapse in stage 8 (0.27 to 0.00). FD seed 2: stage 1 (win 0.00 in all 8 stages, hold_steps 170 of 205). FD seed 3: stage 1 to 3 are slow (win 0.10, 0.28, 0.47), and stage 5 is where it collapses (0.30 down to 0.03).
- Why the radio hurts here (hypothesis, not tested in these digests). With full duplex the communicator sends a random message on about 0.92 of steps, so ground agents get noisy messages most steps, and the thief spends 0.25 to 0.44 of its steps (stage 8) on its own radio actions, which costs the move. Entropy stays high (stage 8 last 1M: 3.49, 4.43, 3.68 for full duplex against 0.86, 0.51, 0.64 for no comm). Both extra random inputs and lost actions fit the data; separating them needs another run.
- Seed spread is large. Even without a radio, stage 1 win at the cap runs 0.00 / 0.27 / 0.56 and stage 8 win 0.25 / 0.35 / 0.32. Because the ablation is only 3 seeds and one FD seed has a baseline-map win of 0.80 while the other two have 0.00, treat the exact numbers carefully. With only one run in some comparisons nothing needs a significance claim, but the full-duplex versus no-communication gap (0.00 to 0.05 against 0.25 to 0.35 in stage 8) is much larger than the seed spread inside each group.
- Stage-8 length note: FD seed 1 ran 35.1M steps in stage 8 (the other seeds about 25M) because its stage 1 and stage 3 gates passed early, so it had more steps to collapse in. Its win was still 0.27 at 10.5M, and the collapse came after.

#### curriculum/final_no_communication/heist_mappo/seed1

*Purpose:* Ablation of the final MAPPO curriculum (seed 1) with every message action masked, to see how much the radio matters for steal, exit and guard avoidance.

**What happened:** The team learns to steal (0.95 steal rate in stage 1) but does not learn to get both agents out for 7 stages: win is 0.00 from stage 1 to stage 6, 0.02 in stage 7, and only reaches 0.25 in stage 8. No gate passed in any stage. All message counts are 0, as intended.

| Stage | Steps (M) | Gate | Win | Caught | Timeout | Steal | Alarm trips | Hold steps | Episode steps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1_steal_and_return | 30.0 | not passed | 0.00 | 0.00 | 1.00 | 0.95 | 8.84 | 38.5 | 206.8 |
| 2_hold | 10.0 | not passed | 0.00 | 0.00 | 1.00 | 0.97 | 0.15 | 180.7 | 205.5 |
| 3_hold_clean | 15.0 | not passed | 0.00 | 0.00 | 1.00 | 0.99 | 0.04 | 186.6 | 205.3 |
| 4_guard_still | 25.0 | not passed | 0.00 | 0.95 | 0.05 | 0.64 | 0.03 | 39.2 | 55.8 |
| 5_guard_slow | 15.0 | not passed | 0.00 | 0.67 | 0.33 | 0.25 | 0.03 | 70.9 | 133.9 |
| 6_one_hall_alarm | 15.0 | not passed | 0.00 | 0.91 | 0.09 | 0.31 | 0.30 | 50.3 | 105.3 |
| 7_two_hall_alarms | 15.0 | not passed | 0.02 | 0.93 | 0.05 | 0.29 | 0.28 | 45.7 | 96.3 |
| 8_full | 24.9 | none | 0.24 | 0.66 | 0.09 | 0.52 | 0.23 | 32.0 | 80.6 |

Win, caught, timeout and steal are shares of episodes over the stage's last 1M steps.

- **1_steal_and_return** (FAILED; steals-never-exits, gate-failed-cap, flat, alarm-sloppy, TRIP-noise): The thief steals in 0.95 of episodes by 6M steps, but win stays at 0.00 and every episode times out (gate needs 0.80, last 1M win 0.00). The hacker holds about 100 to 120 of 205 steps in the middle of the stage, then toggles (last 1M: holds 13.06, TRIP 8.89, alarm_trips 8.85 with the penalty off) and hold_steps fall to 38.49, yet no wins appear. Messages are 0 throughout.
- **2_hold** (FAILED; steals-never-exits, hold-until-timeout, gate-failed-cap, flat): Alarm penalty comes in and the toggling stops: alarm_trips fall from 2.01 to 0.15 (the trips part of the gate passes) and TRIP drops to 0.02. The hacker goes back to holding almost the whole episode (hold_steps 180.67 of ep_len 205.45, holds 1.00), steal 0.97, win 0.00, timeout 1.00.
- **3_hold_clean** (FAILED; steals-never-exits, hold-until-timeout, gate-failed-cap, flat): Penalty rises to -0.5 and alarm_trips drop to 0.04, but the picture is unchanged: steal 0.99, hold_steps 186.65 of 205.26, win 0.00, timeout 1.00. Entropy falls from 0.94 to 0.53, so the policy settles into this no-exit behaviour.
- **4_guard_still** (FAILED; catch-limited, gate-failed-cap, shock-recovered): The guard comes in and episodes end early: ep_len drops from 205 to about 56, caught 0.94 and timeout 0.06, win 0.00. Steal rises from 0.43 to 0.64, and the thief is the one caught most (0.80, 0.58 while carrying). The team reaches the painting more often but is caught before leaving.
- **5_guard_slow** (FAILED; catch-limited, timeout-limited, gate-failed-cap, declining): The guard patrols and the steal reward goes to 0. Steal drops from 0.23 to a low of 0.04, then recovers to 0.23 with caught 0.67 and timeout 0.33 at the end and win 0.00. The hacker is often caught while holding (0.13).
- **6_one_hall_alarm** (FAILED; catch-limited, gate-failed-cap, declining): One hall alarm is added. Caught climbs from 0.54 to 0.90 and ep_len falls from 150.70 to 109.13, steal 0.32, win 0.00. Caught with the guard searching rises from 0.04 to 0.21, so alarms are calling it onto the team.
- **7_two_hall_alarms** (FAILED; catch-limited, TRIP-noise, gate-failed-cap, improving): Two hall alarms. First wins appear (0.02 in the last 1M), caught 0.93, steal 0.29. TRIP is 0.37 to 1.23 per episode early in the stage and 0.33 at the end, with alarm_trips 0.28, but at about 0 wins this looks more like flailing than a decoy.
- **8_full** (WEAK; catch-limited, improving, no-gate): Win climbs steadily from 0.04 to 0.22 across the stage (0.25 over the last 1M), caught falls from 0.91 to 0.70 and steal rises from 0.32 to 0.51. TRIP fades from 0.38 to 0.01. Hold length is short (hold_steps 32.01 over holds 0.93, about 34.6 steps per hold). Still improving at the end.

**Evaluation:** Win ranges from 0.10 (two alarms avoidable) to 0.59 (baseline), and the mean over the 7 non-baseline maps is 0.30. Caught is the main loss (0.51 to 0.79), timeouts are small (0.01 to 0.12). Mean hold length is 23.74 to 70.48 steps, TRIP count is 0.00 to 0.02 per episode, and every map shows 0 messages sent.

Videos (decoded frame by frame; whole episodes only):

| Stage | Videos | Episodes | Win | Caught | Timeout | Painting stolen | Mean steps holding the painting's alarm | Timeouts with that alarm still held at the end | Timeouts with the thief already out |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1_steal_and_return | 9 | 17 | 0 | 0 | 17 | 16 | 81 of 204 | 7 of 17 | 0 of 17 |
| 2_hold | 3 | 5 | 0 | 0 | 5 | 5 | 204 of 227 | 5 of 5 | 1 of 5 |
| 3_hold_clean | 4 | 7 | 0 | 0 | 7 | 7 | 201 of 220 | 7 of 7 | 6 of 7 |
| 4_guard_still | 8 | 85 | 0 | 82 | 3 | 42 | 27 of 43 | 3 of 3 | 3 of 3 |
| 5_guard_slow | 4 | 12 | 0 | 8 | 4 | 0 | 55 of 137 | 2 of 4 | 0 of 4 |
| 6_one_hall_alarm | 4 | 18 | 0 | 16 | 2 | 3 | 30 of 98 | 2 of 2 | 0 of 2 |
| 7_two_hall_alarms | 4 | 21 | 0 | 20 | 1 | 4 | 12 of 82 | 1 of 1 | 0 of 1 |
| 8_full | 8 | 42 | 2 | 36 | 4 | 15 | 24 of 82 | 1 of 4 | 1 of 4 |


#### curriculum/final_no_communication/heist_mappo/seed2

*Purpose:* Ablation of the final MAPPO curriculum (seed 2) with every message action masked, to see how much the radio matters for steal, exit and guard avoidance.

**What happened:** This seed learns the heist without a radio: it breaks through to exiting late in stage 1 and reaches 0.97 win in stage 3, but the guard stages knock it down to 0.20 in stage 4 and it recovers only to 0.35 by stage 8. No gate passed in any stage (stage 3 missed on alarm trips by 0.01). All message counts are 0, as intended.

| Stage | Steps (M) | Gate | Win | Caught | Timeout | Steal | Alarm trips | Hold steps | Episode steps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1_steal_and_return | 30.0 | not passed | 0.27 | 0.00 | 0.73 | 0.93 | 9.33 | 30.4 | 174.6 |
| 2_hold | 10.0 | not passed | 0.80 | 0.00 | 0.20 | 0.94 | 1.56 | 23.0 | 105.8 |
| 3_hold_clean | 15.0 | not passed | 0.97 | 0.00 | 0.03 | 0.99 | 0.21 | 25.8 | 77.9 |
| 4_guard_still | 25.0 | not passed | 0.20 | 0.75 | 0.05 | 0.55 | 0.05 | 36.6 | 64.0 |
| 5_guard_slow | 15.0 | not passed | 0.18 | 0.76 | 0.06 | 0.50 | 0.10 | 43.7 | 84.0 |
| 6_one_hall_alarm | 15.0 | not passed | 0.18 | 0.69 | 0.13 | 0.48 | 0.25 | 52.3 | 89.8 |
| 7_two_hall_alarms | 15.0 | not passed | 0.29 | 0.62 | 0.10 | 0.53 | 0.23 | 43.6 | 83.4 |
| 8_full | 25.0 | none | 0.35 | 0.60 | 0.05 | 0.58 | 0.41 | 24.6 | 63.5 |

Win, caught, timeout and steal are shares of episodes over the stage's last 1M steps.

- **1_steal_and_return** (WEAK; steals-never-exits, improving, gate-failed-cap, alarm-sloppy, TRIP-noise): The thief steals in 0.95 of episodes by 6M but win stays 0.00 until about 18M while the hacker holds 170 to 180 of 205 steps. Then the hacker starts toggling (TRIP peaks at 84.46 per episode at 21M to 24M, alarm_trips 12.04) with the penalty off, and win climbs from 0.00 to 0.23 (last 1M 0.27, below the 0.80 gate) as hold_steps fall to 30.44. The TRIP spam looks like exploration that found the release, not a decoy.
- **2_hold** (LEARNED; improving, gate-failed-cap, alarm-sloppy): Starts at win 0.32 and improves to 0.80 as ep_len drops from 167.92 to 105.82. The gate failed on win (0.80 vs 0.90) and on alarm_trips (1.56 vs 0.30). TRIP use falls from 9.83 to 0.16 per episode.
- **3_hold_clean** (LEARNED; improving, gate-failed-cap): Win rises from 0.84 to 0.97 and timeouts fall from 0.16 to 0.03, with alarm_trips falling from 1.09 to 0.21. The gate missed only on alarm trips (0.22 vs 0.2). Hold length is short (hold_steps 25.83 over holds 1.11).
- **4_guard_still** (WEAK; shock-recovered, catch-limited, gate-failed-cap, flat): Win falls from 0.97 to 0.09 at the guard's arrival, with caught 0.84. It creeps up to 0.20 (last 1M) with caught 0.75 and timeout 0.05. Steal sits at 0.47 to 0.55 and ep_len stays at 51 to 68, so most episodes end in a catch before the team can leave.
- **5_guard_slow** (WEAK; shock-recovered, catch-limited, improving, gate-failed-cap): Win collapses to 0.00 to 0.02 for the first 6M (steal 0.19 to 0.32, timeout 0.42 to 0.46) and then recovers to 0.18 at the end with timeouts falling to 0.06 and ep_len falling from 132.30 to 83.96. Caught stays about 0.76.
- **6_one_hall_alarm** (WEAK; catch-limited, collapse-recovered, gate-failed-cap): Win starts at 0.11, rises to 0.15, falls to 0.08 around 9M to 10.5M (timeouts 0.23), then recovers to 0.18. Alarm_trips about 0.25 and TRIP near 0.
- **7_two_hall_alarms** (WEAK; catch-limited, improving, gate-failed-cap): Slow steady gain from 0.16 to 0.28 win, caught 0.62, timeout 0.10. Steal 0.53 and alarm_trips 0.23.
- **8_full** (PARTIAL; catch-limited, improving, no-gate): Win goes from 0.29 to 0.36 over the stage (0.35 in the last 1M), caught 0.60, timeout 0.05. Hold length about 30 steps (24.61 over holds 0.82), TRIP about 0.00. Alarm_trips rise from 0.28 to 0.42.

**Evaluation:** Mean win is 0.32 over the 7 non-baseline maps, from 0.14 (random two-alarm map) to 0.57 (random no-alarm map), and 0.68 on baseline. Caught is the main loss (0.43 to 0.82). Mean hold length 15.94 to 83.79 steps, TRIP count 0.00 to 0.002, and 0 messages sent on every map.

Videos (decoded frame by frame; whole episodes only):

| Stage | Videos | Episodes | Win | Caught | Timeout | Painting stolen | Mean steps holding the painting's alarm | Timeouts with that alarm still held at the end | Timeouts with the thief already out |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1_steal_and_return | 9 | 19 | 0 | 0 | 19 | 19 | 120 of 197 | 14 of 19 | 2 of 19 |
| 2_hold | 3 | 11 | 7 | 0 | 4 | 10 | 33 of 122 | 2 of 4 | 0 of 4 |
| 3_hold_clean | 4 | 20 | 19 | 0 | 1 | 20 | 37 of 93 | 0 of 1 | 0 of 1 |
| 4_guard_still | 8 | 53 | 9 | 42 | 2 | 28 | 36 of 67 | 0 of 2 | 1 of 2 |
| 5_guard_slow | 4 | 17 | 0 | 11 | 6 | 6 | 64 of 112 | 4 of 6 | 1 of 6 |
| 6_one_hall_alarm | 4 | 16 | 3 | 10 | 3 | 8 | 51 of 106 | 1 of 3 | 2 of 3 |
| 7_two_hall_alarms | 4 | 17 | 5 | 7 | 5 | 10 | 55 of 108 | 3 of 5 | 0 of 5 |
| 8_full | 8 | 43 | 15 | 24 | 4 | 26 | 30 of 79 | 1 of 4 | 0 of 4 |


#### curriculum/final_no_communication/heist_mappo/seed3

*Purpose:* Ablation of the final MAPPO curriculum (seed 3) with every message action masked, to see how much the radio matters for steal, exit and guard avoidance.

**What happened:** Learns the unguarded heist well (win 0.97 by stage 3) but loses it at the guard: stage 4 win collapses from 0.14 to 0.00 and stays near 0 through stage 6, then partly recovers to 0.32 in stage 8. No gate passed. All message counts are 0, as intended.

| Stage | Steps (M) | Gate | Win | Caught | Timeout | Steal | Alarm trips | Hold steps | Episode steps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1_steal_and_return | 30.0 | not passed | 0.56 | 0.00 | 0.44 | 0.95 | 6.53 | 20.3 | 139.1 |
| 2_hold | 10.0 | not passed | 0.95 | 0.00 | 0.05 | 0.99 | 1.15 | 11.9 | 69.9 |
| 3_hold_clean | 15.0 | not passed | 0.97 | 0.00 | 0.03 | 0.99 | 0.29 | 16.6 | 67.8 |
| 4_guard_still | 25.0 | not passed | 0.01 | 0.70 | 0.30 | 0.57 | 0.02 | 69.3 | 86.0 |
| 5_guard_slow | 15.0 | not passed | 0.00 | 0.78 | 0.22 | 0.42 | 0.02 | 69.6 | 104.3 |
| 6_one_hall_alarm | 15.0 | not passed | 0.00 | 0.84 | 0.16 | 0.35 | 0.24 | 65.4 | 101.0 |
| 7_two_hall_alarms | 15.0 | not passed | 0.09 | 0.86 | 0.06 | 0.39 | 0.51 | 39.7 | 65.3 |
| 8_full | 25.0 | none | 0.32 | 0.63 | 0.05 | 0.58 | 0.45 | 24.0 | 68.1 |

Win, caught, timeout and steal are shares of episodes over the stage's last 1M steps.

- **1_steal_and_return** (PARTIAL; steals-never-exits, improving, gate-failed-cap, alarm-sloppy, TRIP-noise): Steal 0.96 by 6M but no wins until about 18M while the hacker holds 160 to 177 of 205 steps. Alarm_trips jump to 24.17 and TRIP to 45.16 around 12M to 15M (penalty off), then wins arrive and climb from 0.08 to 0.44 (last 1M 0.56, below the 0.80 gate) as hold_steps fall to 20.32.
- **2_hold** (LEARNED; improving, gate-failed-cap, alarm-sloppy): Win rises from 0.66 to 0.95, timeout falls from 0.35 to 0.05, ep_len from 128.05 to 69.92. The gate failed only on alarm_trips (1.12 vs 0.3). Hold length falls to about 9 steps (11.95 over holds 1.32).
- **3_hold_clean** (LEARNED; flat, gate-failed-cap): Win 0.95 to 0.97 throughout and alarm_trips fall from 0.63 to 0.29, which still misses the gate of 0.2. Timeout 0.03, ep_len 67.81.
- **4_guard_still** (FAILED; collapse, timeout-limited, catch-limited, gate-failed-cap): Win starts at 0.14 (caught 0.84) and falls to 0.00 by 12.5M. From there timeouts rise from 0.02 to 0.30 and hold_steps rise from 18.01 to 69.26 (of ep_len 85.96) while entropy falls to 0.27, so the hacker holds and the team times out or is caught. Steal stays about 0.57.
- **5_guard_slow** (FAILED; catch-limited, timeout-limited, hold-until-timeout, gate-failed-cap): Win is 0.00 the whole stage, caught 0.78 and timeout 0.22 in the last 1M. Steal 0.42, hold_steps 69.64 of ep_len 104.30. Nothing recovers.
- **6_one_hall_alarm** (FAILED; catch-limited, timeout-limited, flat, gate-failed-cap): Win is 0.00 for the whole stage. Caught climbs from 0.68 to 0.84 as timeout falls from 0.32 to 0.16 (the timeout part of the gate is met, win is not). Steal 0.35 and alarm_trips 0.24.
- **7_two_hall_alarms** (WEAK; improving, catch-limited, gate-failed-cap): Win is 0.00 for 4.5M, climbs to a peak of 0.13 and ends at 0.09 (last 1M). Caught 0.86 and ep_len falls from 110.57 to 65.27. Alarm_trips 0.51.
- **8_full** (PARTIAL; shock-recovered, improving, catch-limited, no-gate): Win is 0.04 at the start, falls to 0.01 at 5M to 7.5M (timeouts 0.26), then rises to 0.31 at the end (last 1M 0.32). Caught 0.63, timeout 0.05, hold_steps fall from 81.19 to 24.03. Alarm_trips about 0.45.

**Evaluation:** Mean win over the 7 non-baseline maps is 0.23, and the spread is large: 0.46 and 0.47 on the two no-alarm maps, 0.01 on both two-alarm maps. Baseline win is 0.65. Mean hold length varies from 11.13 to 131.76 steps, TRIP count is at most 0.06, and 0 messages are sent on every map.

Videos (decoded frame by frame; whole episodes only):

| Stage | Videos | Episodes | Win | Caught | Timeout | Painting stolen | Mean steps holding the painting's alarm | Timeouts with that alarm still held at the end | Timeouts with the thief already out |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1_steal_and_return | 9 | 20 | 2 | 3 | 15 | 17 | 66 of 176 | 9 of 15 | 2 of 15 |
| 2_hold | 3 | 18 | 18 | 0 | 0 | 18 | 12 of 64 | none | none |
| 3_hold_clean | 4 | 22 | 21 | 0 | 1 | 21 | 26 of 78 | 0 of 1 | 0 of 1 |
| 4_guard_still | 8 | 55 | 2 | 47 | 6 | 23 | 36 of 55 | 6 of 6 | 5 of 6 |
| 5_guard_slow | 4 | 14 | 0 | 8 | 6 | 1 | 86 of 114 | 6 of 6 | 0 of 6 |
| 6_one_hall_alarm | 4 | 16 | 0 | 13 | 3 | 7 | 39 of 108 | 2 of 3 | 2 of 3 |
| 7_two_hall_alarms | 4 | 35 | 0 | 34 | 1 | 5 | 13 of 55 | 0 of 1 | 0 of 1 |
| 8_full | 8 | 62 | 10 | 51 | 1 | 29 | 22 of 55 | 0 of 1 | 1 of 1 |


### 5.6 Ablation: full-duplex radio (MAPPO, 3 seeds)

Across the seeds:

| Stage | Gates passed | Mean steps (M) | Win at the end: mean (lowest to highest seed) |
| --- | --- | --- | --- |
| 1_steal_and_return | 1 of 3 | 29.2 | 0.30 (0.00 to 0.80) |
| 2_hold | 0 of 3 | 10.0 | 0.41 (0.00 to 0.96) |
| 3_hold_clean | 1 of 3 | 12.4 | 0.47 (0.00 to 0.94) |
| 4_guard_still | 0 of 3 | 25.0 | 0.13 (0.00 to 0.39) |
| 5_guard_slow | 0 of 3 | 15.0 | 0.01 (0.00 to 0.03) |
| 6_one_hall_alarm | 0 of 3 | 15.0 | 0.05 (0.00 to 0.14) |
| 7_two_hall_alarms | 0 of 3 | 15.0 | 0.09 (0.00 to 0.28) |
| 8_full | no gate | 28.3 | 0.02 (0.00 to 0.05) |

#### curriculum/final_full_duplex/heist_mappo/seed1

*Purpose:* Ablation of the final MAPPO curriculum (seed 1) with a full-duplex radio, so a ground agent and the communicator can send on the same line without dropping each other.

**What happened:** The best full-duplex seed through stages 1 to 3 (gates passed in stages 1 and 3), but it fails at the guard: stage 4 win ends at 0.02, stage 7 peaks at 0.28, and stage 8 starts at 0.27 then collapses to 0.00 with every episode a catch or a timeout. Drops are 0 everywhere, as intended, and the communicator sends on about 0.92 of steps.

| Stage | Steps (M) | Gate | Win | Caught | Timeout | Steal | Alarm trips | Hold steps | Episode steps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1_steal_and_return | 27.5 | passed | 0.80 | 0.00 | 0.20 | 0.95 | 3.29 | 10.0 | 108.0 |
| 2_hold | 10.0 | not passed | 0.96 | 0.00 | 0.04 | 0.99 | 0.97 | 16.4 | 73.7 |
| 3_hold_clean | 7.3 | passed | 0.94 | 0.00 | 0.06 | 0.99 | 0.20 | 45.0 | 96.1 |
| 4_guard_still | 25.0 | not passed | 0.02 | 0.64 | 0.34 | 0.59 | 0.02 | 79.0 | 97.7 |
| 5_guard_slow | 15.0 | not passed | 0.00 | 0.52 | 0.48 | 0.35 | 0.02 | 67.1 | 145.1 |
| 6_one_hall_alarm | 15.0 | not passed | 0.14 | 0.82 | 0.04 | 0.46 | 0.30 | 28.3 | 76.6 |
| 7_two_hall_alarms | 15.0 | not passed | 0.28 | 0.66 | 0.06 | 0.52 | 0.43 | 26.6 | 66.4 |
| 8_full | 35.1 | none | 0.00 | 0.54 | 0.46 | 0.48 | 0.15 | 108.9 | 134.1 |

Win, caught, timeout and steal are shares of episodes over the stage's last 1M steps.

- **1_steal_and_return** (LEARNED; gate-passed, improving, alarm-sloppy, chatty-communicator): Steal reaches 0.92 by 8M, and wins appear at about 14M and climb from 0.05 to 0.74 (last 1M 0.80), passing the 0.80 gate at 27.5M. Alarm_trips peak at 24.25 and TRIP at 9.72 mid-stage while the penalty is off, then settle to 3.49 and 0.33. The communicator sends 103.53 messages per episode at the end (ep_len 116.60, about 0.89 of steps) and the thief sends 5.84, hacker 1.72.
- **2_hold** (LEARNED; improving, gate-failed-cap, chatty-communicator, quiet-hacker): Win 0.83 to 0.96 and ep_len from 99.25 to 73.68. The gate failed only on alarm_trips (0.97 vs 0.3). The thief sends about 1.16 messages per episode, the hacker 0.45, and the communicator 61.83 (about 0.84 of steps).
- **3_hold_clean** (LEARNED; gate-passed, flat, chatty-communicator): Gate passed after 7.3M steps (win 0.94, alarm_trips 0.20). The thief sends 1.40 to 3.78 messages per episode, the hacker about 0.2, and the communicator 94.91 per episode (0.96 of steps). Hold steps rise to 45.00 per episode with holds 1.05.
- **4_guard_still** (FAILED; catch-limited, timeout-limited, collapse-recovered, gate-failed-cap): Win falls from 0.89 to 0.04 at the guard's arrival, dips to 0.00, recovers to 0.16 at 12.5M to 15M, then falls to 0.01 (last 1M 0.02) with timeout rising to 0.34 and hold_steps rising from 30 to 79. The thief sends up to 31.25 messages per episode in the middle (5M to 7.5M) and about 9.55 at the end.
- **5_guard_slow** (FAILED; timeout-limited, catch-limited, hold-until-timeout, gate-failed-cap): Win is 0.00 for the whole stage, caught 0.52 and timeout 0.48 in the last 1M, steal 0.35. The thief sends 73 to 106 messages per episode (about half of the 145 steps), mainly REPORT_GUARD and REPORT_ALARM, while the hacker begins to talk (0.13 to 20.77 per episode). Hold_steps 67.10.
- **6_one_hall_alarm** (WEAK; improving, catch-limited, gate-failed-cap): Win is near 0 for 9M, then rises to 0.12 at the end (last 1M 0.14) as the thief's messaging falls from 81.42 to 23.48 per episode. TRIP appears at 0.30 around 12M to 13.5M. Caught climbs to 0.82, timeout falls to 0.04.
- **7_two_hall_alarms** (WEAK; improving, catch-limited, gate-failed-cap): Best guarded stage for this seed: win rises from 0.11 to 0.27 (last 1M 0.28) with caught 0.66 and timeout 0.06. Ground agents go quiet again (thief 7.49, hacker 0.33 per episode), the communicator 62.84 of 68.02 steps (0.92). TRIP is near 0.
- **8_full** (FAILED; collapse, timeout-limited, hold-until-timeout, no-gate): Starts at win 0.27 (carried over) and stays there for about 10M, then collapses to 0.12 at 10.5M to 14M and to 0.00 from 17.6M on. Timeout rises from 0.08 to 0.44 and hold_steps from 30 to 108.92 (of ep_len 134.06), entropy rises from 2.0 to 3.5. The thief starts sending again (from 8.17 to 39.90 per episode) and the communicator goes from 30.67 to 120.04 messages per episode (0.92 of steps).

**Evaluation:** Win is 0.00 on all 8 maps, including baseline, with timeouts 0.18 to 0.52 and caught 0.48 to 0.82 (final-checkpoint collapse). Mean hold length is 75.14 to 202.35 steps, TRIP count 0.00, communicator drop rate 0.0. The thief sends 15.46 to 78.79 messages per episode, the hacker 0.00 to 0.22, and the communicator 61.14 to 182.74.

Videos (decoded frame by frame; whole episodes only):

| Stage | Videos | Episodes | Win | Caught | Timeout | Painting stolen | Mean steps holding the painting's alarm | Timeouts with that alarm still held at the end | Timeouts with the thief already out |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1_steal_and_return | 9 | 19 | 4 | 0 | 15 | 18 | 45 of 180 | 3 of 15 | 3 of 15 |
| 2_hold | 3 | 19 | 18 | 0 | 1 | 19 | 10 of 71 | 0 of 1 | 1 of 1 |
| 3_hold_clean | 2 | 6 | 6 | 0 | 0 | 6 | 88 of 152 | none | none |
| 4_guard_still | 8 | 46 | 1 | 40 | 5 | 19 | 34 of 75 | 2 of 5 | 1 of 5 |
| 5_guard_slow | 4 | 12 | 0 | 9 | 3 | 3 | 37 of 106 | 2 of 3 | 0 of 3 |
| 6_one_hall_alarm | 4 | 15 | 0 | 12 | 3 | 2 | 15 of 115 | 0 of 3 | 0 of 3 |
| 7_two_hall_alarms | 4 | 32 | 9 | 22 | 1 | 12 | 17 of 60 | 0 of 1 | 0 of 1 |
| 8_full | 11 | 48 | 3 | 34 | 11 | 19 | 69 of 92 | 11 of 11 | 6 of 11 |


#### curriculum/final_full_duplex/heist_mappo/seed2

*Purpose:* Ablation of the final MAPPO curriculum (seed 2) with a full-duplex radio, so a ground agent and the communicator can send on the same line without dropping each other.

**What happened:** This seed never wins in any stage and never in evaluation. It steals in 0.96 of episodes in stages 1 to 3 but the hacker holds 170 to 184 of 205 steps, so nothing exits. In the guard stages it is caught (0.89 to 0.95) and never gets a win. Drops are 0 everywhere, as intended, and the communicator sends on about 0.91 of steps.

| Stage | Steps (M) | Gate | Win | Caught | Timeout | Steal | Alarm trips | Hold steps | Episode steps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1_steal_and_return | 30.0 | not passed | 0.00 | 0.00 | 1.00 | 0.96 | 0.97 | 169.6 | 205.8 |
| 2_hold | 10.0 | not passed | 0.00 | 0.00 | 1.00 | 0.94 | 0.17 | 178.4 | 204.0 |
| 3_hold_clean | 15.0 | not passed | 0.00 | 0.00 | 1.00 | 0.98 | 0.03 | 184.0 | 205.2 |
| 4_guard_still | 25.0 | not passed | 0.00 | 0.93 | 0.07 | 0.61 | 0.02 | 42.6 | 60.4 |
| 5_guard_slow | 15.0 | not passed | 0.00 | 0.48 | 0.52 | 0.24 | 0.01 | 77.5 | 151.2 |
| 6_one_hall_alarm | 15.0 | not passed | 0.00 | 0.83 | 0.17 | 0.35 | 0.20 | 68.0 | 114.3 |
| 7_two_hall_alarms | 15.0 | not passed | 0.00 | 0.92 | 0.08 | 0.28 | 0.37 | 73.8 | 100.1 |
| 8_full | 25.0 | none | 0.00 | 0.91 | 0.09 | 0.31 | 0.31 | 81.5 | 110.0 |

Win, caught, timeout and steal are shares of episodes over the stage's last 1M steps.

- **1_steal_and_return** (FAILED; steals-never-exits, hold-until-timeout, gate-failed-cap, flat, chatty-communicator): Steal reaches 0.93 by 9M and stays at 0.97, win stays 0.00 and every episode times out. Hold_steps 169.57 of ep_len 205.80, and alarm_trips 0.97. The hacker sends 0.7 to 2.3 messages per episode from 9M steps on, the thief 43.7 and the communicator 189.4 (about 0.92 of steps).
- **2_hold** (FAILED; steals-never-exits, hold-until-timeout, gate-failed-cap, flat, chatty-communicator): Penalty on: alarm_trips fall from 0.60 to 0.17 (the trips part of the gate passes), steal 0.94, win 0.00, timeout 1.00. Hold_steps 178.41 of 204.01. The communicator sends 185.28 per episode and the thief 31.36.
- **3_hold_clean** (FAILED; steals-never-exits, hold-until-timeout, gate-failed-cap, flat, chatty-communicator): Same picture: win 0.00, timeout 1.00, steal 0.98, hold_steps 184.02 of 205.23, alarm_trips 0.03. The communicator sends 187.53 messages per episode (0.91 of steps), the thief 30.55, the hacker 0.74.
- **4_guard_still** (FAILED; catch-limited, gate-failed-cap, shock-recovered, chatty-communicator): The guard ends episodes early: ep_len falls from 205 to 60.42, caught rises from 0.74 to 0.93 and win stays 0.00. Steal rises from 0.42 to 0.62, so the thief gets the painting but the team does not exit. The communicator sends 58.25 per episode (0.92 of steps), the thief 11.47.
- **5_guard_slow** (FAILED; timeout-limited, catch-limited, hold-until-timeout, gate-failed-cap, chatty-communicator): Win is 0.00, caught 0.48 and timeout 0.52 in the last 1M, steal 0.24, hold_steps 77.52 of 151.25. The thief sends 55 to 97 messages per episode (about 0.56 of steps at the end) and the hacker sends up to 64.15, so ground agents spend many actions on the radio.
- **6_one_hall_alarm** (FAILED; catch-limited, gate-failed-cap, flat, chatty-communicator): Win 0.00, caught rises from 0.44 to 0.83, steal 0.35, timeout falls from 0.56 to 0.17. Thief messaging falls from 66.68 to 49.61 per episode, hacker from 25.61 to 16.29.
- **7_two_hall_alarms** (FAILED; catch-limited, gate-failed-cap, flat, chatty-communicator): Win 0.00, caught 0.83 to 0.92, steal 0.28. Alarm_trips about 0.37. The communicator sends 89.05 per episode and the thief 41.39 (about 0.42 of steps).
- **8_full** (FAILED; catch-limited, no-gate, flat, chatty-communicator): Win 0.00 for the whole 25M steps, caught about 0.90 and timeout 0.09, steal 0.31. Entropy about 4.4 (the highest of any run in this batch), TRIP near 0.

**Evaluation:** Win is 0.00 on all 8 maps. Caught is 0.89 to 1.00 and timeouts 0.00 to 0.11, with steal 0.00 on three maps. The thief sends 20.76 to 77.19 messages per episode, the hacker 2.89 to 30.33 and the communicator 47.66 to 148.28, and the drop rate is 0.0. Mean hold length is 40.29 to 140.30 steps and TRIP count is 0.00.

Videos (decoded frame by frame; whole episodes only):

| Stage | Videos | Episodes | Win | Caught | Timeout | Painting stolen | Mean steps holding the painting's alarm | Timeouts with that alarm still held at the end | Timeouts with the thief already out |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1_steal_and_return | 9 | 19 | 0 | 0 | 19 | 16 | 157 of 197 | 18 of 19 | 1 of 19 |
| 2_hold | 3 | 7 | 0 | 0 | 7 | 7 | 169 of 195 | 7 of 7 | 3 of 7 |
| 3_hold_clean | 4 | 9 | 0 | 0 | 9 | 9 | 184 of 203 | 9 of 9 | 7 of 9 |
| 4_guard_still | 8 | 64 | 0 | 60 | 4 | 29 | 30 of 49 | 4 of 4 | 2 of 4 |
| 5_guard_slow | 4 | 10 | 0 | 6 | 4 | 1 | 66 of 162 | 2 of 4 | 0 of 4 |
| 6_one_hall_alarm | 4 | 13 | 0 | 8 | 5 | 7 | 34 of 129 | 2 of 5 | 0 of 5 |
| 7_two_hall_alarms | 4 | 21 | 0 | 21 | 0 | 7 | 20 of 84 | none | none |
| 8_full | 8 | 41 | 0 | 38 | 3 | 9 | 18 of 84 | 1 of 3 | 0 of 3 |


#### curriculum/final_full_duplex/heist_mappo/seed3

*Purpose:* Ablation of the final MAPPO curriculum (seed 3) with a full-duplex radio, so a ground agent and the communicator can send on the same line without dropping each other.

**What happened:** A slow learner: stage 1 breaks through to wins only at the very end (0.10), win climbs to 0.47 by stage 3 and 0.39 in stage 4 (the best guarded result among the radio runs), but then collapses in stage 5 and stays near 0 through stage 8 (0.05). Drops are 0 everywhere, as intended, and the communicator sends on about 0.92 of steps.

| Stage | Steps (M) | Gate | Win | Caught | Timeout | Steal | Alarm trips | Hold steps | Episode steps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1_steal_and_return | 30.0 | not passed | 0.10 | 0.00 | 0.90 | 0.94 | 7.56 | 25.7 | 196.3 |
| 2_hold | 10.0 | not passed | 0.28 | 0.00 | 0.72 | 0.95 | 0.75 | 106.8 | 171.6 |
| 3_hold_clean | 15.0 | not passed | 0.47 | 0.00 | 0.53 | 0.97 | 0.14 | 95.4 | 144.6 |
| 4_guard_still | 25.0 | not passed | 0.39 | 0.53 | 0.09 | 0.76 | 0.12 | 34.7 | 78.1 |
| 5_guard_slow | 15.0 | not passed | 0.03 | 0.49 | 0.48 | 0.68 | 0.01 | 109.8 | 136.8 |
| 6_one_hall_alarm | 15.0 | not passed | 0.00 | 0.45 | 0.55 | 0.41 | 0.01 | 127.4 | 146.4 |
| 7_two_hall_alarms | 15.0 | not passed | 0.00 | 0.51 | 0.49 | 0.26 | 0.12 | 108.5 | 143.2 |
| 8_full | 25.0 | none | 0.05 | 0.71 | 0.24 | 0.37 | 0.26 | 70.7 | 100.6 |

Win, caught, timeout and steal are shares of episodes over the stage's last 1M steps.

- **1_steal_and_return** (WEAK; steals-never-exits, improving, gate-failed-cap, alarm-sloppy, TRIP-noise, chatty-communicator): Steal 0.94 by 9M but wins appear only after 24M, with a burst of TRIP (18.90 per episode) and alarm_trips (12.67) while the penalty is off. Win ends at 0.07 over the last tenth (0.10 last 1M), timeout 0.90, below the 0.80 gate. The communicator sends 175.65 messages per episode (0.88 of steps), the thief 60.48.
- **2_hold** (WEAK; improving, gate-failed-cap, chatty-communicator): Win rises from 0.12 to 0.28, ep_len falls only from 195.08 to 171.57, timeout 0.72. Hold_steps rise from 26 to 106.81, so the hacker holds long, and TRIP falls from 5.48 to 0.07. The gate failed on win (0.28) and alarm_trips (0.75 vs 0.3).
- **3_hold_clean** (PARTIAL; improving, timeout-limited, gate-failed-cap, chatty-communicator): Win rises from 0.23 to 0.47 and alarm_trips fall from 0.38 to 0.13. Timeout is still 0.53 and hold_steps 95.41 of 144.64. The thief sends less (from 51.99 to 15.33 per episode) and the hacker stays quiet (about 0.3).
- **4_guard_still** (PARTIAL; improving, decoy-TRIP, catch-limited, gate-failed-cap): Win drops to 0.10 at the guard's arrival and then climbs steadily to 0.39 (last 1M), with caught 0.53, timeout 0.09 and steal 0.76. TRIP use rises from 0.00 to 0.20 per episode while alarm_trips stay near 0.11, which fits a decoy but is not proven here. The thief sends 5 to 22 messages per episode. This is the only gate-near guard stage in the batch (win needs 0.60).
- **5_guard_slow** (FAILED; collapse, timeout-limited, hold-until-timeout, gate-failed-cap): Win starts at 0.30, holds at about 0.3 for 6M, then slides to 0.04 by the end (last 1M 0.03). Timeout climbs from 0.10 to 0.47 and hold_steps from 36 to 109.81 of ep_len 136.81. TRIP falls from 0.07 to 0.00. The communicator rises to 130.13 messages per episode.
- **6_one_hall_alarm** (FAILED; timeout-limited, hold-until-timeout, flat, gate-failed-cap): Win 0.00, timeout 0.55 and caught 0.45, hold_steps 127.40 of 146.43, steal 0.42. The thief sends 24 to 51 messages per episode (about 0.25 of steps at the end).
- **7_two_hall_alarms** (FAILED; timeout-limited, hold-until-timeout, flat, gate-failed-cap): Win 0.00 (0.0003 in the gate window), timeout 0.49 and caught 0.51, hold_steps 108.49 of 143.25. The hacker begins to send (0.17 to 10.94 per episode) and the thief sends about 49.
- **8_full** (WEAK; timeout-limited, improving, no-gate, chatty-communicator): Win stays near 0 for 17M and then rises to 0.04 (last 1M 0.05), caught 0.71, timeout 0.24, steal 0.37. The hold length (hold_steps 70.72 over holds 0.82, about 86 steps) is long and TRIP is 0.04.

**Evaluation:** Baseline is the only good map (win 0.80, steps to win 74.11). On the 7 other maps, win is 0.00 to 0.06 (mean 0.01), with caught 0.60 to 0.97 and timeouts up to 0.35. The thief sends 6.80 to 45.42 messages per episode, the hacker 1.41 to 15.36, and the drop rate is 0.0. Mean hold length is 37.70 to 146.13 steps and TRIP count is 0.00 to 0.03.

Videos (decoded frame by frame; whole episodes only):

| Stage | Videos | Episodes | Win | Caught | Timeout | Painting stolen | Mean steps holding the painting's alarm | Timeouts with that alarm still held at the end | Timeouts with the thief already out |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1_steal_and_return | 9 | 18 | 0 | 0 | 18 | 16 | 124 of 201 | 13 of 18 | 1 of 18 |
| 2_hold | 3 | 7 | 2 | 0 | 5 | 7 | 90 of 194 | 2 of 5 | 0 of 5 |
| 3_hold_clean | 4 | 10 | 5 | 0 | 5 | 10 | 88 of 148 | 3 of 5 | 0 of 5 |
| 4_guard_still | 8 | 65 | 16 | 47 | 2 | 38 | 23 of 52 | 1 of 2 | 0 of 2 |
| 5_guard_slow | 4 | 18 | 5 | 9 | 4 | 8 | 33 of 96 | 1 of 4 | 0 of 4 |
| 6_one_hall_alarm | 4 | 12 | 0 | 5 | 7 | 5 | 45 of 125 | 3 of 7 | 1 of 7 |
| 7_two_hall_alarms | 4 | 9 | 0 | 3 | 6 | 2 | 36 of 180 | 2 of 6 | 1 of 6 |
| 8_full | 8 | 27 | 0 | 15 | 12 | 8 | 50 of 113 | 7 of 12 | 4 of 12 |


### 5.7 Ablation: memoryless ground agents (MAPPO, 1 seed)

Findings for the three one-seed ablations (memoryless, no alarm penalty, single exit reward):


- Only one of the three ablations learned a working heist. No alarm penalty reaches win 0.97 in 3_hold_clean and 0.40 in 8_full (last 1M); the memoryless run and the single-exit-reward run have 0.00 wins in all 8 stages and on all 8 evaluation maps.
- Configs match the descriptions. Memoryless: use_rnn is [false, false, true] in all 8 stages (thief and hacker no GRU, communicator GRU, critic GRU). No alarm penalty: rewards.alarm_triggered is 0 in all 8 stages. Single exit: step_cost 0, shaping_scale 0, and every reward but win (+1) is 0 in all 8 stages.
- Data oddity to flag: the no-alarm-penalty run keeps the stage gates win>=0.9 with alarm_trips<=0.3 (stage 2) and <=0.2 (stage 3). With the penalty at 0 those trip limits cannot be met (last 1M alarm_trips 3.12 and 2.35), so stage 3 ran its full 15M even though win was 0.90 by 3 to 4.5M. No gate passed in any of the three runs.
- Stage 1 and stage 2 of the no-alarm run have the same env (penalty 0, no guard). Stage 1 got win 0.00 in 30M steps with steal 0.96, then stage 2 reached win 0.72 in 10M. So the exit got learned late, not because of a reward change; the other two runs' stage 1 also gave win 0.00.
- Single exit reward: nothing was learned. Entropy stays 6.37 to 6.46 in every stage, steal is at most 0.01 (0.00 from stage 4 on), and numbers such as caught 0.89 and ep_len 78 in stages 7 and 8 are just random-play behaviour under each stage's env. Messages are close to uniform over all types (comm_sent about 185 per episode in the guard-free stages).
- Memoryless vs recurrent: the memoryless team steals as well as the others (steal 0.94 to 0.96 in stages 1 to 3), but hold_steps are 178.48 (stage 2) and 181.68 (stage 3) of ~205 steps, against 5.98 in the no-alarm recurrent run at the same stage. It looks like the hacker keeps holding until the episode ends and never releases to go to the exit, so wins stay 0.00. This is a likely reading, not something the digest proves.
- With the guard on, all three runs are catch-limited, but in different ways: memoryless 0.93 caught (steal 0.28), single exit 0.89 caught (random play), no alarm penalty 0.55 caught (steal 0.61). Hacker catches while holding are 0.10 to 0.12 of episodes in memoryless 8_full.
- Stage 4_guard_still in the no-alarm run is a shock then slow recovery: win falls from 0.96 to 0.01, caught reaches 0.96, and the win only rises again in the last 2.5M (0.09; 0.17 last 1M). The single-exit run's stage 4 gate also has caught <= 0.20 (the brief's table says 0.35); this does not change the outcome.
- Evaluation: the no-alarm run wins 0.75 on baseline and 0.62 on eval_rand_511533_no_alarms but only 0.29 on eval_no_alarms and 0.03 on eval_rand_232090_two_alarms. The other two runs win 0.00 on every map. Single-exit unshaped return is exactly 0.00 on all maps (no win ever).

**Extra questions**

1. Memoryless: does it still learn steal and exit?
   - Steal yes, exit no. Steal 0.95 (stage 1, last 3M), 0.95 (stage 2, last 1M) and 0.96 (stage 3); win 0.01, 0.00 and 0.00 in the last 1M. It never wins in stages 4 to 8 either.
   - Differences from what a recurrent policy would show: (a) holding. Holds are about 1 per episode with 178.48 to 181.68 hold steps out of ~205 in stages 2 and 3, so the hacker holds nearly the whole episode; recurrent no-alarm MAPPO has 5.98 hold steps in stage 3. In 8_full, hold_steps are 56.36 in the last 1M with 0.98 holds. (b) Messages. In stages 1 to 3 the communicator sends about 185 messages per episode with each message type about 18 to 31 times, so it is not selecting messages by situation, and the thief sends 23.14 to 76.52 per episode with about 40% dropped. By 8_full the thief sends 40.67 per episode, hacker 9.49, communicator 96.27. Nothing in the digest shows ground agents acting on messages. (c) TRIP is 0.00 from stage 3 on. (d) Entropy rises again from stage 5 to 8 (3.75 to 4.70), i.e. the policy gets less sure instead of more.
2. No alarm penalty: alarm trips and catches.
   - Alarm_trips per episode in the last 1M: 3.12 (stage 2, gate 0.3), 2.35 (stage 3, gate 0.2), 0.41, 0.22, 0.21, 0.66 and 0.64 in stages 4 to 8. So the gates were missed by about 10 and 12 times. In the guard stages trips stay modest (stages 4 and 5 have no hall alarms, stage 6 up to one), but they grow to 0.64 in 8_full.
   - Catches: 8_full caught is 0.55 and win 0.40, versus standard MAPPO seeds 1, 3, 4 at 0.42, 0.42, 0.48 caught and 0.51, 0.54, 0.45 win (last 1M of 8_full), whose alarm_trips are 0.46, 0.56, 0.33. So trips are only slightly higher (0.64) but caught is about 0.07 to 0.13 higher. The clearest link is in stage 4: as alarm_trips rise 0.23 to 0.53, the share caught while the guard is searching rises from 0.17 to 0.63 and caught peaks at 0.96. In 8_full 0.21 to 0.25 of episodes are caught while the guard is searching.
3. Single exit: does anything get learned?
   - No. Steal never rises above 0.01 (max row 0.014 at 6 to 9M in stage 1), and it is 0.00 in stages 4 to 8 and on all eval maps. Win is 0.00 everywhere. Entropy is 6.46 in 8_full.
4. Hold length, messages and TRIP in 8_full (last 1M for holds; last 2.5M row for messages) and the evaluation:
   - Memoryless: holds 0.98, hold_steps 56.36 (about 57 per hold); eval mean_hold_length 21.29 to 128.52 (baseline 50.88). Messages per episode: thief 40.67, hacker 9.49, communicator 96.27. TRIP 0.00.
   - No alarm penalty: holds 0.85, hold_steps 22.87 (about 27 per hold); eval mean_hold_length 16.45 to 89.49 (baseline 17.86, longest on eval_two_alarms_avoidable). Messages: thief 4.47, hacker 0.17, communicator 65.11. TRIP 0.00 in 8_full, 0.00 on every eval map. TRIP is only used earlier (11.42 per episode in stage 1, peak 0.64 in stage 4).
   - Single exit: holds 0.30, hold_steps 0.60 (about 2 per hold); eval mean_hold_length 1.74 to 4.00. Messages: thief 29.61, hacker 29.17, communicator 70.94. TRIP 0.31 per episode (random noise, 0.01 to 0.56 per episode on eval maps, no wins).

#### curriculum/final/heist_mappo_memoryless/seed1

*Purpose:* Memoryless ablation of MAPPO: the thief's and hacker's actors have no GRU (use_rnn is [false, false, true], only the communicator keeps one), run through the final 8-stage curriculum with the full rewards, to test whether ground-agent memory matters.

**What happened:** The memoryless team learns to steal in the guard-free stages (steal 0.94 to 0.96) but never learns to exit, so it has 0.00 wins in every stage and on all 8 evaluation maps. The hacker holds the alarm for about 180 of 205 steps and the episode times out; once the guard is on, the team is mostly caught (0.93 caught in 8_full).

| Stage | Steps (M) | Gate | Win | Caught | Timeout | Steal | Alarm trips | Hold steps | Episode steps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1_steal_and_return | 30.0 | not passed | 0.01 | 0.00 | 0.99 | 0.94 | 7.12 | 41.8 | 205.9 |
| 2_hold | 10.0 | not passed | 0.00 | 0.00 | 1.00 | 0.95 | 0.29 | 178.5 | 205.5 |
| 3_hold_clean | 15.0 | not passed | 0.00 | 0.00 | 1.00 | 0.96 | 0.06 | 181.7 | 205.3 |
| 4_guard_still | 25.0 | not passed | 0.00 | 0.88 | 0.12 | 0.67 | 0.01 | 53.4 | 75.7 |
| 5_guard_slow | 15.0 | not passed | 0.00 | 0.58 | 0.42 | 0.24 | 0.00 | 100.3 | 135.3 |
| 6_one_hall_alarm | 15.0 | not passed | 0.00 | 0.72 | 0.28 | 0.31 | 0.08 | 93.9 | 126.4 |
| 7_two_hall_alarms | 15.0 | not passed | 0.00 | 0.92 | 0.08 | 0.21 | 0.41 | 71.6 | 98.8 |
| 8_full | 24.9 | none | 0.00 | 0.93 | 0.07 | 0.28 | 0.41 | 56.4 | 103.9 |

Win, caught, timeout and steal are shares of episodes over the stage's last 1M steps.

- **1_steal_and_return** (FAILED; steals-never-exits, hold-until-timeout, TRIP-noise, alarm-sloppy, gate-failed-cap, flat): Steal rises from 0.01 (first 3M) to 0.95 (last 3M) and timeouts stay at 1.00 in every row; win never gets above 0.00 (0.01 last 1M). The alarm penalty is 0 here, so alarm_trips stay high (17.18 per episode at 9 to 12M, 7.12 in the last 1M) and hacker TRIP is 28.31 per episode in the last 1M. Holds per episode are 11.47 with 41.81 hold steps in the last 1M. Entropy only falls from 6.17 to 5.06 and the gate (win 0.8) fails at the 30M cap.
- **2_hold** (FAILED; steals-never-exits, hold-until-timeout, timeout-limited, gate-failed-cap, flat): The alarm penalty -0.125 turns on and alarm_trips fall from 7.12 at the end of stage 1 to 1.59 in the first 1M and 0.29 in the last 1M (the trip part of the gate passes). TRIP falls from 7.86 to 0.11. The hacker now holds about once per episode for 178.48 of 205.45 steps, steal stays at 0.95 and win stays 0.00, so every episode times out.
- **3_hold_clean** (FAILED; steals-never-exits, hold-until-timeout, timeout-limited, gate-failed-cap, flat): With the penalty at -0.5 alarm_trips drop to 0.06 and TRIP to 0.00, yet the picture is the same: steal 0.96, hold_steps 181.68 of 205.26 steps, timeout 1.00, win 0.00. Return keeps creeping up (-0.45 to 0.04) as shaping rises from 0.67 to 0.77, so the team gets further along the route but never uses EXIT with both agents. Entropy drops from 4.07 to 3.28.
- **4_guard_still** (FAILED; catch-limited, shock, flat, gate-failed-cap): The guard comes on and the episode flips from 1.00 timeout to 0.85 caught in the first 2.5M (caught 0.88 in the last 1M, timeout 0.12). Episodes shorten to about 75 steps. Steal recovers slowly from 0.25 to 0.67 but the thief is caught more often while carrying (thief_caught_carrying 0.12 to 0.58 of episodes), so win stays 0.00. The thief sends 5.88 messages per episode at the end, down from 16.60.
- **5_guard_slow** (FAILED; catch-limited, timeout-limited, flat, gate-failed-cap): Guard patrols and the steal reward goes to 0. Steal falls from 0.67 to 0.18 in the first 1.5M (0.24 in the last 1M), caught is 0.64 to 0.58 and timeout 0.36 to 0.42. The hacker is caught while holding in 0.14 to 0.19 of episodes (hacker_caught_holding), a big part of its 0.31 to 0.37 total catches. Win is 0.00 all stage and thief_sent is high (84.28 to 104.51 per episode).
- **6_one_hall_alarm** (FAILED; catch-limited, declining, gate-failed-cap): Caught climbs from 0.47 to 0.70 inside the stage and timeouts fall from 0.53 to 0.30; the thief is the main catch (0.28 to 0.51 of episodes). Steal rises only from 0.14 to 0.30, alarm_trips stay tiny (0.01 to 0.08) and TRIP is 0.00. Win is 0.00 all stage.
- **7_two_hall_alarms** (FAILED; catch-limited, declining, alarm-sloppy, gate-failed-cap): Caught keeps rising from 0.66 to 0.92 and timeout drops from 0.34 to 0.08, so the timeout part of the gate passes while win stays 0.00. alarm_trips rise from 0.14 to 0.43 per episode and the share of episodes caught while the guard is searching rises from 0.07 to 0.25. Steal is flat at about 0.21 and episodes shorten from 134 to 97 steps.
- **8_full** (FAILED; catch-limited, flat, no-gate): Nothing changes over 25M steps: caught is about 0.93 throughout (0.92 at the end), timeout 0.07 to 0.08, steal 0.22 to 0.28, win 0.00 in every row. alarm_trips stay near 0.4 per episode (0.43 to 0.39), holds are about 1 per episode and hold_steps 63.37 to 59.36. Entropy rises from 4.26 to 4.67, so the policy is getting more random, not less.

**Evaluation:** Win is 0.00 on all 8 maps; caught is 0.77 to 0.99 (0.99 on eval_rand_678681_one_alarm) and timeout is 0.01 to 0.23. Steal is 0.77 on eval_rand_511533_no_alarms and 0.61 on baseline but 0.00 or 0.01 on most of the other maps. Hold length is 21.29 to 128.52 steps, TRIP count is 0.00 to 0.01 and the communicator drop rate is 0.18 to 0.25; unshaped return is -1.63 to -1.82.

Videos (decoded frame by frame; whole episodes only):

| Stage | Videos | Episodes | Win | Caught | Timeout | Painting stolen | Mean steps holding the painting's alarm | Timeouts with that alarm still held at the end | Timeouts with the thief already out |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1_steal_and_return | 9 | 17 | 0 | 0 | 17 | 13 | 45 of 204 | 2 of 17 | 0 of 17 |
| 2_hold | 3 | 5 | 0 | 0 | 5 | 5 | 209 of 227 | 5 of 5 | 1 of 5 |
| 3_hold_clean | 4 | 7 | 0 | 0 | 7 | 7 | 199 of 220 | 7 of 7 | 3 of 7 |
| 4_guard_still | 8 | 53 | 0 | 49 | 4 | 24 | 36 of 57 | 4 of 4 | 1 of 4 |
| 5_guard_slow | 4 | 13 | 0 | 8 | 5 | 1 | 116 of 148 | 5 of 5 | 0 of 5 |
| 6_one_hall_alarm | 4 | 12 | 0 | 7 | 5 | 3 | 49 of 136 | 1 of 5 | 0 of 5 |
| 7_two_hall_alarms | 4 | 23 | 0 | 22 | 1 | 5 | 24 of 70 | 0 of 1 | 0 of 1 |
| 8_full | 8 | 31 | 0 | 27 | 4 | 14 | 48 of 107 | 2 of 4 | 1 of 4 |


### 5.8 Ablation: no alarm penalty (MAPPO, 1 seed)

#### curriculum/final_no_alarm_penalty/heist_mappo/seed1

*Purpose:* MAPPO ablation with the thief's alarm penalty set to 0 (rewards.alarm_triggered is 0 in every stage's env line), run through the final 8-stage curriculum, to see what the -0.125 and -0.5 alarm penalties add.

**What happened:** With no penalty the team still learns the full heist without the guard (win 0.97 in 3_hold_clean) but alarm trips stay at 2 to 3 per episode, and once the guard is on it only reaches 0.40 win in 8_full (0.55 caught). No stage gate passed, partly because the alarm_trips gates (0.3 and 0.2) cannot be met when trips cost nothing.

| Stage | Steps (M) | Gate | Win | Caught | Timeout | Steal | Alarm trips | Hold steps | Episode steps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1_steal_and_return | 30.0 | not passed | 0.00 | 0.00 | 1.00 | 0.96 | 11.69 | 41.0 | 206.9 |
| 2_hold | 10.0 | not passed | 0.72 | 0.00 | 0.28 | 0.87 | 3.11 | 16.6 | 121.7 |
| 3_hold_clean | 15.0 | not passed | 0.96 | 0.00 | 0.04 | 0.99 | 2.35 | 6.0 | 65.9 |
| 4_guard_still | 25.0 | not passed | 0.17 | 0.79 | 0.04 | 0.65 | 0.41 | 27.5 | 68.0 |
| 5_guard_slow | 15.0 | not passed | 0.28 | 0.62 | 0.10 | 0.63 | 0.22 | 34.1 | 82.4 |
| 6_one_hall_alarm | 15.0 | not passed | 0.11 | 0.55 | 0.34 | 0.51 | 0.21 | 85.2 | 114.6 |
| 7_two_hall_alarms | 15.0 | not passed | 0.32 | 0.61 | 0.07 | 0.54 | 0.66 | 28.6 | 70.8 |
| 8_full | 25.0 | none | 0.40 | 0.55 | 0.05 | 0.61 | 0.64 | 22.9 | 66.1 |

Win, caught, timeout and steal are shares of episodes over the stage's last 1M steps.

- **1_steal_and_return** (FAILED; steals-never-exits, TRIP-noise, alarm-sloppy, gate-failed-cap): Steal rises from 0.13 to 0.96 but win is 0.00 and timeout 1.00 in every row. With no penalty the thief trips alarms 11.69 times and the hacker TRIPs 11.42 times per episode in the last 1M (peak alarm_trips 14.96 at 24 to 27M). Holds are 14.24 per episode with only 41.02 hold steps, so the hacker holds briefly and often. The gate (win 0.8) fails at the 30M cap.
- **2_hold** (PARTIAL; improving, alarm-sloppy, gate-failed-cap): The env is identical to stage 1 (penalty still 0), and the team now learns to exit: win goes 0.00 to 0.72 (first wins at 2 to 3M, 0.04), timeout 1.00 to 0.28 and ep_len 205 to 122. alarm_trips fall from 11.01 to 3.12 and TRIP from 7.74 to 0.63, apparently just because they waste steps. Thief messages drop from 62.50 to 4.53 and the communicator sends GO_EXIT to the thief a lot (c_exit_T 76.49 at 7 to 8M). The gate fails (win 0.72 below 0.9, trips 3.12 above 0.3).
- **3_hold_clean** (LEARNED; improving, alarm-sloppy, quiet-ground, gate-failed-cap): Win rises from 0.79 to 0.96 and timeout falls from 0.21 to 0.04, with ep_len from 106 to 66. Win reached 0.90 by the 3 to 4.5M row, but alarm_trips stay about 2.0 to 2.6 per episode (2.35 last 1M, gate 0.2), so the gate cannot pass and the stage trains the full 15M. Ground agents are almost silent (thief 0.94 and hacker 0.63 messages per episode at the end) while the communicator sends 62.57; hold_steps are only 5.98.
- **4_guard_still** (WEAK; shock, catch-limited, alarm-sloppy, TRIP-noise, gate-failed-cap): Win collapses from 0.96 to 0.01 in the first 2.5M (caught 0.55, timeout 0.44) and stays near 0.00 until 22.5M; caught peaks at 0.96 from 17.5 to 22.5M. As alarm_trips rise from 0.23 to 0.53 (no penalty), the share of episodes caught while the guard is searching rises from 0.17 to 0.63, and hacker TRIP climbs to 0.64 per episode while wins are near 0. In the final 2.5M win appears (0.09; 0.17 last 1M) and caught falls to 0.84; the gate (win 0.6) fails.
- **5_guard_slow** (WEAK; improving, catch-limited, gate-failed-cap): After the guard patrols and the steal reward goes to 0, win dips from 0.07 to 0.01 then recovers to 0.28 (last 1M 0.28). Steal rebuilds from 0.05 to 0.63 and ep_len falls from 142 to 82. Caught stays high at 0.72 to 0.63 while alarm_trips are 0.22 per episode at the end. Ground messages fall (thief_sent 57.54 to 10.36).
- **6_one_hall_alarm** (WEAK; declining, timeout-limited, hold-until-timeout, gate-failed-cap): Win starts at 0.19 and drifts down to 0.12 (0.11 last 1M) while timeouts climb from 0.13 to 0.33. hold_steps almost double from 43.96 to 83.39 (about 0.74 of ep_len 114.61 in the last 1M), so the hacker holds longer instead of finishing. Caught falls from 0.68 to 0.55, steal stays near 0.5 and alarm_trips go from 0.43 to 0.22.
- **7_two_hall_alarms** (PARTIAL; improving, catch-limited, alarm-sloppy, gate-failed-cap): Win climbs from 0.07 to 0.32 and timeout falls from 0.37 to 0.07; hold_steps fall from 98.25 to 30.91. Caught stays about 0.56 to 0.68 (0.61 last 1M). alarm_trips double from 0.34 to 0.66 and the share caught while the guard is searching rises from 0.16 to 0.26. The win gate (0.5) is not reached.
- **8_full** (PARTIAL; improving, catch-limited, alarm-sloppy, quiet-ground, no-gate): Win rises slowly from 0.30 to 0.38 (0.40 last 1M) with caught 0.62 to 0.55 and timeout 0.08 to 0.06. alarm_trips stay about 0.6 per episode (0.64 last 1M). The ground agents almost never send (thief 4.47, hacker 0.17 messages per episode in the last 2.5M) and the communicator sends 65.11; hacker TRIP is 0.00 per episode.

**Evaluation:** Win ranges from 0.75 on baseline and 0.62 on eval_rand_511533_no_alarms down to 0.23 on eval_two_alarms_avoidable and 0.03 on eval_rand_232090_two_alarms (timeout 0.42, steal 0.07). eval_no_alarms (0 hall alarms) only wins 0.29 with 0.70 caught, and alarm_trips are 0.04 on baseline up to 1.23 on eval_two_alarms_avoidable. TRIP count is 0.00 on every map, hold length is 16.45 to 89.49 steps and unshaped return is -1.71 to 0.31.

Videos (decoded frame by frame; whole episodes only):

| Stage | Videos | Episodes | Win | Caught | Timeout | Painting stolen | Mean steps holding the painting's alarm | Timeouts with that alarm still held at the end | Timeouts with the thief already out |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1_steal_and_return | 9 | 17 | 0 | 0 | 17 | 16 | 69 of 204 | 6 of 17 | 0 of 17 |
| 2_hold | 3 | 7 | 5 | 0 | 2 | 7 | 16 of 126 | 0 of 2 | 0 of 2 |
| 3_hold_clean | 4 | 25 | 24 | 0 | 1 | 24 | 6 of 70 | 0 of 1 | 0 of 1 |
| 4_guard_still | 8 | 31 | 0 | 23 | 8 | 13 | 72 of 112 | 5 of 8 | 0 of 8 |
| 5_guard_slow | 4 | 19 | 1 | 16 | 2 | 6 | 44 of 91 | 2 of 2 | 0 of 2 |
| 6_one_hall_alarm | 4 | 17 | 2 | 11 | 4 | 6 | 22 of 98 | 0 of 4 | 0 of 4 |
| 7_two_hall_alarms | 4 | 22 | 2 | 19 | 1 | 7 | 23 of 72 | 0 of 1 | 0 of 1 |
| 8_full | 8 | 58 | 16 | 38 | 4 | 29 | 19 of 58 | 0 of 4 | 1 of 4 |


### 5.9 Ablation: single exit reward (MAPPO, 1 seed)

#### curriculum/final_single_exit_reward/heist_mappo/seed1

*Purpose:* MAPPO ablation with a single exit reward: only the +1 for a win is kept, and step cost, steal reward, shaping, caught, timeout, early exit and alarm penalty are all 0 (confirmed in every stage's env line), through the final 8-stage curriculum.

**What happened:** Nothing was learned. Win is 0.00 in all 8 stages and on all evaluation maps, steal stays at 0.00 to 0.01, and entropy stays at 6.46 from stage 1 to stage 8, so the policy is still close to random. The only visible change across stages is the environment itself: once the guard is on, about 0.7 to 0.9 of episodes end caught.

| Stage | Steps (M) | Gate | Win | Caught | Timeout | Steal | Alarm trips | Hold steps | Episode steps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1_steal_and_return | 30.0 | not passed | 0.00 | 0.00 | 1.00 | 0.00 | 1.78 | 4.7 | 206.9 |
| 2_hold | 10.0 | not passed | 0.00 | 0.00 | 1.00 | 0.00 | 1.05 | 2.2 | 205.5 |
| 3_hold_clean | 15.0 | not passed | 0.00 | 0.00 | 1.00 | 0.00 | 1.15 | 2.4 | 205.3 |
| 4_guard_still | 25.0 | not passed | 0.00 | 0.71 | 0.29 | 0.00 | 0.31 | 0.3 | 124.1 |
| 5_guard_slow | 15.0 | not passed | 0.00 | 0.76 | 0.24 | 0.00 | 0.21 | 0.3 | 119.0 |
| 6_one_hall_alarm | 15.0 | not passed | 0.00 | 0.83 | 0.17 | 0.00 | 0.42 | 0.5 | 96.5 |
| 7_two_hall_alarms | 15.0 | not passed | 0.00 | 0.89 | 0.11 | 0.00 | 0.63 | 0.6 | 78.3 |
| 8_full | 24.9 | none | 0.00 | 0.88 | 0.12 | 0.00 | 0.65 | 0.6 | 78.1 |

Win, caught, timeout and steal are shares of episodes over the stage's last 1M steps.

- **1_steal_and_return** (FAILED; never-steals, flat, TRIP-noise, chatty-communicator, gate-failed-cap): Steal is 0.01 at most (0.00 last 1M) and entropy moves only from 6.37 to 6.45, so the policy stays near uniform. Every message type is sent about 20 to 25 times per episode (comm_sent about 185 of 205 steps, thief_sent about 77, hacker_sent about 72 to 76). Random alarm trips (1.78 per episode in the last 1M) and TRIP (2.47) stay noisy.
- **2_hold** (FAILED; never-steals, flat, TRIP-noise, chatty-communicator, gate-failed-cap): Same as stage 1: win 0.00, timeout 1.00, steal 0.00 and entropy 6.45 to 6.46. TRIP falls from 2.21 to 1.20 per episode and holds are 1.13 per episode with 2.23 hold steps, so the hacker holds for about 2 steps at a time. Messages stay near 77 (thief) and 75 (hacker) per episode.
- **3_hold_clean** (FAILED; never-steals, flat, TRIP-noise, chatty-communicator, gate-failed-cap): Every column is flat: steal 0.00, timeout 1.00, holds 1.21 with 2.37 hold steps, TRIP 1.18 and entropy 6.46. Alarm penalties are still 0, so alarm_trips stay at 1.15 per episode and the gate (win 0.9, trips 0.2) is far out of reach.
- **4_guard_still** (FAILED; catch-limited, never-steals, flat, chatty-communicator, gate-failed-cap): The guard comes on and random play is caught in 0.72 of episodes (0.71 last 1M), timeout 0.29, ep_len about 124. Both ground agents are caught about equally (thief 0.38, hacker 0.34), and steal and win are 0.00 in every row. This run's stage 4 gate also requires caught at most 0.20 (the brief says 0.35), which random play misses by a wide margin.
- **5_guard_slow** (FAILED; catch-limited, never-steals, flat, gate-failed-cap): With patrol on, caught is 0.78 and timeout 0.22, drifting to 0.76 and 0.24. Episodes last 114 to 119 steps. Nothing is learned (steal 0.00, entropy 6.46) and messages fall to about 43 per ground agent per episode because episodes are shorter.
- **6_one_hall_alarm** (FAILED; catch-limited, never-steals, flat, gate-failed-cap): One hall alarm allowed: caught 0.84 to 0.83, timeout 0.17 and ep_len about 96. alarm_trips rise to 0.43 per episode (random walking) and 0.29 of all episodes are caught while the guard is searching. Win and steal remain 0.00.
- **7_two_hall_alarms** (FAILED; catch-limited, never-steals, flat, gate-failed-cap): Caught 0.89, timeout 0.11, ep_len about 78 and alarm_trips 0.63 per episode, all flat through the stage. The timeout part of this gate (at most 0.15) passes by chance (0.11) but win is 0.00, so the stage runs to its cap.
- **8_full** (FAILED; catch-limited, never-steals, flat, no-gate): Identical to stage 7: caught 0.89 at both the start and the end, timeout 0.11, ep_len 78.45 to 78.89, steal 0.00 and entropy 6.46 throughout 25M steps. TRIP is 0.32 per episode (0.31 in the last 1M), which is random action noise and not a deliberate decoy.

**Evaluation:** Win is 0.00 and steal is 0.00 on all 8 maps, with caught 0.50 to 0.99 (0.99 on eval_two_alarms_avoidable) and timeout 0.01 to 0.50. Unshaped return is 0.00 everywhere, as expected since no win ever happens. Ground agents send about 18 to 60 messages per episode with a communicator drop rate of 0.37 to 0.38 on every map, matching a random policy; hold length is only 1.74 to 4.00 steps and TRIP count 0.01 to 0.56.

Videos (decoded frame by frame; whole episodes only):

| Stage | Videos | Episodes | Win | Caught | Timeout | Painting stolen | Mean steps holding the painting's alarm | Timeouts with that alarm still held at the end | Timeouts with the thief already out |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1_steal_and_return | 9 | 17 | 0 | 0 | 17 | 0 | 3 of 204 | 1 of 17 | 0 of 17 |
| 2_hold | 3 | 5 | 0 | 0 | 5 | 0 | 10 of 227 | 0 of 5 | 0 of 5 |
| 3_hold_clean | 4 | 7 | 0 | 0 | 7 | 0 | 5 of 220 | 0 of 7 | 0 of 7 |
| 4_guard_still | 8 | 28 | 0 | 20 | 8 | 0 | 0 of 114 | 0 of 8 | 0 of 8 |
| 5_guard_slow | 4 | 9 | 0 | 3 | 6 | 0 | 0 of 164 | 0 of 6 | 0 of 6 |
| 6_one_hall_alarm | 4 | 21 | 0 | 19 | 2 | 0 | 0 of 85 | 0 of 2 | 0 of 2 |
| 7_two_hall_alarms | 4 | 20 | 0 | 17 | 3 | 0 | 0 of 86 | 0 of 3 | 0 of 3 |
| 8_full | 8 | 40 | 0 | 36 | 4 | 0 | 0 of 84 | 0 of 4 | 0 of 4 |


## 6. Tags and data notes

Tags used in the stage lines:

| Tag | Meaning |
| --- | --- |
| `never-steals` | The steal rate stays near 0 |
| `steals-never-exits` | The steal rate is high but wins are near 0 and timeouts high: the team takes the painting and does not get both agents out |
| `hold-until-timeout` | The hacker holds for a large share of the episode and timeouts are high |
| `catch-limited`, `timeout-limited` | Most losses are catches, or timeouts |
| `alarm-sloppy` | Alarm trips well above the stage's gate, or above about 0.5 per episode |
| `improving`, `flat`, `declining` | The win trend inside the stage |
| `collapse`, `collapse-recovered` | Wins fall sharply inside the stage, and whether they come back |
| `shock-recovered` | The stage starts far below where the last one ended, then recovers |
| `gate-passed`, `gate-failed-cap`, `no-gate` | The stage's gate passed, the stage hit its step cap without passing, or it has no gate |
| `decoy-TRIP`, `TRIP-noise` | TRIP is used alongside wins, or used with no sign it helps |
| `chatty-communicator`, `quiet-ground` | The communicator sends on most steps; the ground agents send under 1 message per episode |

Data notes:

- A stage's table row is the mean over the last 1M steps of that stage's `results.csv`. Each log row is itself a mean over the episodes that ended in one logging interval, and the rows are averaged without weights.
- "Steps (M)" is the stage's own step count (from `gate.json`), not the total so far. The 8 stages of a final run add up to 150M.
- `mean_episode_returns` in `results.csv` (the digests' `return` column) is the sum over the three agents, so it is about 3 times one agent's return.
- Evaluation returns use each run's own rewards (catch -1.5, timeout -2 from stage 5 on), so the unshaped return of the single-exit-reward run (all rewards 0 except the win) is not comparable with the others.
- "Steps to win" in `summary.csv` is the mean of each seed's per-map means, so a seed with one win counts as much as a seed with a thousand. Over all winning evaluation episodes pooled, a win takes 65 steps for MAPPO, 83 for IPPO and 104 for no communication.
- "Hold length" in `summary.csv` covers every episode, including the ones where the hacker holds until a timeout. The medians in section 2 are for winning episodes only.
- Seeds 1 to 3 of MAPPO, the no-communication and full-duplex runs, the memoryless and no-alarm-penalty runs and IPPO seeds 1 to 3 ran on Ethan's PC; MAA2C, IA2C, MAPPO and IPPO seeds 4 and 5 and the single-exit-reward run ran on Aiden's.
- Five archived logs have column names padded with spaces (`nine_stage_slow_guard_v1` stages 2, 6 and 9, `eight_stage_still_guard_v1` stage 8, and `baseline/heist_mappo/2026-11-24_17-21-44_default_seed1`). No final-run log has this. The tables here strip the spaces.
