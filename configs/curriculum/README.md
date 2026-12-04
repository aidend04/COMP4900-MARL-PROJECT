# Final runs

Every run uses a `final*.yaml` curriculum from scratch: 150M steps a seed, 8 stages. Old trial curricula are in `_archive/`.

## Run list

Each PC runs its list top to bottom with its queue script (`queue_ethan.ps1`, `queue_aiden.ps1` in the repo root). The hours are estimates from earlier runs; IA2C and MAA2C have never run on random maps, so theirs is the least sure.

| PC | Id | Run | Config | Algorithm | Seed | Hours |
| --- | --- | --- | --- | --- | --- | --- |
| Ethan | E01 to E03 | MAPPO (main) | `final.yaml` | `heist_mappo` | 1, 2, 3 | 8.5 each |
| Ethan | E04 to E06 | No communication | `final_no_communication.yaml` | `heist_mappo` | 1, 2, 3 | 8.5 each |
| Ethan | E07 | Memoryless | `final.yaml` | `heist_mappo_memoryless` | 1 | 8.5 |
| Ethan | E08 | No alarm penalty | `final_no_alarm_penalty.yaml` | `heist_mappo` | 1 | 8.5 |
| Ethan | E09 to E11 | Full-duplex | `final_full_duplex.yaml` | `heist_mappo` | 1, 2, 3 | 8.5 each |
| Aiden | A08, A09 | MAPPO (main), extra seeds | `final.yaml` | `heist_mappo` | 4, 5 | 9.5 each |
| Aiden | A01, A03, A05 | MAA2C | `final.yaml` | `heist_maa2c` | 1, 2, 3 | 12 each |
| Aiden | A02, A04, A06 | IA2C | `final.yaml` | `heist_ia2c` | 1, 2, 3 | 12 each |
| Aiden | A07 | Single exit reward | `final_single_exit_reward.yaml` | `heist_mappo` | 1 | 9.5 |
| Ethan | E12 to E14 | IPPO | `final.yaml` | `heist_ippo` | 1, 2, 3 | 8.5 each |
| Aiden | A10, A11 | IPPO, extra seeds | `final.yaml` | `heist_ippo` | 4, 5 | 9.5 each |

Ethan's list is about 94 hours and Aiden's about 101. All runs are due Sunday Nov 29.

**IPPO added Sunday Nov 29.** IPPO is MAPPO with each agent's critic on its own history only (`critic.centralised: False`), the PPO counterpart of IA2C. Its runs go at the end of each list: about 25 more hours on Ethan's PC and 19 on Aiden's, so they end after the Sunday due date.

**Restarted Wednesday Nov 25 evening.** The first start (Tuesday Nov 24, 22:00) used a catch and a timeout of -1 each in `guard_still`. Two of the three MAPPO seeds learned there to hold the painting's alarm until the time limit and ended at 0% wins. Every `final*.yaml` except `final_single_exit_reward.yaml` now makes a timeout cost more than a catch in the guard stages (see the top of `final.yaml`), so every run starts again from scratch. The first start's outputs are in `outputs/_archive/curriculum/final_v1_equal_catch_timeout/`. From a Wednesday evening start, Ethan's list ends Sunday afternoon.

Since the restart, Aiden's PC runs MAPPO seeds 4 and 5 first (A08, A09), then MAA2C and IA2C one seed at a time, turn about.

## Before starting (both PCs)

1. `git pull` on `aiden/slow-guard-curriculum`, with nothing uncommitted (`git status` is clean). The queue prints the commit when it starts: both PCs must show the same one.
2. Pause Windows Update until Nov 30 and check the PC does not go to sleep. The queue keeps Windows awake while it runs, but it cannot stop an update's restart.
3. Close anything else that uses the GPU. Run nothing else on the PC: two training runs at once run out of Windows paging file.
4. Print the plan and read it: every run should say `not started`, none `CONFIG FILE MISSING`.

       powershell -ExecutionPolicy Bypass -File queue_ethan.ps1 -List

## Start

From the repo root, in a PowerShell window that stays open (Aiden: `queue_aiden.ps1`):

    powershell -ExecutionPolicy Bypass -File queue_ethan.ps1

For each run the queue trains the seed, prints every stage's steps, gate result and win rate, then evaluates the last stage with `configs/eval/final.yaml`. Nothing waits for a person between runs.

## Check in

Any time, in a second window. It only reads manifests and logs, so it is safe while a run trains:

    powershell -ExecutionPolicy Bypass -File queue_ethan.ps1 -List

It shows each run's status, the stages finished with one mark each (`P` gate passed, `f` gate failed, `-` no gate), the steps so far and the expected finish time. The queue's own log is `outputs\final-queue\queue_<pc>.log`, and each run's console output is in `outputs\final-queue\logs\`.

What to look at, and when:

| When | Look at | If it is bad |
| --- | --- | --- |
| Wed morning | E01: the first run ever made with `final.yaml`. `3_hold_clean` should end with wins well above 50% (the trial run ended stages 1 and 2 at 0% wins and stage 3 at 86%) | Stop Ethan's queue (below) before seeds 2 and 3 repeat it, and talk |
| Wed 22:00 | A01 and A02 are done: their evaluation win rates | If both are at 0%, drop their other seeds: put `A03`, `A04`, `A05`, `A06` in `outputs\final-queue\skip_aiden.txt` |
| Every morning and evening | The queue moved on to the next run, and its log has no `NOT FINISHED` or `EVALUATION FAILED` line | Read that run's log in `outputs\final-queue\logs\` |
| After every finished seed | Copy its `outputs\curriculum\<config>\<algorithm>\seed<k>\` folder and `outputs\eval\<config>\<algorithm>\seed<k>\` to the shared Drive | |

## Stop, skip, restart

- **Stop after the current run:** create an empty file `outputs\final-queue\STOP_ethan` (or `STOP_aiden`). Delete it before starting the queue again.
- **Stop now:** press Ctrl+C in the queue's window. The stage that was training is lost; the stages before it are kept.
- **Drop a run that has not started:** put its id on its own line in `outputs\final-queue\skip_ethan.txt` (or `skip_aiden.txt`).
- **After a crash, a power cut or a reboot:** start the same command again. Finished seeds are not trained or evaluated again. The seed that was cut short carries on from the start of the stage it was in, so at most that one stage is repeated.
- **A run that fails** is tried 3 times, then the queue moves on to the next run and writes `NOT FINISHED` in its log. Starting the queue again later retries it.

Do not edit a `final*.yaml` file once a seed has started with it: the driver refuses to resume a seed whose file changed. Do not commit while a queue is running on that PC, so every stage records the same commit.

## One run by hand

    python -m heist_env.curriculum --algorithm <algorithm> --config configs/curriculum/<config> --seeds <seeds>

Add `--dry-run` to print the plan without training. Evaluate a run's `8_full` folder with `configs/eval/final.yaml` (the command is at the top of each `final*.yaml`).

## What differs from the proposal

Say these in the report:

- MAPPO is the main algorithm (the backup gate); IA2C and MAA2C run as proposed, 3 seeds each.
- 3 seeds for most runs, not 5 (MAPPO gets 5 if A08 and A09 finish). The memoryless, no-alarm-penalty and single-exit-reward ablations have 1 seed, so no confidence interval.
- Training uses a curriculum, not the full config from scratch.
- The guard patrols at 0.1, not 0.5; from `guard_slow` on a catch costs -1.5, a timeout -2 and the steal pays 0. These `full`-stage values are now the defaults in `configs/env/heist.yaml`; stages 1 to 4 set the proposal's catch, timeout and steal (-1, -1, +0.5) themselves.
- A timeout costs more than a catch in the guard stages: in `guard_still` a catch is -0.5 and a timeout -1.5, from `guard_slow` on a catch is -1.5 and a timeout -2 (the proposal has -1 for both).
- No training map is forced to have an unavoidable hall alarm, and no evaluation map has one. `configs/eval/final.yaml` plays baseline and 7 maps. The spec's 6 maps are still in `heist_env/maps/` and `configs/eval/heist.yaml` still plays them, so a checkpoint can be played on them as a second result.
