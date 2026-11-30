# Run analysis: the archived early runs

These are the runs in outputs/_archive/, oldest group first: the single runs from before the curriculum, the trial curricula, and the first start of the final curriculum. The final runs, the summary, the tags and the data notes are in [run-analysis.md](run-analysis.md). Runs with one log get one bullet; curricula get a stage table made straight from the logs. The sentences were written by Claude Sonnet sub-agents from digests of the logs, so check a number against the log before quoting it.

The videos of the archived curricula (sections 3 and 4) were decoded frame by frame, the same way as the final runs' (section 4 of run-analysis.md): 480 videos, 1,851 whole episodes (560 wins, 699 caught, 592 timeouts). Each curriculum below that has a stage table and videos also has a Videos table under its stage notes. The single runs of sections 1 and 2 have no video table: most ran on the fixed baseline map, where the decoder cannot tell one episode from the next, and the rest were not decoded. One result to note for section 4: in the first start's guard_still stage, the videos of MAPPO seeds 2 and 3 hold 47 whole episodes with no win and 29 timeouts, 24 of them with the painting's alarm still held at the last frame; seed 1's hold 38 episodes with 19 wins and 2 timeouts.

## 1. Early single runs on the baseline map (before any curriculum)


Notes on dating: the baseline-4.3 folders carry no date in their names (they come first, before Nov 15, by their older config: no shaping/steal columns in the earliest ones). The other folders are dated by name. The env version changes over the period, which matters for reading the runs (see bullets 2 and 3).

**Key bullets**

- With the guard on, nothing in this batch ever won on the baseline map with sight radius 1, across the IA2C, MAA2C and MAPPO runs. The one MAPPO sight-1 guard-on run that stole (2026-11-18_18-38-01, steal 0.65) had the hacker holding 58.56 of 71.5 steps and ended with win 0.00. Every guard-on result at sight 1 is win 0.00 and caught 0.77 to 0.999 (IA2C matched 0.98, MAA2C matched 0.996, MAPPO hall-0 0.86).
- The only guard-on wins are with guard sight radius 0 (guard only sees its own cell): `seed1_alarm0.01_2026-11-15_19-05-15` reached 0.81 win at 30M, and `seed1_alarm0.01_2026-11-15_22-12-17` reached 0.95 at 46.7M (log stops there, 100M target). Same setup with entropy 0.001 (`seed1_alarm0.01_2026-11-16_08-50-09`) stole 0.83 but won 0.00. These wins are with alarm -0.01 and hacker holds 0.00, so the thief steals through the painting alarm; this is an older environment version, before the steal-needs-hold rule.
- Environment versions in this batch: (a) no steal reward, no shaping (first 4.3 runs); (b) shaping added, thief steals via the alarm with no hold (holds 0.00, alarm_trips about 1.0 per episode, e.g. MAPPO 2026-11-18_15-07-47 and _17-40-38); (c) steal-needs-hold rule, from about the MAPPO run 2026-11-18_18-38-01 (steal 0.65 with alarm_trips 0.00 and holds 0.97) and clearly in the `stealhold` MAPPO runs (Nov 20). This is inferred from the counters, not stated in the digests, and matters when comparing runs across Nov 18.
- The no-guard, no-alarm MAA2C debug runs (lr 3e-4, then 1e-4) steal in 0.65 to 1.00 of episodes but almost never win (timeout 1.00). Those runs are not stuck because of the guard.
- MAA2C is unstable even when it learns: 2026-11-17 runs peaked at win 0.43 (seed 1) and 0.94 (seed 2) and ended at 0.00 (before the n-step fix); after the fix, seed 1 reached 1.00 at 9-18M and ended 1.00 after a collapse-recovery, seed 2 reached 1.00 at 9-21M and collapsed to 0.00 for the last 9M (TRIP 8.14 and holds 11.61 per episode at the end). That collapse is reproducible (a second seed 2 run, 14-51-56, matches 12-20-49 almost exactly).
- MAPPO under the older steal-via-alarm env was clean: win 1.00 from 3-6M (15-07-47, seed 1), 15-18M (17-40-38, seed 2, alarm -0.125), 27-30M (08-58-10, seed 1, alarm -0.125, hall 0). Under the hold rule, no-guard MAPPO seed 1 won (win 1.00 from 6-9M) and seed 2 never stole (win 0.00, steal 0.00 for 30M, TRIP 1.28 per episode at the end): high seed variance.
- Many runs look like duplicates or partial runs and should not be counted as separate seeds: `maa2c 2026-11-17_09-01-43` and `..._10-52-38_..._ckpt` have identical tables; the `ckpt1m_seed1` digest appears twice (one nested); `alarm0.01_..._22-06-09` (0.85M steps), `alarm0.125_..._14-33-30_random_map` (1 row), and `14-45-03_..._log_every_update` (0.68M steps) are aborted starts; two MAPPO seed-1 hall-0 runs (20-02-10, 21-33-10) are near identical (caught 0.857 and 0.858). MAPPO `2026-11-24_17-21-44_default_seed1` has no outcome columns (7.8M steps), so it is UNKNOWN.
- Collapse into early exits is a repeated failure mode (win falls to 0 as every episode ends in 1 to 2 steps and early_exit approaches 1.0): maa2c noguard_noalarm 3e-4 (ep_len 1.0 at 18.6-20.7M), alarm0.01 ent0.001 (ep_len 1.94 at 17-23M), 4.3 maa2c 30M (ep_len 2.5 at 15-18M). The early-exit penalty is -2, so these are bad optima rather than noise.
- Entropy 0.01 vs 0.001: entropy 0.01 runs on the baseline map with sight 1 stay near the starting entropy (6.3 to 6.4) and learn nothing; the alarm0.01 pair is the only direct contrast and favours 0.01 (win 0.81 vs 0.00), but it is one seed each.
- The communicator is chatty whenever ep_len is at the limit: comm_sent is about 124 of 138 steps in the no-guard timeout runs (for example 2026-11-16_21-37-15, 2026-11-20_13-50-57), and about 25 messages in 28-step winning MAPPO episodes. Ground agents stay at 2 to 7 messages per episode when winning.

**Answers to the extra questions**

**1. Timeline (date order).**
- Before Nov 15 (baseline-4.3, undated): IA2C unshaped (`seed1`, `seed1_pe48_cuda`, `seed1_10m_pe48_cuda`): win 0.00, caught 0.58 to 0.70, timeout 0.28 to 0.42 in the last 1M. Shaped scale 0.01 (`seed1_shaped_pe48_cuda`, `seed1_shaped_v2_pe48_cuda`): win 0.00. Scale 0.05 with entropy 0.01 and v2/v3 (10M): the first signs of learning (v3: holds 0.73 and shaping 0.78), steal only without the alarm penalty (v2 0.21, v3 0.19 then lost). MAA2C v3, no alarm, grad clip 0.5: steal 0.60 at 10M and 0.44 at 30M with first wins (0.31).
- Nov 15: MAA2C with sight 1 or 0, entropy 0.01, alarm -0.25: win 0.00 (30M: 14-55-05, 18-50-43; 100M: 21-38-11). The alarm -0.01 / sight 0 runs started that evening: 19-05-15 won 0.81.
- Nov 16: alarm0.01 ent0.001 (08-50-09, win 0.00); alarm -0.125 sight 0 (10-48-06, steal 0.66, caught 1.00); matched IA2C vs MAA2C with guard (both win 0.00); random-map attempts (win 0.00); guard off with alarm on (21-37-15, steal 0.00, TRIP 8.93); guard off and alarm off (23-24-58: steals 0.99, collapses to early exit at 18.6-20.7M).
- Nov 17: lr 1e-4 no-guard no-alarm: steal 1.00; win peaks 0.21 (09-01-43), 0.43 (21-44-16 seed 1) and 0.94 (21-53-45 seed 2), all ending at 0.00.
- Nov 18: pace 1,1 runs (win 0.00); n-step fix reruns (seed 1 win 1.00 at the end, seed 2 collapses at 24M); first MAPPO runs (win 1.00 no guard); first MAPPO with guard (win 0.00, hold 58.56 steps).
- Nov 19: MAPPO guard on, no hall alarms, 3 runs: win 0.00, caught 0.86.
- Nov 20: MAPPO no guard: no hall alarms win at 27M; steal-needs-hold seed 1 wins from 6M, seed 2 never steals.
- Nov 24: MAPPO default seed 1 (no data, 7.8M steps).

**2. IA2C on the baseline map with the guard ("smoke run 1, passed Nov 11").** No IA2C run in this batch learned to win. All 13 IA2C digests here have win 0.00: the three 4.3 unshaped runs, `shaped_pe48_cuda` and `shaped_v2_pe48_cuda` (2M each), the two v2/v3 IA2C runs with alarm penalty on, `ia2c_3464b78d` (30M, caught 0.99), the matched run (30M, caught 0.98), and the v3 IA2C no-alarm runs (best steal 0.21 in `seed1_v2_k05_ent01_noalarm_10m`, with win 0.00). So the Nov 11 smoke pass is not visible in these digests: it was probably in a different folder or with a different environment (for example the `baseline-4.3` folder holds the pre-pass attempts, and a passing IA2C run may have been run later outside this batch). Flag it for the other batches.

**3. MAA2C vs IA2C, matched settings.**
- `matched_gc0-5_sg1` pair (guard on, sight 1, grad clip 0.5, alarm -0.25, 30M, seed 1): IA2C win 0.00, steal 0.00, caught 0.984 (folder 2026-11-16_19-08-35); MAA2C win 0.00, steal 0.00, caught 0.996 (2026-11-16_16-49-02). MAA2C was not better, and not meaningfully worse; both failed.
- 4.3 `v3_noalarm_clip_g1_10m` pair (guard on, sight 1, no alarm penalty, clip 0.5, shaping 0.05, 10M): IA2C win 0.00, steal 0.08, caught 0.92 (`heist_ia2c/seed1_v3_noalarm_clip_g1_10m`); MAA2C win 0.00, steal 0.60, caught 0.995 (`heist_maa2c/seed1_v3_noalarm_clip_g1_10m`). MAA2C stole far more. At 30M the MAA2C run reached win 0.31 and steal 0.44 (`seed1_v3_noalarm_clip_g1_30m`).
- So the digests show MAA2C ahead of IA2C on steal in the 4.3 pair and tied (both zero) in the matched pair. They do not show MAA2C doing worse than IA2C. The backup-gate evidence (MAA2C unstable, then MAPPO winning) rests on MAA2C's collapses and the MAPPO runs below, not on an IA2C win. The IA2C no-guard comparisons are missing from this batch.

**4. MAA2C failures (never stole or won).**
- Guard off, alarm on (`2026-11-16_21-37-15_noguard_gc0-5_sg1_seed1`): never stole (steal 0.00), timeout 1.00, hacker TRIP 8.93 and holds 9.76 per episode.
- Guard off, alarm off, lr 3e-4 (`2026-11-16_23-24-58_...`): stole 0.99 but win at most 0.03, then collapsed; at 18.6-20.7M every episode is a 1-step early exit.
- lr 1e-4, pre-fix, seed 2 (`2026-11-17_21-53-45_...seed2`): win 0.94 at 6-9M, then never stole again at the end (steal 0.00, TRIP 10.08, hold steps 29.64).
- lr 1e-4 post-fix seed 2 (`2026-11-18_12-20-49_...with_nstep_fix` and `14-51-56`): win 1.00 for 9-21M and then steal 0.00, TRIP about 8.1, hold steps about 26.6 (the hacker spams HOLD/TRIP and nobody steals).
- lr 1e-4 pre-fix seed 1 and the undated lr 1e-4 run: steal 1.00 and 0.84 but win 0.00 at the end, with all episodes timing out (138 steps).
- Guard on at sight 1: matched, pace 1,1 and alarm 0.15 runs: steal 0.00; the hacker holds and TRIPs but the thief never steals and the team is caught (0.90 to 0.996).

**5. MAPPO on the baseline map.**
- No guard, no alarm penalty, n-step fix (15-07-47, seed 1): win 0.53 in the first 3M, 1.00 from 3-6M and 1.00 in the last 1M. MAA2C (12-29-56, same settings and seed) won 0.74 at 6-9M and 1.00 at 9-18M with a collapse-recovery.
- No guard, alarm -0.125, hall 2, seed 2 (17-40-38): win 1.00 from 15-18M and in the last 1M. No guard, alarm -0.125, hall 0 (08-58-10): win 1.00 only at 27-30M (0.62 at 24-27M); steal 1.00 and timeouts 1.00 for 24M.
- No guard, steal-needs-hold: seed 1 (10-50-10) win 1.00 from 6-9M, holds 1.05 per episode; seed 2 (13-50-57) win 0.00 and steal 0.00 for 30M.
- Guard on: sight 1 with 2 hall alarms (18-38-01): win 0.00, steal 0.65, caught 0.77. Hall 0 (19-32-01, 20-02-10, 21-33-10): win 0.00, steal 0.00, caught 0.86. MAPPO with the guard did no better than MAA2C; its advantage is only in the guard-off runs, where it is faster and does not collapse.

**6. Effect of the n-step fix.**
- Seed 1: before fix (2026-11-17_21-44-16) win peaks 0.43 at 18-21M and ends 0.00, timeouts 1.00; after fix (2026-11-18_12-29-56) win reaches 0.74 at 6-9M, 1.00 at 9-18M, dips to 0.00 at 21-24M and ends 1.00; episodes shrink from 138 to 27.4 steps.
- Seed 2: before fix (2026-11-17_21-53-45) win peaks 0.94 at 6-9M, ends 0.00; after fix (2026-11-18_12-20-49 and 14-51-56) win is 0.999 at 6-9M, 1.00 until 18-21M, collapses to 0.00 by 24M and ends 0.00.
- The fix makes the winning phase longer and stable (about 9M steps at 1.00 instead of one noisy tenth), and one of two seeds ends with 1.00. It does not remove the late collapse in seed 2.

**7. First shaped run (baseline-4.3).**
- Learned nothing: `seed1_shaped_pe48_cuda` (scale 0.01; shaping total stays 0.237, win 0.00), `seed1_shaped_v2_pe48_cuda` (scale 0.01 plus steal 0.5; steal 0.00, shaping falls to 0.032).
- Learned something small: `seed1_v2_k05_ent01_10m` (scale 0.05, ent 0.01; shaping rises to 0.39 but steal 0.00, caught 0.99). `seed1_v3_k05_ent01_10m` (shaping 0.78, holds 0.73 per episode, steal 0.00). `seed1_v2_k05_ent01_noalarm_10m` stole in 0.21 of episodes through the alarm; `seed1_v3_k05_ent01_noalarm_10m` stole 0.19 at 6-7M then lost it.
- Best: MAA2C `seed1_v3_noalarm_clip_g1_10m` (steal 0.60, holds 0.88) and `_30m` (win 0.31 at the end). Win was reached in none of the IA2C 4.3 runs.

**Data problems to flag**
- Duplicates and aborted logs listed in the bullets above (11-17 pair with identical tables, nested ckpt1m_seed1, 0.85M, 1-row, 0.68M logs, and the all-empty MAPPO default log).
- Several runs stopped before their target (maa2c pace1-1 50m at 23.5M, alarm0.01 100M runs at 46.7M and 57.5M, noguard_noalarm at 20.7M, alarm0.15 at 23.3M), so "last 1M" is the last 1M of what was logged.
- `env.shaping_gamma=1.0` appears in several runs' overrides (up to Nov 17); the spec removed that key, so those runs used a shaping discount of 1.0 while later runs use gamma 0.999.

### Runs in baseline-4.3/

- **baseline-4.3/heist_ia2c/seed1** (FAILED; 2.0M steps; last 1M: win 0.00, caught 0.61, timeout 0.39). *Purpose:* The earliest IA2C smoke run on the baseline map with guard on (sight 1), n_steps 5, gamma 0.99, no shaping, 2M steps (task 4.3 era). *What happened:* Win is 0.00 throughout (no steal column exists). Caught is 0.69 in the first 0.2M and 0.61 in the last 1M, timeout 0.39, episodes about 96 steps and return -3.29. Alarm trips and holds drop to 0.00 after 0.4M, so the team stopped touching alarms. Entropy 5.65 vs 4.93 at the start, so it went up. *Tags:* never-steals, catch-limited, flat.

- **baseline-4.3/heist_ia2c/seed1_10m_pe48_cuda** (FAILED; 10.0M steps; last 1M: win 0.00, caught 0.58, timeout 0.42). *Purpose:* The same unshaped IA2C baseline-map run stretched to 10M steps with 48 parallel envs on the GPU, to see if more steps produce a win. *What happened:* Win is 0.00 in every tenth (no steal column). Caught is 0.60 in the first 1M and 0.58 in the last 1M, timeout 0.27 rising to 0.42, return -3.28. Alarm trips and holds are 0.00 after 1M, so no hacker action is used. Entropy 5.93 vs 5.62 at the start. *Tags:* never-steals, timeout-limited, flat.

- **baseline-4.3/heist_ia2c/seed1_pe48_cuda** (FAILED; 2.0M steps; last 1M: win 0.00, caught 0.70, timeout 0.28). *Purpose:* A 2M-step IA2C baseline-map run with 48 parallel envs on the GPU (no shaping), checking that the faster setup trains. *What happened:* Win is 0.00 in every row (no steal column). Early exits fall from 0.48 to 0.02, caught is 0.70 and timeout 0.28 in the last 1M, return -3.29. Alarm trips, TRIP and holds are 0.00 from 0.4M on. Entropy 5.28. *Tags:* never-steals, catch-limited, flat.

- **baseline-4.3/heist_ia2c/seed1_shaped_pe48_cuda** (FAILED; 2.0M steps; last 1M: win 0.00, caught 0.67, timeout 0.30). *Purpose:* The first shaped IA2C run: reward shaping at scale 0.01 added on the baseline map, 2M steps, 48 envs, to see if shaping gives a learning signal. *What happened:* Win is 0.00 in every row. The shaping total stays at 0.22-0.24 from the first rows to the last 1M (0.237), so the team makes no progress along the route. Caught is 0.67 and timeout 0.30 in the last 1M, episodes 80 steps, return -2.61. There is no steal column in this log, so stealing cannot be read directly; no holds or alarm trips after 0.6M. *Tags:* never-steals, catch-limited, flat.

- **baseline-4.3/heist_ia2c/seed1_shaped_v2_pe48_cuda** (FAILED; 2.0M steps; last 1M: win 0.00, caught 0.70, timeout 0.27, steal 0.00). *Purpose:* Shaped IA2C v2: shaping scale 0.01 plus a +0.5 steal reward, 2M steps on the baseline map, to see if the steal reward helps. *What happened:* Win and steal are 0.00 in every row. The shaping total falls from 0.056-0.061 at 0.2-0.6M to 0.017 in the last tenth (0.032 in the last 1M), so the agents move away from the route. Caught is 0.70 and timeout 0.27, episodes 77 steps, return -3.23. No holds or alarm trips after 0.4M. *Tags:* never-steals, catch-limited, flat.

- **baseline-4.3/heist_ia2c/seed1_v2_k05_ent01_10m** (FAILED; 10.0M steps; last 1M: win 0.00, caught 0.99, timeout 0.01, steal 0.00). *Purpose:* Shaped IA2C v2 with shaping scale raised to 0.05 and entropy 0.01, alarm -0.25, 10M steps on the baseline map. *What happened:* Win and steal are 0.00. Shaping falls to 0.10 at 1-2M and then climbs to 0.39-0.41 from 6M on, so the agents make progress along the route, but caught rises from 0.61 at 1-2M to 0.99 from 6M and episodes shorten from 84 to 42 steps. The hacker holds 0.007 times per episode in the last 1M. Entropy stays at 6.3, close to random, so the gain is small. *Tags:* never-steals, catch-limited, improving.

- **baseline-4.3/heist_ia2c/seed1_v2_k05_ent01_noalarm_10m** (FAILED; 10.0M steps; last 1M: win 0.00, caught 1.00, timeout 0.00, steal 0.21). *Purpose:* The v2, scale 0.05, entropy 0.01 IA2C run with the alarm penalty set to 0, to see if the alarm penalty is what blocks the steal. *What happened:* Steal is 0.00 until 5M and rises to 0.10 at 5-6M and 0.21 in the last 1M, but win is 0.00 and caught 0.999 with episodes about 25 steps. The thief trips 0.61 alarms per episode and the hacker never holds, so the steal is through the alarm with no hold. Shaping reaches 0.49 and return -1.29. This is better than the same setup with the alarm penalty on (steal 0.00). *Tags:* steals-then-caught, catch-limited, alarm-sloppy.

- **baseline-4.3/heist_ia2c/seed1_v3_k05_ent01_10m** (FAILED; 10.0M steps; last 1M: win 0.00, caught 0.98, timeout 0.02, steal 0.00). *Purpose:* Shaped IA2C v3 (shaping scale 0.05, entropy 0.01, alarm -0.25), 10M steps, after a shaping change that appears to reward starting a hold. *What happened:* Win and steal are 0.00. Shaping climbs from 0.22 at 1-2M to 0.78 in the last 1M, which is twice the v2 run (0.39). The hacker's holds rise from 0.00 to 0.73 per episode (1.46 hold steps) after 6M. Caught is 0.98 and episodes are 47 steps. The v3 shaping change is inferred from the hold counts and shaping totals; the digest does not state it. *Tags:* never-steals, catch-limited, improving.

- **baseline-4.3/heist_ia2c/seed1_v3_k05_ent01_noalarm_10m** (FAILED; 10.0M steps; last 1M: win 0.00, caught 0.85, timeout 0.15, steal 0.00). *Purpose:* The v3, scale 0.05, entropy 0.01 IA2C run with the alarm penalty at 0, 10M steps. *What happened:* Win is 0.00 throughout. Steal is 0.00 until 6M, 0.19 at 6-7M, 0.10 at 7-8M and 0.00 in the last 1M, while the hacker holds 0.26 times per episode (5.69 hold steps) at 6-7M and 0.00 at the end. Caught is 0.998 at 6-7M, then 0.73 at 7-8M and 0.85 in the last 1M with timeouts 0.15. Shaping peaks at 0.81 at 6-7M and falls to 0.37, so the progress was lost. *Tags:* never-steals, collapse, catch-limited.

- **baseline-4.3/heist_ia2c/seed1_v3_noalarm_clip_g1_10m** (FAILED; 10.0M steps; last 1M: win 0.00, caught 0.92, timeout 0.08, steal 0.08). *Purpose:* The IA2C counterpart of the best 4.3 MAA2C run: v3 shaping 0.05, no alarm penalty, grad clip 0.5, shaping discount 1.0, 10M steps. *What happened:* Win is 0.00. Steal is 0.00 until 6M and 0.04, 0.07, 0.00, 0.08 in the later tenths (0.079 in the last 1M). Caught is 0.92 and episodes 53 steps in the last 1M. The hacker holds 0.01 times per episode, and alarm trips are 0.23. Shaping oscillates between 0.01 and 0.66 across tenths, so the run is unstable. *Tags:* never-steals, catch-limited, flat.

- **baseline-4.3/heist_maa2c/seed1_v3_noalarm_clip_g1_10m** (FAILED; 10.0M steps; last 1M: win 0.00, caught 0.99, timeout 0.00, steal 0.60). *Purpose:* MAA2C with v3 shaping 0.05, no alarm penalty, grad clip 0.5, shaping discount 1.0, 10M steps on the baseline map, the first MAA2C comparison against IA2C. *What happened:* Steal is 0.30 at 3-4M and 0.60-0.65 from 4M on (0.60 in the last 1M), while win stays 0.00 and caught is 0.995. The hacker holds 0.88 times per episode for 18.36 hold steps and the thief trips only 0.02 alarms, so the steal now needs a hold and the hacker provides it. Episodes are about 35 steps and return 1.44. The guard catches the team in the 35 steps after the steal. *Tags:* steals-then-caught, catch-limited, improving.

- **baseline-4.3/heist_maa2c/seed1_v3_noalarm_clip_g1_30m** (PARTIAL; 29.9M steps; last 1M: win 0.31, caught 0.35, timeout 0.01, steal 0.44). *Purpose:* The 10M MAA2C v3 run extended to 30M steps to see if the steal turns into wins. *What happened:* Steal is 0.50 at 3-6M and 0.60 at 6-9M with caught 0.995, then falls to 0.26 at 9-12M. Early exits reach 0.96 at 15-18M (episodes 2.5 steps, return -5.43), then recover: win 0.04, 0.10, 0.18 and 0.29 over the last four tenths. In the last 1M win is 0.31, caught 0.35, early exit 0.34, steal 0.44, return 1.49. The hacker holds 0.45 times per episode (1.37 hold steps). Early exits are still 0.34, so the team is not yet reliable. *Tags:* steals-then-caught, collapse-recovered, improving.

### Runs in baseline/

- **baseline/heist_ia2c/2026-11-16_19-08-35_matched_gc0-5_sg1_seed1** (FAILED; 30.0M steps; last 1M: win 0.00, caught 0.98, timeout 0.02, steal 0.00). *Purpose:* IA2C counterpart to the matched MAA2C run (guard on, sight 1, grad clip 0.5, alarm -0.25) on the baseline map for 30M steps, to compare critics under the same settings. *What happened:* Win and steal stay at 0.00 for all 30M steps. Caught rises from 0.72 in the first 3M to 0.999 at 3-6M and stays near 0.99 (0.98 in the last 1M); episodes shorten from 73 to about 38 steps. The hacker holds about 2 times per episode (3.23 hold steps) and TRIP falls from 0.75 at 3-6M to 0.005, so it learns to hold but the thief never steals. Entropy stays at 5.41, close to its start of 5.98. *Tags:* never-steals, catch-limited, flat.

- **baseline/heist_ia2c/seed1_3464b78d** (FAILED; 30.0M steps; last 1M: win 0.00, caught 0.99, timeout 0.01, steal 0.00). *Purpose:* IA2C on the baseline map with the guard on (sight 1, pace 1,2), entropy 0.01, no gradient clipping, alarm -0.25, 30M steps: an early IA2C smoke attempt with the shaped environment. *What happened:* Win and steal are 0.00 throughout. Caught goes from 0.82 in the first 3M to 0.99 from 3-6M and stays there (0.99 in the last 1M); episodes are about 48 steps long. The hacker holds 0.33 times per episode and TRIPs 0.10 times in the last 1M, but nothing converts into a steal. Entropy is 6.35, essentially its starting value of 6.32, so the policy barely moved. *Tags:* never-steals, catch-limited, flat.

- **baseline/heist_ia2c/seed1_a978cb28** (FAILED; 0.2M steps; last 1M: win 0.00, caught 0.65, timeout 0.23). *Purpose:* A 200k-step IA2C pipeline test on the baseline map (n_steps 5, gamma 0.99, no shaping or steal reward in this older env) to check the training loop runs. *What happened:* Win is 0.00 in every row. Early exits are 0.71 in the first rows and fall to 0.13 in the last 1M; caught is 0.65 and timeout 0.23 in the last 1M, with episodes growing from 16 to 72 steps. No steal, shaping or guard columns exist in this log (older environment), so only win, caught, timeout and return are readable. Entropy falls from 6.39 to 4.99 over the 0.19M steps, but nothing is learned. *Tags:* never-steals, catch-limited, flat.

- **baseline/heist_maa2c/2026-11-15_14-55-05_ent0-01_seed1** (FAILED; 30.0M steps; last 1M: win 0.00, caught 0.98, timeout 0.02, steal 0.00). *Purpose:* First 30M-step MAA2C run on the baseline map with the guard on (sight 1), entropy raised to 0.01, no gradient clipping, alarm -0.25. *What happened:* Win and steal stay at 0.00. Caught goes from 0.85 (first 3M) to 0.996 at 3-6M and drifts down only to 0.98 (timeouts 0.02) by the last 1M. Episodes are about 51 steps; the hacker holds 0.39 times per episode and TRIPs 0.05 times in the last 1M. Entropy is 6.34, barely below the starting 6.35, so the policies stayed near random. *Tags:* never-steals, catch-limited, flat.

- **baseline/heist_maa2c/2026-11-15_18-50-43_ent0-01_sight0_seed1** (FAILED; 30.0M steps; last 1M: win 0.00, caught 0.91, timeout 0.09, steal 0.00). *Purpose:* MAA2C on the baseline map with guard sight radius 0 (guard only sees its own cell), entropy 0.01, alarm -0.25, to see if a blinder guard lets the team steal. *What happened:* Win and steal are 0.00 throughout. Caught falls slowly from 0.98 at 3-6M to 0.91 in the last 1M, timeouts rise from 0.02 to 0.09, and episodes lengthen from 55 to 80 steps. The hacker TRIPs 0.58 times and holds 0.94 times per episode in the last 1M. Entropy is 6.36 against 6.38 at the start, so the policy is still close to random. *Tags:* never-steals, catch-limited, flat.

- **baseline/heist_maa2c/2026-11-15_21-38-11_ent0-01_sight0_100M_seed1** (FAILED; 100.0M steps; last 1M: win 0.00, caught 0.62, timeout 0.38, steal 0.00). *Purpose:* The same sight-0, entropy-0.01 MAA2C setup as the 30M run but stretched to 100M steps, to test whether more steps alone produce a steal. *What happened:* Win and steal are 0.00 in every tenth. Caught falls steadily from 0.91 (0-10M) to 0.62 (last 1M) while timeouts rise from 0.07 to 0.38, and episodes lengthen from 60 to 118 steps. The communicator sends 105.65 messages in 118-step episodes in the last stretch and the hacker TRIPs 0.55 times per episode. Entropy ends at 6.34, so the policy never became decisive. *Tags:* never-steals, timeout-limited, flat, chatty-communicator.

- **baseline/heist_maa2c/2026-11-16_08-48-50_ent0-001_sight0_seed1** (FAILED; 30.0M steps; last 1M: win 0.00, caught 0.86, timeout 0.14, steal 0.00). *Purpose:* MAA2C on the baseline map with sight 0 and the default entropy 0.001 (instead of 0.01), alarm -0.25, to separate the effect of entropy from the blind guard. *What happened:* Win and steal are 0.00. Caught goes from 0.53 in the first 3M to 0.92-0.95 by 3-9M and 0.86 in the last 1M, with timeouts 0.14. The hacker's TRIP use peaks at 1.03 per episode at 3-6M, then drops to 0.003, while holds rise from 0.25 to 4.54 per episode (8.63 hold steps). Entropy falls from 6.05 to 5.85, so this run moved more than the entropy-0.01 runs but still found no steal. *Tags:* never-steals, catch-limited, flat.

- **baseline/heist_maa2c/2026-11-16_10-48-06_ent0-001_sight0_alarm0-125_seed1** (FAILED; 30.0M steps; last 1M: win 0.00, caught 1.00, timeout 0.00, steal 0.66). *Purpose:* MAA2C with sight 0, entropy 0.001 and the alarm penalty halved to -0.125, to see if a smaller alarm penalty lets the thief steal. *What happened:* Steal jumps from 0.00 in the first 3M to 0.30 at 3-6M and 0.82 at 6-9M, ending at 0.66 in the last 1M, but win stays 0.00 and caught is 1.00. The thief trips about 1.0 alarm per episode and the hacker never holds (holds 0.00), so the steal happens by setting off the alarm, not by a hacker hold. Episodes are only about 12 steps long in the last 1M, which means the guard arrives quickly after the alarm. Thief messages fall to 0.01 per episode at 15-18M while the communicator keeps sending 11.09. *Tags:* steals-then-caught, catch-limited, alarm-sloppy, chatty-communicator.

- **baseline/heist_maa2c/2026-11-16_16-49-02_matched_gc0-5_sg1_seed1** (FAILED; 30.0M steps; last 1M: win 0.00, caught 1.00, timeout 0.00, steal 0.00). *Purpose:* The matched MAA2C run for the IA2C-vs-MAA2C comparison: guard on, sight 1, grad clip 0.5, alarm -0.25, shaping discount 1.0, 30M steps. *What happened:* Win and steal are 0.00 throughout. Caught is 0.92 in the first 3M and 1.00 at 3-6M, ending at 0.996 in the last 1M. The hacker's TRIP use is 0.77-0.90 per episode early and falls to 0.14, while holds rise to 2.23 per episode (3.58 hold steps) and episodes settle at about 34 steps. Entropy stays at 5.35 against 5.33 early, so the policy stopped moving. *Tags:* never-steals, catch-limited, flat.

- **baseline/heist_maa2c/2026-11-16_21-37-15_noguard_gc0-5_sg1_seed1** (FAILED; 30.0M steps; last 1M: win 0.00, caught 0.00, timeout 1.00, steal 0.00). *Purpose:* The debug fallback from the spec: the same matched MAA2C setup but with the guard switched off (alarm -0.25 still on), to see if the team can steal when nobody can catch it. *What happened:* Win, steal and caught are 0.00; timeout is 1.00 and episodes run the full 138 steps. The hacker TRIPs 8.93 times and holds 9.76 times per episode (20.25 hold steps) in the last 1M, while the thief never steals. The communicator sends about 124 messages per episode, nearly every step, and the thief sends about 60. Entropy stays at 6.09, so the policy remained close to random. This showed the failure was not caused by the guard. *Tags:* never-steals, timeout-limited, TRIP-noise, chatty-communicator.

- **baseline/heist_maa2c/2026-11-16_23-24-58_noguard_noalarm_gc0-5_sg1_seed1** (FAILED; 20.7M steps; last 1M: win 0.00, caught 0.00, timeout 0.00, steal 0.00). *Purpose:* Debug run with the guard off and the alarm penalty set to 0 (MAA2C, lr 3e-4, grad clip 0.5), so only the steal-and-exit task remains. *What happened:* The log stops at 20.7M steps, not 30M. Steal is 0.75 in the first 2.1M and 0.98-0.995 by 4-6M, but win is at most 0.03 (6.2-8.3M) because the episode times out (0.998 at 4-6M). Steal collapses to 0.00 at 8.3-10.3M while the hacker TRIPs 1.48 times, returns at 12.4-16.5M (0.73 then 0.99), and then collapses again: early exits reach 0.92 at 16.5-18.6M and 1.00 at 18.6-20.7M with episodes of 1.0 step and return -5.94. The early-exit penalty is -2, so the policy fell into a bad optimum. Steal-without-hold (hold steps 0.00 while stealing) shows the older environment, before the hold rule. *Tags:* steals-never-exits, collapse, timeout-limited.

- **baseline/heist_maa2c/2026-11-17_09-01-43_noguard_noalarm_lr1e-4_gc0-5_sg1_seed1** (FAILED; 30.0M steps; last 1M: win 0.00, caught 0.00, timeout 1.00, steal 1.00). *Purpose:* Same no-guard, no-alarm-penalty MAA2C debug run with the learning rate lowered to 1e-4 to make training steadier. *What happened:* Steal is 0.65 in the first 3M and 0.98-1.00 from 3M on, but timeout is 0.99-1.00 with episodes at 135-138 steps for the first 15M. Win peaks at 0.21 at 15-18M (episodes shorten to 95), then falls to 0.03 and 0.00; in the last 1M win is 0.00, steal 1.00 and timeout 1.00. The thief trips about 1.0 alarm per episode and the hacker never holds, so steals happen with no hacker hold (older environment). Entropy is 4.35. *Tags:* steals-never-exits, timeout-limited, collapse.

- **baseline/heist_maa2c/2026-11-17_10-52-38_noguard_noalarm_lr1e-4_gc0-5_sg1_ckpt_seed1** (FAILED; 30.0M steps; last 1M: win 0.00, caught 0.00, timeout 1.00, steal 1.00). *Purpose:* A rerun of the lr 1e-4 no-guard no-alarm MAA2C run with checkpoints saved every 3M steps (save_interval 3e6). *What happened:* The table is identical to the 09-01-43 run (2,275 rows, last step 29,996,256): steal 0.65 in the first 3M and 1.00 at the end, win peaking at 0.21 at 15-18M and 0.00 in the last 1M, timeout 1.00 and 138-step episodes. The only config difference is save_interval 3e6. Likely a duplicate of the same log, so do not count it as a separate seed. *Tags:* steals-never-exits, timeout-limited, collapse.

- **baseline/heist_maa2c/2026-11-17_21-44-16_noguard_noalarm_lr1e-4_gc0-5_ckpt1m_seed1/2026-11-17_21-44-16_noguard_noalarm_lr1e-4_gc0-5_ckpt1m_seed1** (FAILED; 30.0M steps; last 1M: win 0.00, caught 0.00, timeout 1.00, steal 1.00). *Purpose:* A nested copy of the 2026-11-17_21-44-16 no-guard, no-alarm, lr 1e-4 MAA2C run (seed 1, before the n-step fix); the digest comes from a duplicated folder inside the run folder. *What happened:* Every number matches the parent digest (2,280 rows, last step 29,991,264): win 0.20 at 6-9M, 0.16 at 12-15M, 0.43 at 18-21M, 0.00 in the last 1M, with steal 1.00 and timeout 1.00 at the end. Data problem: this is a duplicate folder, so do not count it as an extra seed. *Tags:* steals-never-exits, timeout-limited, collapse.

- **baseline/heist_maa2c/2026-11-17_21-44-16_noguard_noalarm_lr1e-4_gc0-5_ckpt1m_seed1** (FAILED; 30.0M steps; last 1M: win 0.00, caught 0.00, timeout 1.00, steal 1.00). *Purpose:* No-guard, no-alarm MAA2C at lr 1e-4 with checkpoints every 1M, run on the code before the n-step return fix (seed 1), to find where learning stalls. *What happened:* Steal rises from 0.03 in the first 3M to 0.73 at 3-6M and about 0.95-1.00 for most later tenths. Win comes in bursts: 0.20 at 6-9M, 0.16 at 12-15M, 0.43 at 18-21M, then 0.00 for the last 9M while timeout is 1.00 and steal 1.00 in the last 1M. The thief trips 1.27 alarms per episode in the last 1M. This is the "before the n-step fix" baseline for question 6. *Tags:* steals-never-exits, timeout-limited, collapse.

- **baseline/heist_maa2c/2026-11-17_21-53-45_noguard_noalarm_lr1e-4_gc0-5_ckpt1m_seed2** (FAILED; 30.0M steps; last 1M: win 0.00, caught 0.00, timeout 1.00, steal 0.00). *Purpose:* Seed 2 of the no-guard, no-alarm, lr 1e-4 MAA2C run (before the n-step fix), to see how stable the seed 1 behaviour is. *What happened:* Win is 0.11 at 3-6M and 0.94 at 6-9M (episodes 46 steps), then drops to 0.22 at 9-12M and 0.00 at 12-18M, with a partial rebound to 0.35 at 18-21M. From 21M steal falls to 0.00; in the last 1M the hacker TRIPs 10.08 times and holds 10.93 times per episode (29.64 hold steps), timeouts are 1.00 and entropy rises back to 5.84. The collapse looks like the policy drifted away from a good solution rather than never finding one. *Tags:* collapse, never-steals, TRIP-noise, timeout-limited.

- **baseline/heist_maa2c/2026-11-18_00-04-04_ent0-01_pace1-1_seed1** (FAILED; 30.0M steps; last 1M: win 0.00, caught 0.90, timeout 0.10, steal 0.00). *Purpose:* MAA2C on the baseline map with guard on, search pace 1,1 (guard no longer speeds up), entropy 0.01, alarm -0.125, to see if a slower guard helps. *What happened:* Win and steal are 0.00. Caught goes from 0.72 in the first 3M to 0.99 at 3-6M and 0.90 in the last 1M, with timeouts 0.10 and episodes growing from 58 to 79 steps. Holds are 0.66 and TRIPs 0.21 per episode in the last 1M. Entropy is 6.38, equal to its start (6.41), so the policy stayed near random. *Tags:* never-steals, catch-limited, flat.

- **baseline/heist_maa2c/2026-11-18_07-43-15_ent0-01_pace1-1_50m_seed1** (FAILED; 23.5M steps; last 1M: win 0.00, caught 0.90, timeout 0.10, steal 0.00). *Purpose:* The pace 1,1 MAA2C setup stretched to a 50M-step target to test whether more steps help; the log stops at 23.5M. *What happened:* The log ends at 23.5M of the 50M target. Win and steal stay at 0.00; caught falls from 0.98 at 2.3-4.7M to 0.90 in the last 1M, timeout rises from 0.02 to 0.10, and episodes grow from 57 to 78 steps. Entropy is 6.38 (6.40 at the start). The numbers track the 30M run closely, so extra steps changed nothing. *Tags:* never-steals, catch-limited, flat.

- **baseline/heist_maa2c/2026-11-18_12-20-49_noguard_noalarm_lr1e-4_gc0-5_ckpt1m_seed2_with_nstep_fix** (FAILED; 30.0M steps; last 1M: win 0.00, caught 0.00, timeout 1.00, steal 0.00). *Purpose:* Seed 2 of the no-guard, no-alarm, lr 1e-4 MAA2C run rerun after the n-step return bug fix (dones after episode end), to see if the fix removes the instability. *What happened:* Win goes 0.00 (first 3M) to 0.39 (3-6M) to 0.999 (6-9M) and 1.00 through 21M, with episodes about 27.5 steps and steal 1.00. At 21-24M win drops to 0.43, TRIPs and holds appear (0.58 and 1.14 per episode), then at 24-30M steal is 0.00 and timeout 1.00; in the last 1M the hacker TRIPs 8.18 times and holds 11.60 times per episode (26.66 hold steps). Same seed without the fix peaked at 0.94 and had no stable plateau, so the fix helps but does not stop the late collapse. *Tags:* collapse, never-steals, TRIP-noise, timeout-limited.

- **baseline/heist_maa2c/2026-11-18_12-29-56_noguard_noalarm_lr1e-4_gc0-5_ckpt1m_seed1_n-step-fix** (LEARNED; 30.0M steps; last 1M: win 1.00, caught 0.00, timeout 0.00, steal 1.00). *Purpose:* Seed 1 of the no-guard, no-alarm, lr 1e-4 MAA2C run rerun after the n-step return fix, compared with the same seed before the fix. *What happened:* Win is 0.00 in the first 3M, 0.74 at 6-9M and 1.00 at 9-18M (episodes 27.5 steps). It dips to 0.64 at 18-21M and 0.00 at 21-24M, where the hacker TRIPs 0.80 times per episode and timeouts reach 1.00, then recovers to 0.35 at 24-27M and 1.00 in the last 1M (steal 1.00, ep_len 27.39). Before the fix the same seed peaked at 0.43 and ended at 0.00. *Tags:* collapse-recovered, steals-never-exits.

- **baseline/heist_maa2c/2026-11-18_14-45-03_noguard_noalarm_lr1e-4_gc0-5_ckpt1m_seed2_nstep_fix_log_every_update** (FAILED; 0.7M steps; last 1M: win 0.00, caught 0.00, timeout 1.00, steal 0.18). *Purpose:* An attempt at the seed 2 n-step-fix run with one log row per update (eval_interval 0); it was aborted after about 0.68M steps. *What happened:* Only 103 rows and 0.68M steps. Win is 0.00 and timeout 1.00 in every row; steal rises from 0.09 to 0.25 and falls to 0.10, TRIPs peak at 1.77 per episode then fall to 0.04. Return goes from -1.99 to -2.21. Not informative beyond confirming the opening matches the full run. *Tags:* never-steals, timeout-limited, TRIP-noise.

- **baseline/heist_maa2c/2026-11-18_14-51-56_noguard_noalarm_lr1e-4_gc0-5_ckpt1m_seed2_nstep_fix_log_every_update** (FAILED; 30.0M steps; last 1M: win 0.00, caught 0.00, timeout 1.00, steal 0.00). *Purpose:* The full seed 2 n-step-fix MAA2C run with one log row per update, to see the collapse in detail. *What happened:* Win is 0.43 at 3-6M, 0.999 at 6-9M and 1.00 through 21M, then 0.71 at 21-24M, and 0.00 at 24-30M with steal 0.00 and timeout 1.00. In the last 1M the hacker TRIPs 8.14 times and holds 11.61 times per episode (26.65 hold steps). The numbers match the earlier 12-20-49 seed 2 run (win 1.00 for 9-21M, TRIP 8.18 in the last 1M), so the collapse is repeatable for this seed and not a logging artifact. *Tags:* collapse, never-steals, TRIP-noise, timeout-limited.

- **baseline/heist_maa2c/noguard_noalarm_lr1e-4_gc0-5_sg1_seed1** (FAILED; 30.0M steps; last 1M: win 0.00, caught 0.00, timeout 0.90, steal 0.90). *Purpose:* A no-guard, no-alarm, lr 1e-4 MAA2C run (seed 1, undated folder) with shaping discount 1.0, an early version of the lr 1e-4 debug runs. *What happened:* Steal is 0.65 in the first 3M and 0.97-0.99 at 3-12M with timeout about 0.99. Win is 0.13 at 12-15M, 0.03 at 15-18M and 0.06 at 21-24M, otherwise 0.00. From 21M early exits rise to 0.40 and 0.66 at 24-27M and steal falls to 0.34; in the last 1M win is 0.00, steal 0.84, early exit 0.16 and the thief trips 5.79 alarms per episode. Close in setup to the 2026-11-17_09-01-43 run but with different numbers, so it is a separate run. *Tags:* steals-never-exits, timeout-limited, collapse, alarm-sloppy.

- **baseline/heist_maa2c/seed1_alarm0.01_2026-11-15_19-05-15** (LEARNED; 30.0M steps; last 1M: win 0.81, caught 0.17, timeout 0.00, steal 0.92). *Purpose:* MAA2C on the baseline map with guard sight 0, a tiny alarm penalty of -0.01 and entropy 0.01, 30M steps: the first run that tried to remove the alarm penalty barrier. *What happened:* Win is 0.00 until about 12M, then 0.56 at 15-18M, 0.77 at 18-21M and 0.78-0.80 after, ending at 0.81 in the last 1M (steal 0.92, caught 0.17, ep_len 94). The thief trips about 1.0 alarm per episode and holds are 0.00, so the steal happens without a hacker hold (older environment, before the steal-needs-hold rule). Entropy falls from 6.15 to 4.85. With sight 0 the guard is blind to most positions, which makes the task much easier than the sight-1 baseline. *Tags:* improving, alarm-sloppy.

- **baseline/heist_maa2c/seed1_alarm0.01_2026-11-15_22-06-09** (FAILED; 0.9M steps; last 1M: win 0.00, caught 0.56, timeout 0.18, steal 0.00). *Purpose:* A restart of the alarm -0.01, sight 0, entropy 0.01 MAA2C run (30M target) that was stopped after about 0.85M steps. *What happened:* Only 65 rows to 0.85M steps. Win and steal stay near 0.00 (steal 0.002 at most); early exits fall from 0.84 to 0.07 while caught rises from 0.16 to 0.63 and timeouts to 0.30. Episodes grow from 14 to 80 steps and entropy only moves from 6.45 to 6.35. *Tags:* never-steals, flat.

- **baseline/heist_maa2c/seed1_alarm0.01_2026-11-15_22-12-17** (LEARNED; 46.7M steps; last 1M: win 0.95, caught 0.05, timeout 0.00, steal 0.98). *Purpose:* The alarm -0.01, sight 0, entropy 0.01 MAA2C run restarted with a 100M-step target to see how far the win rate can go; the log stops at 46.7M. *What happened:* Win is 0.00 for the first 9.3M, 0.48 at 14-18.7M, then 0.77, 0.80, 0.79, 0.87 and 0.94 in the last tenth (win 0.95, caught 0.05 in the last 1M). Steal goes from 0.31 to 0.98 and episodes lengthen to 118 steps. The thief trips about 1.26 alarms per episode and the hacker never holds, so the steal is through the painting alarm without a hacker hold (older environment). Same setup as the 30M run, which stopped at 0.81, so more steps kept improving it. *Tags:* improving, alarm-sloppy.

- **baseline/heist_maa2c/seed1_alarm0.01_2026-11-16_08-50-09** (FAILED; 57.5M steps; last 1M: win 0.00, caught 0.99, timeout 0.01, steal 0.83). *Purpose:* The alarm -0.01, sight 0 setup with entropy back at 0.001 and a 100M target (the log stops at 57.5M), to test whether the entropy setting explains the earlier win. *What happened:* Steal reaches 0.82 at 5.7-11.5M but caught is 0.999 with episodes of 16 steps. Win peaks at 0.02 at 11.5-17.2M, then at 17.2-23M the run collapses: early exit 0.978, episodes 1.9 steps, return -5.79. It recovers to steal 0.80 and caught 0.97 by 28.7M and ends with win 0.00, steal 0.83, caught 0.99 and ep_len 15.5 in the last 1M. Entropy falls to about 4.0. *Tags:* steals-then-caught, catch-limited, collapse-recovered.

- **baseline/heist_maa2c/seed1_alarm0.125_2026-11-16_14-33-30_random_map** (FAILED; 0.0M steps; last 1M: win 0.00, caught 0.18, timeout 0.00, steal 0.00). *Purpose:* MAA2C on random maps (map null) with sight 1 and alarm -0.125, 30M target: the first try at the full random-map setup; it was stopped almost immediately. *What happened:* Single row at 0.01M steps: win 0.00, early exit 0.82, caught 0.18, episodes 7.3 steps, entropy 6.52. This is the very start of a run that was killed and relaunched with sight 0 one minute later. *Tags:* never-steals.

- **baseline/heist_maa2c/seed1_alarm0.125_2026-11-16_14-34-22_random_map_guard_sight_0** (FAILED; 30.0M steps; last 1M: win 0.00, caught 0.88, timeout 0.12, steal 0.00). *Purpose:* MAA2C on random maps (map null) with guard sight 0, alarm -0.125, 30M steps, to check if the team can learn on random maps when the guard is blind. *What happened:* Win and steal are about 0.00 throughout (steal 0.001 in the first 3M, 0.000 in the last 1M). Caught falls from 0.81 to 0.73 at 9-12M and returns to 0.87 at the end, with timeouts 0.12 and episodes about 85 steps. The thief sends 38 messages and the hacker 32 per episode in the last tenth, and holds are 0.59 per episode. Entropy stays at 6.20, near its start of 6.17. *Tags:* never-steals, catch-limited, flat.

- **baseline/heist_maa2c/seed1_alarm0.15_2026-11-16_12-42-34_guard_search_pace_1_1_guard_sight_radius_1** (FAILED; 23.3M steps; last 1M: win 0.00, caught 0.98, timeout 0.02, steal 0.00). *Purpose:* MAA2C on the baseline map with sight 1, search pace 1,1, alarm -0.15 (30M target, log stops at 23.3M), a first test of an easier guard speed. *What happened:* Win and steal are 0.00 in every tenth. Caught is 0.72 in the first 2.3M, 0.997 at 4.7-7M, and 0.985 in the last 1M, with episodes about 40 steps. The hacker holds 2.02 times per episode (3.89 hold steps) in the last 1M while TRIP falls from 0.47 to 0.001. Entropy stays near 5.5. *Tags:* never-steals, catch-limited, flat.

- **baseline/heist_mappo/2026-11-18_15-07-47_noguard_noalarm_lr1e-4_gc0-5_ckpt1m_seed1_n-step-fix** (LEARNED; 30.0M steps; last 1M: win 1.00, caught 0.00, timeout 0.00, steal 1.00). *Purpose:* The first MAPPO run: the same no-guard, no-alarm-penalty baseline setup and seed that MAA2C could not hold, with the n-step fix, to test whether MAPPO is more stable. *What happened:* Win is 0.53 in the first 3M and 1.00 at 3-6M, then 0.999-1.00 in every tenth except 0.976 at 15-18M; the last 1M is win 1.00, steal 1.00, ep_len 28.31. The thief trips about 1.0 alarm per episode and holds are 0.00, so the steal uses the painting alarm without a hacker hold (older environment). Messages settle at about 25.5 for the communicator in 28-step episodes. MAA2C on the same setup, seed and fix first hit 1.00 at 9-12M and dipped to 0.00 at 21-24M. *Tags:* improving, chatty-communicator.

- **baseline/heist_mappo/2026-11-18_17-40-38_noguard_alarm0-125_lr1e-4_gc0-5_ckpt1m_seed2_log_every_update** (LEARNED; 30.0M steps; last 1M: win 1.00, caught 0.00, timeout 0.00, steal 1.00). *Purpose:* MAPPO with the guard off but the alarm penalty back on at -0.125 (seed 2, two hall alarms allowed), to see if MAPPO still wins once alarms cost something. *What happened:* Steal is 0.85 in the first 3M and 1.00 from 3M, yet win is 0.00 and timeout 1.00 through 12M. Win then jumps to 0.32 at 12-15M and 0.999 at 15-18M, and stays at 1.00; the last 1M has win 1.00, ep_len 28.29 and return 7.08. The thief still trips 1.00 alarm per episode (the painting alarm) and holds are 0.00 after 12M, so the steal still bypasses a hacker hold (older environment). The thief sent 62-66 messages per episode while stuck, and only 2.56 once winning. *Tags:* steals-never-exits, improving.

- **baseline/heist_mappo/2026-11-18_18-38-01_lr1e-4_ckpt1m_seed1_n-step-fix** (FAILED; 30.0M steps; last 1M: win 0.00, caught 0.77, timeout 0.23, steal 0.65). *Purpose:* MAPPO on the baseline map with the guard on, two hall alarms allowed, alarm -0.125 and the n-step fix: the first MAPPO run against the guard. *What happened:* Steal rises from 0.23 in the first 3M to 0.83 at 3-6M and ends at 0.65, but win is 0.00 in every tenth. Caught is 0.77 and timeout 0.23 in the last 1M, with episodes about 72 steps. The hacker holds 0.97 times per episode for 58.56 hold steps (of 71.5), sends no messages after 6M, and the thief does not trip alarms (0.000). Entropy collapses to 2.55 from 5.26, so the policy is confident but the hacker stays held, and the team neither exits nor survives. The steal here appears to need a hold (alarm trips 0.00 with holds 0.97), so the steal-needs-hold rule seems active from this run on (inferred). *Tags:* steals-never-exits, hold-until-timeout, catch-limited.

- **baseline/heist_mappo/2026-11-19_19-32-01_baseline_lr1e-4_gc0-5_ckpt1m_seed2_log_every_update** (FAILED; 30.0M steps; last 1M: win 0.00, caught 0.86, timeout 0.14, steal 0.00). *Purpose:* MAPPO on the baseline map with the guard on and hall alarms set to 0 (only the painting alarm), seed 2, one log row per update. *What happened:* Win and steal are 0.00 throughout. Caught is 0.83 in the first 3M and 0.86 in the last 1M, with timeouts 0.14 and episodes about 70 steps. The hacker holds 3.89 times per episode (8.47 hold steps) while TRIP falls from 0.34 to 0.002. Entropy rises back to 5.88 from 5.86, so there is no sign of a convergent policy. *Tags:* never-steals, catch-limited, flat.

- **baseline/heist_mappo/2026-11-19_20-02-10_baseline_no_hallalarm_lr1e-4_gc0-5_ckpt1m_seed1_log_every_update** (FAILED; 30.0M steps; last 1M: win 0.00, caught 0.86, timeout 0.14, steal 0.00). *Purpose:* MAPPO on the baseline map with the guard on and no hall alarms (seed 1, one row per update), to test the simplest guard-on case. *What happened:* Win and steal are 0.00 in every tenth. Caught is 0.77 in the first 3M and 0.86 in the last 1M, timeouts 0.14, episodes 71 steps. Holds are 3.39 per episode (6.93 hold steps) and TRIP falls from 0.34 to 0.001. Entropy 5.93 is close to the start (5.97). The next run (21-33-10) has the same config and seed and nearly identical numbers (caught 0.857 vs 0.858). *Tags:* never-steals, catch-limited, flat.

- **baseline/heist_mappo/2026-11-19_21-33-10_baseline_lr1e-4_gc0-5_ckpt1m_seed1_log_every_update** (FAILED; 30.0M steps; last 1M: win 0.00, caught 0.86, timeout 0.14, steal 0.00). *Purpose:* A repeat of the guard-on, no-hall-alarm MAPPO run with seed 1 (the config of the 20-02-10 run), to check that the failure is not a fluke. *What happened:* Win and steal are 0.00. Caught is 0.78 in the first 3M and 0.86 in the last 1M (timeouts 0.14), episodes 70 steps. Holds are 3.78 per episode (8.14 hold steps) and entropy 5.88. Numbers closely match the 20-02-10 run (caught 0.857 vs 0.858), so this is a rerun that reproduces nearly the same trajectory, not a new seed. *Tags:* never-steals, catch-limited, flat.

- **baseline/heist_mappo/2026-11-20_08-58-10_baseline_noguard_alarm0-125_lr1e-4_gc0-5_ckpt1m_seed1_log_every_update** (LEARNED; 30.0M steps; last 1M: win 1.00, caught 0.00, timeout 0.00, steal 1.00). *Purpose:* MAPPO on the baseline map with the guard off, alarm -0.125 and no hall alarms (seed 1, one log row per update), a debug run before the steal-needs-hold rule. *What happened:* Steal is 0.88 in the first 3M and 1.00 from 3M, yet win is 0.00 and timeout 1.00 through 24M (episodes 138 steps). At 15-21M the hacker TRIPs 0.53-1.22 times per episode and steal dips to 0.65-0.71. Win is 0.62 at 24-27M and 1.00 at 27-30M (ep_len 28, return 7.08). The thief trips 1.00 alarm per episode and holds are 0.00, so the steal bypasses a hold. The communicator sends about 124 messages per episode while stuck, falling to 25.39 when winning. *Tags:* steals-never-exits, timeout-limited, improving, chatty-communicator.

- **baseline/heist_mappo/2026-11-20_10-50-10_baseline_noguard_stealhold_lr1e-4_gc0-5_ckpt1m_seed1_log_every_update** (LEARNED; 30.0M steps; last 1M: win 1.00, caught 0.00, timeout 0.00, steal 1.00). *Purpose:* MAPPO with the guard off and no hall alarms after the steal-needs-hold rule was added (seed 1), to check that the hacker's hold is learned. *What happened:* Win is 0.00 in the first 3M (the hacker holds 2.60 times and 60 hold steps per episode, TRIP 0.64), 0.32 at 3-6M, then 1.00 in every later tenth. In the last 1M the hacker holds 1.05 times per episode for 5.21 steps, the thief trips only 0.002 alarms, and the hacker TRIPs 0.19 times per episode. Episodes lengthen slowly from 29.9 to 37.0 steps as hold steps rise from 4.1 to 5.3. This is the first run where the hack-then-steal sequence is learned. *Tags:* improving, hold-then-win.

- **baseline/heist_mappo/2026-11-20_13-50-57_baseline_noguard_stealhold_lr1e-4_gc0-5_ckpt1m_seed2_log_every_update** (FAILED; 30.0M steps; last 1M: win 0.00, caught 0.00, timeout 1.00, steal 0.00). *Purpose:* Seed 2 of the no-guard, no-hall-alarm MAPPO run with the steal-needs-hold rule, to check seed variance. *What happened:* Win and steal are 0.00 and timeout is 1.00 in every tenth. The hacker TRIPs 3.56 times per episode in the first 3M, 8.14 at 3-6M and falls to 1.28 in the last 1M; holds are 6.29 to 10.48 early and 1.39 at the end (2.46 hold steps). The communicator sends about 124 messages per episode and the thief about 53. Entropy rises to 6.35, so the policy ended near random. Same config as seed 1, which won. *Tags:* never-steals, timeout-limited, TRIP-noise, chatty-communicator.

- **baseline/heist_mappo/2026-11-24_17-21-44_default_seed1** (UNKNOWN; 7.8M steps; last 1M: win 0.00, caught 0.49, timeout 0.51, steal 0.00). *Purpose:* A MAPPO run with the default env config on the baseline map (guard on, two hall alarms, alarm -0.125, 30M target), the full-config smoke check. *What happened:* The digest has 589 rows up to 7.8M steps but none of the outcome, caught or message columns; the tables and the last-1M line are empty. Grade is UNKNOWN. Only the config is usable: MAPPO, lr 1e-4, grad clip 0.5, guard on, patrol probability 0.5, hall_alarm_cap and unavoidable_alarm_share null. *Tags:* no-data.

## 2. Early single runs on random maps, and check runs


Dates come from folder names where present, otherwise from folder modification times (approximate: random-maps MAA2C runs Nov 14 to 15, guard-from-start Nov 22, smoke/unavoidable_share Nov 22, done-when Nov 21).

**Bullets**

- Only 2 of 27 runs learned: `random_nohall_noguard_noalarm_..._seed2` (win 0.99) and `random_1hall_noguard_..._seed1` (win 0.98). Both are MAPPO with the guard OFF. The 4 MAA2C runs (lr 3e-4, older setup) all ended at win 0.00.
- Every guard-on from-scratch run ended at win 0.00 with caught 0.87 to 0.99, so the guard is the main blocker.
- The same guard-off, no-hall setup gave win 0.99 with alarm penalty 0 (seed 2) and win 0.00 with penalty -0.125 (seed 1, steal 0.99, timeout 1.00, chatty communicator at 182.46 messages per episode). One seed each, so penalty versus seed cannot be separated.
- The rule "STEAL needs the hacker's hold" broke the guard-off, 1-hall setup: `random_1hall_noguard` (before the rule) reached win 0.98, `random_noguard_stealhold` (after) has steal 0.00 and the hacker TRIPs 11.17 times per episode.
- Reproducibility problem: `random_lr1e-4_gc0-5_ckpt1m_seed2` (steal 0.00) and `random_1hall_guard_alarm0-125_..._seed2` (steal 0.24) have the same env and seed but different results. The no-hall guard twins agree (steal 0.40 and 0.36).
- Done-when runs gated on `heist/win` never passed: `1.2-seed1` and `noalarm-seed1` both hit the 15M cap with win 0.00 although steal is 0.99. Win-gated checks then switched to a steal gate (`1.4-restart`, `1.10-ippo`), which passed. The agents steal but do not exit, with timeouts at 1.00 and ep_len 138.00.
- Two done-when runs (`1.2-seed2`, `1.2-seed3`) have no gate.json and end with a BrokenPipeError in run.log, so they were killed at 5.64M and 5.58M steps. `1.2-seed3` was the only one winning (0.65 in its last tenth).
- Tiny logs: `1.3-cap0`, `1.3-nocap`, `smoke/unavoidable_share` have 2 rows each; `smoke/log_every_update_check` has 10 rows for 60k steps (not one row per update, I did not look into it). They test code, not learning.
- In guard-on runs the hacker holds for most of the episode (hold_steps 35.59 to 41.87 of ep_len about 60) and the communicator sends nearly every step, with hacker_sent near 2 to 3. That is a stable, unproductive pattern.
- The early MAA2C runs carry the `env.shaping_gamma=1.0` override, which no longer exists, and some use guard_sight_radius 0, so they are not comparable with later runs.

**Q1. Timeline**

- Nov 14 to 15 (MAA2C, random maps, hall up to 2, alarm -0.25): `seed1_v4_norm_100m` (guard on, 100M steps): win 0.00, caught 0.99. `seed1_v4_noguard_15m`: win 0.00, timeout 0.99 (last 1M 0.99, early_exit 0.01), steal 0.00. `seed1_v4_noguard_noalarm_15m`: win 0.00, steal 0.89, timeout 1.00. `seed1_e99a5c98` (guard sight 0): win 0.00, caught 0.87.
- Nov 18, evening (MAPPO, lr 1e-4, clip 0.5): `random_nohall_noguard_noalarm_seed2` win 0.99; `random_nohall_noguard_seed1` win 0.00 (steal 0.99); `random_1hall_noguard_seed1` win 0.98; `random_nohall_guard_alarm0-125_seed2` win 0.00, caught 0.91. Also smoke checks `smoke/log_every_update_check` and `smoke/mappo_check` on Nov 18 (baseline map, steal 0.09 and 0.38 averaged over the whole log).
- Nov 19: guard on, random maps: `random_1hall_guard_alarm0-125_seed2` steal 0.24; `random_lr1e-4..._seed2` steal 0.00; `random_no_hallalarm_..._seed2` steal 0.36; all win 0.00, caught about 0.90.
- Nov 20: `alarm0-125_lr1e-4..._seed1` (full config): win 0.00, steal 0.00, caught 0.93. `random_noguard_stealhold_seed1`: win 0.00, steal 0.00, timeout 1.00. Evening: `sanity/..._baseline_target_refresh_episode_log_seed1`: baseline map, win 0.00, caught 0.29, timeout 0.71.
- Nov 21 (done-when, Aiden's machine, baseline map, guard off): gate checks on win (`1.2-seed1/2/3`, `noalarm-seed1`) failed or were killed; `pre91-seed1` control had no gate; `1.3` pair checked hall_alarm_cap and load_path; `1.4-restart` and `1.10-ippo` passed steal gates.
- Nov 22: `guard-from-start/seed1`: guard on from step 0, no hall alarms, penalty 0, 40M steps: win 0.00, caught 0.90, steal 0.36. `smoke/unavoidable_share`: map option check, caught 1.00.

**Q2. Smoke run 2: random maps, NO hall alarms, from scratch, no curriculum (all MAPPO, 30M steps unless noted)**

- Guard OFF: `..._20-25-09_random_nohall_noguard_noalarm_..._seed2` (alarm penalty 0): win 0.99, steal 1.00, caught 0.00, timeout 0.01. `..._20-30-37_random_nohall_noguard_..._seed1` (alarm -0.125): win 0.00, steal 0.99, caught 0.00, timeout 1.00.
- Guard ON: `..._22-16-14_random_nohall_guard_alarm0-125_..._seed2`: win 0.00, caught 0.91, timeout 0.09, steal 0.40. `..._19_17-42-07_random_no_hallalarm_..._seed2`: win 0.00, caught 0.90, timeout 0.10, steal 0.36. `guard-from-start/seed1` (hall cap 0, penalty 0, 40M steps): win 0.00, caught 0.90, timeout 0.10, steal 0.36.
- So guard-off learns (one of two seeds), guard-on does not (three of three, steal about 0.36 to 0.40, none exits).

**Q3. Full config from scratch (random maps, guard on, alarm penalty on, hall alarms allowed)**

- `alarm0-125_lr1e-4_gc0-5_ckpt1m_seed1` (MAPPO, hall up to 2, -0.125, 30M): win 0.00, caught 0.93 (0.92 over the last 1M), timeout 0.07, steal 0.00, holds 3.68.
- `random_lr1e-4_gc0-5_ckpt1m_seed2` (MAPPO, config says hall up to 1, 30M): win 0.00, caught 0.91, steal 0.00. Twin `random_1hall_guard_alarm0-125_..._seed2`: win 0.00, caught 0.90, steal 0.24.
- `seed1_v4_norm_100m` (MAA2C, hall up to 2, -0.25, 100M): win 0.00, caught 0.99, steal 0.00. `seed1_e99a5c98` (MAA2C, 30M, guard sight 0): win 0.00, caught 0.87, steal 0.00.
- `guard-from-start/seed1` is NOT the full config: its env line has hall_alarm_cap 0 and alarm penalty 0, so it matches smoke run 2 with the guard.
- Where learning stopped: with 2 hall alarms the team never found the steal (steal 0.00 in all four runs) and was caught first. With 0 or 1 hall alarm it sometimes found the steal (0.24 to 0.40) but was caught with the painting, never exiting. No run reached a win.

**Q4. Why a curriculum**

- Guard on from the start gives caught 0.77 to 0.80 within the first 3M steps and shrinks episodes (ep_len 46.22 to 102.71 early) so the agents get little time to explore; `seed1_v4_norm_100m` shows 100M steps do not help (caught 0.99).
- Guard off with no hall alarms and no penalty is learned to win 0.99, and a 1-hall guard-off setup to 0.98, so the task itself is learnable.
- Learning each piece separately matches the later curriculum: first steal and exit with no guard and no penalty, then penalties, then guard, then hall alarms. The hold rule (steal needs the hacker) makes even the guard-off random setting fail (steal 0.00), which is why the stage 1 setting is kept simple.
- A guard-off policy does not carry over: a baseline-map evaluation table (`outputs/_archive/eval/mappo_baseline_noguard_seed1/maps.csv`) for a guard-off stealhold run shows win 0.00 on all 6 evaluation maps (caught 0.63 to 1.00) and win 0.22 on baseline. I did not check whether the guard was on in that evaluation.

**Q5. Done-when runs**

- `1.1`: no results.csv (log ends in FileNotFoundError), not in my digests.
- `1.2-seed1/2/3`, `noalarm-seed1`: gate on `heist/win >= 0.95` (1M window, 15M cap). Seed1 and noalarm ran to the cap and correctly reported passed false with win 0.0 (the gate itself worked, but the team never exits). Seed2 and seed3 were killed at 5.64M and 5.58M steps (no gate.json).
- `pre91-seed1`: same setup without a gate; steal collapses and returns; ends at steal 0.002.
- `1.3-cap0` and `1.3-nocap`: 30k step checks of `hall_alarm_cap` (alarm trips 0.06/0.15 vs 0.48/0.54 per row) and `load_path`; both wrote checkpoints. They did what was meant, as far as the digests show.
- `1.4-restart`: loaded `noalarm-seed1`'s checkpoint, gate steal >= 0.95, passed at 205,344 steps (steal 0.99): checkpoint restart and a steal gate work.
- `1.10-ippo`: IPPO with gate steal >= 0.9, passed at 2,119,680 steps (steal 0.92): the gate works for IPPO and IPPO can learn the steal on baseline.

### Runs in random-maps/

- **random-maps/heist_maa2c/seed1_e99a5c98** (FAILED; 30.0M steps; last 1M: win 0.00, caught 0.87, timeout 0.13, steal 0.00). *Purpose:* An early MAA2C run from scratch on random maps with the guard on, hall alarms allowed (up to 2), alarm penalty -0.25, lr 0.0003, no grad clip, and the guard's sight radius set to 0 (it only sees its own cell), for 30M steps. *What happened:* Early exits are 0.18 of episodes in the first 3M steps and vanish by 3M to 6M, but the team only trades them for catches (caught 0.80 at the start, 0.87 over the last 1M). Steal is 0.00 throughout and entropy barely moves (6.41 to 6.36). Episodes get longer (ep_len 46.22 to 93.50) and timeouts grow from 0.02 to 0.13, and holds per episode rise from 0.14 to 1.98 with hold_steps 4.18, but no hold leads to a steal. Messages are heavy: the communicator sends 83.31 per episode at the end. *Tags:* never-steals, catch-limited, flat.

- **random-maps/heist_maa2c/seed1_v4_noguard_15m** (FAILED; 14.7M steps; last 1M: win 0.00, caught 0.00, timeout 0.99, steal 0.00). *Purpose:* MAA2C from scratch on random maps with the guard switched off but hall alarms (up to 2) and the -0.25 alarm penalty on, 15M steps, to see whether the team learns without a guard. *What happened:* At the start the team steals a little (steal 0.04 in the first 1.5M steps, early_exit 0.24) but this goes to 0.00 from 2.9M on, and from 4.4M on essentially all episodes time out (1.00). TRIP climbs from 3.68 to 6.35 per episode and holds from 0.92 to 6.32 (hold_steps 13.23 of ep_len 203.18), which is noise because nothing is ever stolen. Alarm trips drop from 2.08 to 0.03 per episode, so the thief learns to avoid zones but not to steal. Entropy stays at 6.37. *Tags:* never-steals, timeout-limited, TRIP-noise.

- **random-maps/heist_maa2c/seed1_v4_noguard_noalarm_15m** (FAILED; 14.7M steps; last 1M: win 0.00, caught 0.00, timeout 1.00, steal 0.89). *Purpose:* The same as the v4 no-guard MAA2C run but with the alarm penalty at 0, so alarms are free; 15M steps on random maps with up to 2 hall alarms. *What happened:* Steal grows from 0.09 in the first 1.5M steps to 0.89 over the last 1M, and shaping rises from 0.20 to 0.65, but win stays 0.00 and timeout reaches 1.00. The thief runs through alarm zones freely (alarm_trips 3.63 early, 6.05 at the end), which costs nothing in this setup. TRIP falls from 3.61 to 1.35 and holds from 2.69 to 1.52. The team never converts the steal into both agents exiting. *Tags:* steals-never-exits, timeout-limited, alarm-sloppy, improving.

- **random-maps/heist_maa2c/seed1_v4_norm_100m** (FAILED; 99.6M steps; last 1M: win 0.00, caught 0.99, timeout 0.01, steal 0.00). *Purpose:* A long (100M step) MAA2C run from scratch on the full random-map config: guard on, up to 2 hall alarms, alarm penalty -0.25, to see whether more steps alone solve it. *What happened:* Caught is 0.94 in the first 10M steps and 0.99 for the last 1M, with steal 0.00 in every tenth. Episodes get shorter (ep_len 66.10 to 44.31) as the guard finds the agents faster, and timeouts shrink to 0.01. Alarm trips and TRIP are almost zero (0.01 and 0.00 at the end), holds stay near 0.66 per episode. Entropy stays about 6.3 and messages fall (communicator 59.61 to 38.85 per episode), so the policy never improves. *Tags:* never-steals, catch-limited, flat.

- **random-maps/heist_mappo/2026-11-18_20-25-09_random_nohall_noguard_noalarm_lr1e-4_gc0-5_ckpt1m_seed2_log_every_update** (LEARNED; 30.0M steps; last 1M: win 0.99, caught 0.00, timeout 0.01, steal 1.00). *Purpose:* MAPPO from scratch on random maps with no hall alarms, the guard off and the alarm penalty at 0 (the easiest from-scratch setting), 30M steps, seed 2. *What happened:* Wins go 0.01 (0 to 3M steps), 0.29, 0.54, 0.72, 0.92 (12M to 15M), then 0.99 over the last 1M, with steal near 1.00 from 6M on. Timeouts shrink from 0.99 to 0.01 and ep_len from 202.54 to 52.47. The hacker stops holding (holds 0.00, TRIP 0.00 at the end) and the thief goes quiet (thief_sent 34.43 to 0.27) while the communicator drops from 182.97 to 48.94 messages per episode. Alarm trips stay at 1.35 per episode since they are free. *Tags:* improving, quiet-ground, no-gate.

- **random-maps/heist_mappo/2026-11-18_20-30-37_random_nohall_noguard_lr1e-4_gc0-5_ckpt1m_seed1_log_every_update** (FAILED; 30.0M steps; last 1M: win 0.00, caught 0.00, timeout 1.00, steal 0.99). *Purpose:* MAPPO from scratch on random maps with no hall alarms and the guard off, but the -0.125 alarm penalty on, 30M steps, seed 1. *What happened:* Steal rises quickly (0.19 in the first 3M steps, 0.88 at 3M to 6M, 0.99 at the end) and the hacker stops holding by 6M to 9M (holds 0.00, TRIP 0.00). From 6M on nothing changes: win 0.00, timeout 1.00, return about -0.1, shaping 0.81. The communicator sends 182.46 messages in a 204.07 step episode and the thief 85.29, so the radio is busy all the time, and the thief still trips alarms 1.07 times an episode. The agents get stuck after the steal. *Tags:* steals-never-exits, timeout-limited, chatty-communicator, flat.

- **random-maps/heist_mappo/2026-11-18_22-11-00_random_1hall_noguard_lr1e-4_gc0-5_ckpt1m_seed1_log_every_update** (LEARNED; 30.0M steps; last 1M: win 0.98, caught 0.00, timeout 0.02, steal 0.99). *Purpose:* MAPPO from scratch on random maps with up to 1 hall alarm, the guard off, alarm penalty -0.125, 30M steps, seed 1. *What happened:* Nothing happens for the first 9M steps (win 0.00, steal 0.12 at 6M to 9M). Then TRIP peaks (6.70 per episode at 9M to 12M) while steal climbs (0.33), and wins follow: 0.16 (12M to 15M), 0.39, 0.58, 0.82, 0.95, 0.98. TRIP then falls to 0.01 and holds to 0.00, so the hacker drops the TRIP habit once the steal works. Ep_len goes from 203.22 to 57.43, alarm_trips stay at 2.02 per episode, and thief_sent drops from 103.36 to 0.62. *Tags:* improving, decoy-TRIP, quiet-ground.

- **random-maps/heist_mappo/2026-11-18_22-16-14_random_nohall_guard_alarm0-125_lr1e-4_gc0-5_ckpt1m_seed2_log_every_update** (FAILED; 30.0M steps; last 1M: win 0.00, caught 0.91, timeout 0.09, steal 0.39). *Purpose:* MAPPO from scratch on random maps with no hall alarms but the guard ON and alarm penalty -0.125, 30M steps, seed 2: the team's smoke run 2 with the guard. *What happened:* Caught is 0.78 in the first 3M steps and 0.96 at 6M to 9M; timeouts fall to 0.04. From 9M steps the team slowly finds the steal (0.11, then rising to 0.39 at the end), and the hacker holds longer and longer (hold_steps 5.58 at 6M to 9M, 36.62 of ep_len 59.40 at the end). Caught still ends at 0.91 and timeout 0.09, so the thief is caught after taking the painting. The communicator sends 53.22 messages in a 57.73 step episode (nearly every step) while hacker_sent falls to 2.09. *Tags:* catch-limited, chatty-communicator, improving.

- **random-maps/heist_mappo/2026-11-19_09-40-03_random_1hall_guard_alarm0-125_lr1e-4_gc0-5_ckpt1m_seed2_log_every_update** (FAILED; 30.0M steps; last 1M: win 0.00, caught 0.90, timeout 0.10, steal 0.24). *Purpose:* MAPPO from scratch on random maps with up to 1 hall alarm, the guard on, alarm penalty -0.125, 30M steps, seed 2 (smoke run 3 with fewer hall alarms). *What happened:* Caught is 0.77 at the start and 0.89 at the end, timeouts 0.23 to 0.10. Steal begins at 6M to 9M steps (0.06), reaches 0.13 at 9M to 12M and plateaus near 0.2 (0.24 over the last 1M). The hacker holds for 41.87 of 60.98 steps per episode, so the thief gets the painting only some of the time and is caught afterward. The communicator sends 55.86 messages per episode and the hacker only 2.68. *Tags:* catch-limited, chatty-communicator, flat.

- **random-maps/heist_mappo/2026-11-19_17-40-59_random_lr1e-4_gc0-5_ckpt1m_seed2_log_every_update** (FAILED; 30.0M steps; last 1M: win 0.00, caught 0.91, timeout 0.09, steal 0.00). *Purpose:* A repeat of the random-maps, up to 1 hall alarm, guard on, alarm -0.125 MAPPO run (same env and seed 2 as the 09-40-03 run, using default settings), 30M steps. *What happened:* Caught goes from 0.77 to 0.91 and steal stays at 0.00 in every tenth. The hacker starts several holds an episode (holds 2.62, hold_steps only 5.25) with no steal behind them. Alarm trips fall from 0.14 to 0.01, entropy stays about 5.95 and episodes get shorter (ep_len 102.71 to 70.43). The thief never learns to get the painting. *Tags:* never-steals, catch-limited, flat.

- **random-maps/heist_mappo/2026-11-19_17-42-07_random_no_hallalarm_lr1e-4_gc0-5_ckpt1m_seed2_log_every_update** (FAILED; 30.0M steps; last 1M: win 0.00, caught 0.90, timeout 0.10, steal 0.36). *Purpose:* A repeat of smoke run 2 with the guard: random maps with no hall alarms, guard on, alarm -0.125, MAPPO, 30M steps, seed 2 (same env and seed as the 11-18 22-16 run). *What happened:* Steal starts at 6M to 9M steps (0.05) and rises to 0.36 over the last 1M, while caught is 0.74 early and 0.91 at the end. The hacker holds for 35.59 of 60.67 steps per episode. Message use matches the twin: the communicator sends 51.33 messages per episode, hacker_sent falls to 3.49. The result (steal 0.36 vs 0.40 in the twin) is close, so this config reproduces. *Tags:* catch-limited, improving, chatty-communicator.

- **random-maps/heist_mappo/2026-11-20_15-10-31_alarm0-125_lr1e-4_gc0-5_ckpt1m_seed1_log_every_update** (FAILED; 30.0M steps; last 1M: win 0.00, caught 0.92, timeout 0.08, steal 0.00). *Purpose:* MAPPO from scratch on the full environment (random maps, up to 2 hall alarms, guard on, alarm penalty -0.125), 30M steps, seed 1: the team's smoke run 3. *What happened:* Caught climbs from 0.78 to 0.93 and timeouts fall from 0.22 to 0.07, with steal at 0.00 in every tenth. The hacker starts more and more holds (holds 0.41 to 3.68) but hold_steps only reach 8.25 and none yield a steal. Alarm trips drop from 0.22 to 0.02 and TRIP from 0.10 to 0.00. Entropy stays high (5.88 to 5.96), so the policy is barely better than random. *Tags:* never-steals, catch-limited, flat.

- **random-maps/heist_mappo/2026-11-20_15-42-24_random_noguard_stealhold_lr1e-4_gc0-5_ckpt1m_seed1_log_every_update** (FAILED; 30.0M steps; last 1M: win 0.00, caught 0.00, timeout 1.00, steal 0.00). *Purpose:* MAPPO from scratch on random maps with up to 1 hall alarm, guard off, alarm -0.125, with the rule that STEAL needs the hacker's hold; 30M steps, seed 1. *What happened:* Steal is 0.00 in every tenth and timeout 1.00. The hacker holds more and more (holds 1.04 to 15.33, hold_steps 37.40 of 204.92 at the end) and TRIPs 11.17 times per episode, but never lines up a hold with the thief on the painting. The thief's alarm trips fall to 0.03. The communicator sends 185.14 messages per episode and the thief 85.29, so the radio is clogged and drops are high (thief_drop 35.16). *Tags:* never-steals, timeout-limited, TRIP-noise.

### Runs in guard-from-start/

- **guard-from-start/seed1** (FAILED; 40.0M steps; last 1M: win 0.00, caught 0.90, timeout 0.10, steal 0.36). *Purpose:* MAPPO from scratch with the guard on from step 0, random maps with no hall alarms (hall_alarm_cap 0), alarm penalty 0, 40M steps: a test of whether the guard can be learned without a no-guard first stage. *What happened:* Caught falls from 0.64 (first 4M steps) to 0.43 at 20M to 24M while timeouts rise to 0.57 and ep_len from 130.83 to 160.64: the team survives by never finishing. From 28M the hacker starts holding (hold_steps 0.53 to 4.19 to 26.30) and steal appears (0.01, 0.22, then 0.35), but caught jumps back to 0.70 and then 0.88. Last 1M: hold_steps 37.65 of ep_len 60.84, steal 0.36, win 0.00, entropy 4.08. Messages shrink late (comm_sent 147.62 to 60.72). *Tags:* catch-limited, collapse-recovered, improving, no-gate.

### Runs in done-when/

- **done-when/1.10-ippo** (FAILED; 2.1M steps; last 1M: win 0.00, caught 0.00, timeout 1.00, steal 0.19). *Purpose:* A check that the stop_when gate works with IPPO: baseline map, guard off, alarm 0, stop once steal reaches 0.9 over a 200k step window (cap 4M steps). *What happened:* Nothing for 1.5M steps (steal 0.00 to 0.003, alarm_trips about 3.3), then steal jumps to 0.04 at 1.7M to 1.9M and 0.89 at 1.9M to 2.1M, and the gate fires. In the last tenth the hacker holds for 103.63 of 138.00 steps and hacker_sent falls to 7.04. Win 0.00 and timeout 1.00 all the way, ep_len 138.00 (the baseline map limit). The 1M summary is win 0.00, steal 0.20 only because the log is shorter than 2M steps of steal. *Tags:* gate-passed, steals-never-exits, hold-until-timeout.

- **done-when/1.2-seed1** (FAILED; 15.0M steps; last 1M: win 0.00, caught 0.00, timeout 1.00, steal 1.00). *Purpose:* A check of the stop_when gate on the baseline map, guard off, alarm -0.125 (MAPPO): stop when win reaches 0.95 over 1M steps, cap 15M steps. *What happened:* Steal is near 0 until 12M steps (0.64 at 12M to 13.5M), after an earlier phase of long holds with no steal (hold_steps 83.60 at 1.5M to 3M). Steal then reaches 0.999 over the last 1M, but win is 0.00 in every tenth and timeouts 1.00. At the end the hacker TRIPs 20.88 times and holds 21.28 times per episode (hold_steps 64.47 of 138.00), so it spams the alarm action. The thief steals but the team never gets both agents out. *Tags:* gate-failed-cap, steals-never-exits, TRIP-noise, collapse-recovered.

- **done-when/1.2-seed2** (FAILED; 5.6M steps; last 1M: win 0.00, caught 0.00, timeout 1.00, steal 0.00). *Purpose:* A second seed of the win-gated check (baseline map, guard off, alarm -0.125, gate win >= 0.95, cap 15M steps). *What happened:* Steal stays 0.00 to 0.004 over all 5.6M steps and timeout is 1.00. The hacker tries holds and TRIPs early (TRIP 7.31 at 3.4M to 4.0M) but they die out, with holds and TRIP at 0.00 in the last two tenths. Shaping falls from 0.43 to 0.29 as the team drifts away from the route. Message counts rise (thief_sent 67.48 to 115.81). *Tags:* never-steals, timeout-limited, flat.

- **done-when/1.2-seed3** (PARTIAL; 5.6M steps; last 1M: win 0.36, caught 0.00, timeout 0.64, steal 0.99). *Purpose:* A third seed of the win-gated check (baseline map, guard off, alarm -0.125, gate win >= 0.95, cap 15M steps). *What happened:* Steal rises from 0.05 at 1.1M to 1.7M to 0.86 at 2.2M to 2.8M and 0.98 or more after, with long holds (hold_steps 123.62 of 138.00) and the hacker almost silent (hacker_sent 0.96). Win stays 0.00 until the last tenth, where it jumps to 0.65 (timeout 0.35, ep_len 77.00); the 1M mean is 0.36. Alarm trips are 0.15 per episode at the end. *Tags:* improving, steals-never-exits-then-wins, quiet-ground.

- **done-when/1.3-cap0** (FAILED; 0.0M steps; last 1M: win 0.00, caught 0.92, timeout 0.08, steal 0.00). *Purpose:* A 30k step check that the hall_alarm_cap key works (cap 0, random maps, guard on, alarm -0.125) and that the run writes a checkpoint and gate.json; the checkpoint is then loaded by 1.3-nocap. *What happened:* Two rows: caught 0.96 then 0.88, win 0.00, steal 0.00, ep_len 95.06 and 80.29. With the cap at 0 the thief set off 0.06 and 0.15 alarms per episode, lower than the uncapped run (0.48 and 0.54). Entropy is 6.42, an untrained policy. *Tags:* tiny-log, catch-limited.

- **done-when/1.3-nocap** (FAILED; 0.0M steps; last 1M: win 0.00, caught 0.95, timeout 0.05, steal 0.00). *Purpose:* A 30k step check that algorithm.load_path loads the 1.3-cap0 checkpoint and that, with no cap, random maps carry more hall alarms (guard on, alarm -0.125). *What happened:* Two rows: caught 0.94 then 0.96, win 0.00, steal 0.00, ep_len 67.52 and 62.40. Alarm trips are 0.48 and 0.54 per episode against 0.06 and 0.15 in cap0, so hall alarms are present again. The entropy of 6.41 matches an untrained policy, so the digest cannot show that the loaded weights were used. *Tags:* tiny-log, catch-limited.

- **done-when/1.4-restart** (FAILED; 0.2M steps; last 1M: win 0.00, caught 0.00, timeout 1.00, steal 0.99). *Purpose:* A check that a run can restart from a saved checkpoint and stop on a gate: load the noalarm-seed1 checkpoint (15,003,360 steps) on the baseline map, guard off, alarm 0, stop when steal reaches 0.95 over 200k steps. *What happened:* Steal is 0.98 to 1.00 in every tenth, entropy 5.40 to 5.25 (close to the source run's 5.38), alarm_trips about 1.0 per episode, holds 1.00 and hold_steps about 3.5. Win 0.00 and timeout 1.00 with ep_len 138.00. The restart shows the checkpoint loads and the gate fires, not any new learning. *Tags:* gate-passed, steals-never-exits, flat.

- **done-when/noalarm-seed1** (FAILED; 15.0M steps; last 1M: win 0.00, caught 0.00, timeout 1.00, steal 0.99). *Purpose:* A win-gated check (win >= 0.95, cap 15M steps) on the baseline map with the guard off and the alarm penalty 0, to see whether the easier no-penalty setting reaches the gate. *What happened:* Steal is 0.64 in the first 1.5M steps, 0.98 at 1.5M to 3M and about 0.99 for the rest. Win is 0.00 in every tenth (0.001 at 12M to 13.5M), timeout 1.00, ep_len 138.00. Shaping rises from 0.52 to 0.97 and return from -0.89 to 0.98, so the team gets almost all of the route credit but not the final exits. The hacker stops holding long (hold_steps 68.76 early, 3.96 at the end). *Tags:* gate-failed-cap, steals-never-exits, timeout-limited.

- **done-when/pre91-seed1** (FAILED; 15.0M steps; last 1M: win 0.00, caught 0.00, timeout 1.00, steal 0.00). *Purpose:* A 15M step MAPPO control on the baseline map, guard off, alarm -0.125, with no stop_when gate (no gate.json); the name suggests a run from before a change, but the digest does not say which. *What happened:* Steal is 0.23 in the first 1.5M steps and 1.00 at 3M to 4.5M, then collapses to 0.21 at 4.5M to 6.0M and 0.00 at 6.0M to 10.5M (holds 0.00, alarm_trips about 1.0). It recovers to 0.27 and 0.84 at 10.5M to 13.5M and falls to 0.005 in the last tenth. Win is 0.00 and timeout 1.00 throughout. Return swings between 0.10 and -2.84 with entropy 3.76 to 5.65. *Tags:* collapse-recovered, steals-never-exits, no-gate.

### Runs in sanity/

- **sanity/heist_mappo/2026-11-20_20-50-32_baseline_target_refresh_episode_log_seed1** (FAILED; 3.0M steps; last 1M: win 0.00, caught 0.29, timeout 0.71, steal 0.00). *Purpose:* A sanity check of MAPPO on the fixed baseline map (guard on, alarm -0.125) for 3M steps after the target-critic refresh and episode-log fixes (changes 10.13 and 10.14), to confirm training still runs. *What happened:* Caught falls from 0.57 (first 0.3M steps) to 0.32 at 0.3M to 0.6M and then stays about 0.3, with timeouts about 0.7. Steal, holds and TRIP are 0.00 almost the whole run and ep_len is about 122. The policy learns to avoid the guard by wandering, not to do the task. Entropy is 5.78 at the end, still high. *Tags:* never-steals, timeout-limited, flat.

### Runs in smoke/

- **smoke/log_every_update_check** (FAILED; 0.1M steps; last 1M: win 0.00, caught 0.00, timeout 1.00, steal 0.09). *Purpose:* A tiny MAA2C smoke run (60k steps, baseline map, guard off, alarm 0) to check the per-update logging; it is only a code check. *What happened:* Only 10 rows. Steal is between 0.04 and 0.13 per row and there are no wins; every episode times out at ep_len 138.00 (the baseline map's time limit). Alarm trips 1.88 and TRIP 1.15 per episode over the last 1M (whole log) are random behaviour at entropy 6.42. Nothing can be learned in 60k steps. *Tags:* tiny-log, never-steals.

- **smoke/mappo_check** (FAILED; 0.2M steps; last 1M: win 0.00, caught 0.00, timeout 1.00, steal 0.38). *Purpose:* A 200k step smoke check that the MAPPO setup (PPO network, 4 epochs, clip 0.2 on top of the MAA2C config) runs and starts to learn on the baseline map with the guard off and alarm 0. *What happened:* With 31 rows, steal grows from 0.11 in the first tenth to 0.83 in the last, and shaping from 0.43 to 0.51. Win stays 0.00 and every episode times out (ep_len 138.00), as expected this early. Alarm trips rise from 1.90 to 5.72 per episode (penalty is 0) and entropy falls only from 6.39 to 6.00. *Tags:* tiny-log, improving, steals-never-exits.

- **smoke/unavoidable_share/heist_maa2c_seed1** (FAILED; 0.3M steps; last 1M: win 0.00, caught 1.00, timeout 0.00, steal 0.00). *Purpose:* A 300k step smoke check that random maps with an unavoidable hall alarm (share 0.5, hall alarm cap 1, 1000 generation attempts) generate and train, using MAA2C with the guard on. *What happened:* Two rows only (last step 205,632), win 0.00, caught 1.00 in both, steal 0.00. Episodes are short (ep_len 28.15 then 39.21) and alarm_trips are 0.69 and 0.63 per episode, so the guard reaches agents fast on these maps. Too short to say more. *Tags:* tiny-log, catch-limited.

## 3. Trial curricula (the path to the final curriculum)


All runs are MAPPO. Seed 1 unless named (stage1_s2_long and stage2_from_s2_9m are seed 2). 36 digests, one notes file each. "win" is the last-1M-steps win rate. Version order is from the folder names; the nine_stage run was done on Ethan's PC (the others on Aiden's) and its config calls it "the Nov 22 tests", so its place in the timeline is approximate.

**Patterns across the batch**

- Every trial that put a seeing guard (sight 1) in front of a team that had never met one ended near 0 wins for the first 1M to 3M steps. Catches jumped to 0.74 to 0.91 (v5 stage 6, v8 stage 7, v9, v10_spec, v13, e5). The runs that recovered were those that came from a clean-release checkpoint (v11 hold_clean, win 0.97) or that used a still guard first (v15 reached 0.60, nine_stage 5_guard_still 0.60, eight_stage_v1 stage 4 0.60, v2 stage 4 0.69).
- Hold-until-timeout is the main failure shape, with and without a guard: hold_steps of 85 to 183 per episode and timeout 0.57 to 1.00. Seen in stage2_from_s2_9m (win 0.00 for 15M, hold_steps 181.62 of 205.23), e2 to e5, v9_from_stage4, v10_spec, v7_random and nine_stage 7_one_hall_alarm.
- Entropy 0.01 stalled the first stage on random maps (v3: steal 0.90 but win 0.00 at 21.4M). Entropy 0.001 (v4) got win 0.84 at 30M, with wins only starting after about 15M. Stage 1 is also slow and seed-dependent: stage1_s2_long (seed 2, 45M cap) got its first wins after 31M and ended at 0.76; the nine_stage seed 1 reached 0.00 at 30M.
- Training on the fixed baseline map does not transfer: seven_stage_v2 won 0.89 and 0.99 on baseline, then 0.00 for 9M steps on random maps. Conversely the blind guard on baseline (v7_baseline) reached 0.83 in 1M steps and on random maps (v7_random) 0.003.
- The alarm penalty -0.5 stage (hold_clean) is what fixed "steals but never exits": nine_stage 2_hold (penalty -0.125) stayed at win 0.00 for 10M steps with hold_steps rising to 101.39, then 3_hold_clean (-0.5) went from 0.00 to 0.87 in 15M. v11 got 0.97 from a stage-2 checkpoint in 10.7M steps.
- Forcing an unavoidable hall alarm hurt every time it was tried: nine_stage 7 (win 0.00) and 8 (0.14), v17 (0.19), e1 to e5 (0.93 with alarm_trips 1.89, then collapses to 0.00 to 0.08). The eight_stage runs set the share to 0 and got 0.46 and 0.50 (one alarm) and 0.41 and 0.43 (two alarms).
- A cheaper catch (-0.25) did not help alone: v10_soft_catch win 0.01 (v10_spec, -1, 0.00); v14 (-0.25) 0.10 against v13 (-1) 0.01 on the slow guard. Time on the still guard did: v15 gave 20M steps and got 0.60.
- Patrol speed ladder: still guard 0.60 to 0.69, patrol 0.1 about 0.48 to 0.67, patrol 0.25 about 0.01 to 0.10 (v8, v13, v14, and v5 stage 6 at 0.00). Patrol 0.1 was the largest patrol the team could follow.
- Data problems: (1) The digests for nine_stage 2_hold, 6_guard_slow, 9_full and eight_stage_v1 8_full show no outcome columns. results.csv in those folders has the columns, with space-padded headers and the names `heist/mean_win` and so on, so the digest builder missed them. I read the numbers from results.csv for those stages. Check the final-run digests for the same gap. (2) The digest's `return` column looks like the sum over the three agents: all-timeout stages sit near -2.6 while an eval episode that times out without a steal returns -0.96 for one agent (slow_guard_v1 episodes.csv). (3) Several logs stop early with no gate.json (v8 7_guard_slow at 11.7M, v9 from_sight0 at 9.7M, v17 at 13.4M, e4 at 5.4M, v7_random incomplete1 at 1.9M, seven_stage_v2 stage 3 at 9.0M). (4) e3, e4 and e5 load `model_s9019920.pt` from e2, an intermediate checkpoint taken before e2's collapse (e2's own gate.json says 15.0M steps). (5) Eval map names changed between archived evals (see question 3).
- Surprise: positive shaped returns in stages that mostly end in a catch (v12 return 0.84 at win 0.25 and caught 0.68; v6 5_guard_blind 1.52 at win 0.37 and caught 0.62). That is the reward flaw the final curriculum fixes.

**1. Timeline in version order**

| Trial | Change from the one before | What happened |
| --- | --- | --- |
| seven_stage_v2 | First curriculum: baseline map, no guard; hold; then random maps | Baseline stages won (0.89, 0.99); random maps 0.00 over 9.0M steps. Move: train on random maps from stage 1. |
| random_first_v3 | Stage 1 on random maps, entropy 0.01 | Steal 0.90 but win 0.00 at 21.4M. Move: lower entropy. |
| random_first_v4 | Entropy 0.001 | Win 0.84 at 30M, wins only after about 15M; gate 0.9 missed. |
| random_first_v5 | Continue v4: hold, one and two hall alarms, blind guard, slow guard 0.25, spec guard on baseline, full | Stages 2 to 4 at 0.96, 0.90, 0.90; then 0.00 in every guard stage (caught 0.60 to 0.85, steal falling to 0.00). Move: stronger alarm penalty, softer guard steps. |
| random_first_v6 | Hall stages at -0.5 penalty, then blind guard | Stages 3 and 4 at 0.90 and 0.95 but alarm_trips still 1.04 and 1.40; blind guard 0.37 (caught 0.62) at 10M, better than v5. |
| early_guard_v7 | Blind guard straight after hold, no hall alarms; baseline and random versions | Baseline 0.83 in 1M steps; random 0.003 (caught 0.68, timeout 0.32). Random maps stay the hard case. |
| random_first_v8 | v6 blind guard for 20M more, then slow guard 0.25 | Blind guard 0.62 (caught 0.35); slow guard 0.02 (caught 0.74). |
| guard_still_v9 | Still guard (patrol 0) from v8's blind checkpoint, and from v6's stage 4 | From the blind checkpoint 0.35 and rising; from stage 4, 0.00 with timeout 0.69. |
| guard_first_v10 | Guard straight after hold: spec (-1) and soft catch (-0.25), still guard | Spec 0.00; soft catch 0.01. |
| clean_release_v11 | Hold_clean (-0.5) first, then blind guard | hold_clean 0.97 (gate passed at 10.7M); blind guard 0.28. |
| guard_first_v12 | Still guard from v11 | 0.25 and rising, caught 0.68. |
| guard_first_v13 / v14 | Slow guard 0.25 from v12; v14 with catch -0.25 | v13 0.01; v14 0.10. Both fail. |
| guard_first_v15 | More time on the still guard (20M, gate 0.6) | 0.60, gate passed at 12.2M. |
| guard_first_v16 | Patrol 0.1 | 0.48 (band 0.44 to 0.54). |
| hall_alarms_v17 | One hall alarm, half the maps with an unavoidable alarm | 0.19 and flat; stopped at 13.4M. |
| hold_lesson_e1 to e5 (about Nov 22 to 23, guard off except e5) | Unavoidable mid-map hall alarm on every map; penalties -0.5 and -0.125; e5 adds a still guard | e1 0.93 (alarm_trips 1.89); e2 collapsed to 0.08 after 12M; e3 0.005; e4 0.008; e5 0.00 (stopped stealing). The hold was never learned cleanly. |
| stage1_s2_long, stage2_from_s2_9m (seed 2) | Stage 1 for 45M steps; then stage 2 from the 9M checkpoint | 0.76 at 45M, wins after 31M; the 9M checkpoint (hacker holding for the whole episode) gave 0.00 for 15M. |
| nine_stage_slow_guard_v1 (Ethan) | Nine stages: blind guard, still, slow 0.1, unavoidable alarms 0.5 | Stage 1 0.00 and 2_hold 0.00, hold_clean 0.87, blind 0.60, still 0.60, slow 0.50, one hall 0.00, two hall 0.14, full 0.47. |
| eight_stage_still_guard_v1 | Drop the blind stage; still guard first; catch -1.5 and steal 0 from slow; no forced unavoidable alarms | still 0.60, slow 0.52, one hall 0.46, two hall 0.41, full 0.54. |
| eight_stage_still_guard_v2 | Add catch gates (still: at most 0.2, slow: at most 0.25) | still 0.69, slow 0.67, one hall 0.50, two hall 0.43, full 0.55. Became final.yaml. |

**2. Lessons in the final.yaml header against the data**

- Blind guard (sight 0) taught the team that standing next to the guard is safe: partly shown. Each time the guard went from sight 0 to sight 1 the catch share jumped: v8 stage 6 ended at win 0.62 and caught 0.35, then v8 stage 7 began at win 0.05 and caught 0.91 (first block 0.905), and v9_from_sight0 began at win 0.10 and caught 0.85. nine_stage went from blind (0.60) to still (starts 0.39, caught 0.56) and recovered to 0.60. The digests do not show the behaviour itself (standing next to the guard) and the comparison with the still-first runs is confounded by hold_clean: eight_stage_v1 stage 4 (no blind stage, from hold_clean) started at win 0.15 and reached 0.60, while v9_from_stage4 (no blind stage, no hold_clean) went to 0.00.
- With the spec's rewards a catch after the steal still paid, and a catch before the steal beat a timeout: shown, but only in the archived evaluation, not in the digests. slow_guard_v1/episodes.csv (nine_stage 9_full): 179 episodes that stole and were caught averaged a shaped return of +0.16 (header says +0.17); 1,322 caught without stealing averaged -0.92 against -0.96 for 698 timeouts without a steal (a 0.04 edge). In the digests the same effect shows as positive returns in catch-heavy stages: v12 return 0.84 at win 0.25 and caught 0.68, v14 1.45 at win 0.10 and caught 0.76 (catch -0.25 there), v6 5_guard_blind 1.52 at win 0.37 and caught 0.62.
- Hiding until the time limit: shown, with the spec's catch = timeout = -1 rewards. v9_from_stage4: timeout 0.69 and steal 0.02, hold_steps 113.67 of 156.68. v10_spec: timeout 0.80 at 3-4M, steal 0.04. e5: timeout 0.87, steal 0.00, hold_steps 154.98. nine_stage 7_one_hall_alarm: timeout 0.66, hold_steps 146.59 of 159.01. In eight_stage_v1 (catch -1.5, timeout -1) the timeout gate (at most 0.15) failed in stages 6 and 7 (0.17 and 0.24), so the team still drifted to timeouts when the timeout was the cheaper loss. The claim about two of three MAPPO seeds in guard_still is from final_v1_equal_catch_timeout, which is not in this batch.
- Timeout should cost more than a catch: supported only indirectly. eight_stage_v1 and v2 trained the slow stages with catch -1.5 and timeout -1 and kept timeouts at 0.07 (stage 5) to 0.23 (stage 7); no trial in this batch had timeout dearer than catch, so the digests cannot show the effect of the later change.
- Steal reward 0 from guard_slow on: consistent but not a controlled test. In eight_stage_v1 stage 5 the steal reward went to 0 and win only fell from 0.60 to 0.52, with steal still 0.69; in v2 win stayed 0.59 to 0.67 with steal 0.76. The team still steals without the reward, because the steal is on the route to a win.
- No forced unavoidable alarms: strongly shown. With a 0.5 share: nine_stage 7 win 0.00 (timeout 0.66) and 8 win 0.14, v17 0.19. With share 0: eight_stage_v1 stages 6 and 7 at 0.46 and 0.41, v2 at 0.50 and 0.43. The hold lesson (e1 to e5, share 1.0) never produced a clean hold: best was e1 with alarm_trips 1.89 per episode, and e2 to e4 collapsed into holding for 175 to 183 steps.
- Entropy 0.001 everywhere (header `common`): shown. v3 (0.01) 0.00 at 21.4M against v4 (0.001) 0.84 at 30M, and the nine_stage config note says 0.01 drove two runs to near-uniform actions.
- The header does not mention, but the digests show, that a stage-1 checkpoint must not be used before the team has learned to exit (stage2_from_s2_9m, win 0.00) and that stage 1 can fail at its cap (nine_stage 1 had win 0.00 at 30M and was rescued by hold_clean). The final curriculum has `on_cap: continue`, which matches this.

**3. The direct parent: eight_stage_still_guard_v2**

Per the archive README, eight_stage_still_guard_v2 is the file that became final.yaml. Its chain: nine_stage_slow_guard_v1 stages 1 to 3 (3_hold_clean win 0.87 at the end), then eight_stage_v1 stage 4 (win 0.60), then v2 stage 4 onward. Its stages 1 to 3 are the nine_stage run's, which the final curriculum reuses in design.

Win rate in its stages (last 1M, from the digest):

| Stage | Win | Caught | Timeout | Gate |
| --- | --- | --- | --- | --- |
| 4_guard_still (patrol 0) | 0.69 | 0.20 | 0.11 | passed at 8.96M |
| 5_guard_slow (patrol 0.1, catch -1.5, steal 0) | 0.67 | 0.27 | 0.07 | failed at 15M cap (caught 0.273 above 0.25) |
| 6_one_hall_alarm | 0.50 | 0.39 | 0.11 | passed at 1.37M |
| 7_two_hall_alarms | 0.43 | 0.34 | 0.23 | failed at 15M cap (timeout above 0.15) |
| 8_full (39.3M steps, no gate) | 0.55 | 0.30 | 0.15 | none |

Archived evaluation: `outputs/_archive/eval/still_guard_first_v2_randmaps` (run column: eight_stage_still_guard_v2 8_full, checkpoint 39,271,392, 500 episodes per map). Win by map: baseline 0.93, eval_no_alarms 0.54, eval_one_alarm_avoidable 0.32, eval_one_alarm_avoidable_large 0.58, eval_two_alarms_avoidable 0.19, rand_232090_two_alarms 0.43, rand_511533_no_alarms 0.61, rand_678681_one_alarm 0.61. The mean over the 7 non-baseline maps (my arithmetic) is 0.47. Caught is 0.21 to 0.52 on those maps and timeout 0.01 to 0.29. The weakest map is eval_two_alarms_avoidable (0.19, caught 0.52, alarm_trips 0.38, hold_steps 104.71 per episode); the strongest is baseline. Training on random maps gave 0.55 in the last 1M steps, so the held-out maps are a little lower.

Other archived evaluations, matched by the `run` column:

- `slow_guard_v1` is nine_stage_slow_guard_v1 9_full (48.35M steps). Win: baseline 0.90, eval_no_alarms 0.50, eval_one_alarm_avoidable 0.34, eval_one_alarm_unavoidable 0.00, eval_one_alarm_unavoidable_large 0.00, eval_two_alarms_avoidable 0.83, eval_two_alarms_unavoidable 0.00. The three maps with an unavoidable alarm are all 0.00 (caught 0.60 to 0.68, timeout 0.32 to 0.40).
- `still_guard_first_v1`, `still_guard_first_v1_newmaps` and `still_guard_first_v1_randmaps` are all eight_stage_still_guard_v1 8_full (48.59M steps). Win on the shared maps: baseline 0.98, eval_no_alarms 0.43, eval_one_alarm_avoidable 0.57, eval_two_alarms_avoidable 0.85 in the first file, 0.02 in newmaps and 0.24 in randmaps. randmaps extras: eval_one_alarm_avoidable_large 0.46, rand_232090_two_alarms 0.27, rand_511533_no_alarms 0.84, rand_678681_one_alarm 0.61 (mean of its 7 non-baseline maps 0.49, my arithmetic). newmaps: eval_one_alarm_avoidable_large 0.00 and eval_two_alarms_avoidable_large 0.85.
- Warning: the same map name gives different results across these files (eval_two_alarms_avoidable 0.85, 0.02 and 0.24 for the same v1 checkpoint; the 0.85 of the first file reappears as `eval_two_alarms_avoidable_large` in newmaps). The map files were renamed or replaced between evaluations, so win rates are comparable across trials only when the run and the evaluation file are the same. Only the baseline map (0.90 to 0.98 for all three runs, 0.93 for v2) looks stable. v1 and v2 are not directly comparable on the non-baseline maps.

### _archive/curriculum/clean_release_v11/heist_mappo/seed1

*Purpose:* Test the -0.5 alarm penalty in a stage before the guard (3_hold_clean) to teach the hacker to release cleanly, then try a blind guard on random maps with no hall alarms.

**What happened:** The -0.5 penalty worked: win 0.97 and alarm_trips down to 0.20 (the gate passed at 10.69M). The blind guard that followed was not learned: win 0.29 at the end, with 0.64 of episodes ending in a catch.

| Stage | Steps (M) | Gate | Win | Caught | Timeout | Steal | Alarm trips | Hold steps | Episode steps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3_hold_clean | 10.7 | passed | 0.97 | 0.00 | 0.03 | 0.99 | 0.20 | 22.9 | 74.5 |
| 4_guard_blind_painting_only | 10.0 | not passed | 0.28 | 0.64 | 0.08 | 0.56 | 0.10 | 45.0 | 81.9 |

Win, caught, timeout and steal are shares of episodes over the stage's last 1M steps.

- **3_hold_clean** (LEARNED; gate-passed, improving): Alarm penalty -0.5, no guard, random maps, no hall alarms. Win starts at 0.93 and ends at 0.97; alarm_trips fall from 0.40 to 0.20 and hold_steps from 36.30 to 22.90, so the hold gets shorter and cleaner. Gate passed at 10.69M steps (win 0.97, alarm_trips 0.1991). The communicator sends about 69 messages per episode and the ground agents about 2 or less.
- **4_guard_blind_painting_only** (WEAK; catch-limited, collapse-recovered, gate-failed-cap): Blind guard (sight 0) with penalty back to -0.125. Win starts at 0.21 (caught 0.74), sinks to 0.01 at 4-5M with timeouts at 0.35 and steal 0.11, then recovers to 0.28 with steal 0.56. Caught stays 0.64 at the end, ep_len 81.86. The gate (win 0.6) failed at the cap.

Videos (decoded frame by frame; whole episodes only):

| Stage | Videos | Episodes | Win | Caught | Timeout | Painting stolen | Mean steps holding the painting's alarm | Timeouts with that alarm still held at the end | Timeouts with the thief already out |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3_hold_clean | 3 | 19 | 19 | 0 | 0 | 19 | 27 of 75 | none | none |
| 4_guard_blind_painting_only | 3 | 16 | 1 | 14 | 1 | 3 | 39 of 67 | 0 of 1 | 0 of 1 |


### _archive/curriculum/early_guard_v7_baseline/heist_mappo/seed1

*Purpose:* Test adding the blind guard (sight 0) straight after the no-guard hold stage, on the fixed baseline map with no hall alarms, starting from random_first_v5's stage 2 checkpoint.

**What happened:** On the baseline map the team learned the blind guard fast: win 0.35 to 0.94 within 1M steps and the gate passed. The same step on random maps (early_guard_v7_random) failed, so the baseline map is far easier than random maps.

| Stage | Steps (M) | Gate | Win | Caught | Timeout | Steal | Alarm trips | Hold steps | Episode steps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3_guard_blind_early | 1.0 | passed | 0.83 | 0.17 | 0.00 | 0.93 | 0.04 | 16.0 | 46.1 |

Win, caught, timeout and steal are shares of episodes over the stage's last 1M steps.

- **3_guard_blind_early** (LEARNED; gate-passed, improving, shock-recovered): Guard on, sight radius 0, baseline map, alarm penalty -0.125. Win starts at 0.35 with caught 0.64 and rises to 0.94 with caught 0.06 by 0.9-1.0M; the gate (win 0.7, alarm_trips 0.5) passed after 1.0M steps with last-1M win 0.83. Alarm_trips are only 0.04 and messages are tiny (thief_sent 1.12, hacker_sent 0.12 at the end), so the learned play is almost silent. Steal climbs from 0.53 to 0.98.


### _archive/curriculum/early_guard_v7_random/heist_mappo/seed1

*Purpose:* Same blind-guard stage as early_guard_v7_baseline but on random maps (no hall alarms), to see if the guard can be added early on the maps that matter.

**What happened:** It failed: win fell from 0.09 to about 0.00 and stayed there for 10M steps (caught about 0.70, timeout about 0.30). A second log in the folder is an earlier stopped attempt with the same settings that shows the same decline.

| Stage | Steps (M) | Gate | Win | Caught | Timeout | Steal | Alarm trips | Hold steps | Episode steps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3_guard_blind_early | 10.0 | not passed | 0.00 | 0.68 | 0.32 | 0.61 | 0.05 | 85.5 | 107.3 |
| 3_guard_blind_early_incomplete1 | 1.9 | stopped early | 0.00 | 0.73 | 0.27 | 0.44 | 0.05 | 81.1 | 100.9 |

Win, caught, timeout and steal are shares of episodes over the stage's last 1M steps.

- **3_guard_blind_early** (FAILED; catch-limited, hold-until-timeout, collapse, gate-failed-cap): Guard sight 0 on random maps. Win is 0.09 in the first 1M steps and 0.00 from 1M on; caught 0.68 and timeout 0.32 in the last 1M. The hacker holds for 85.46 of 107.27 steps per episode, and steal stays about 0.44 to 0.61, so the team steals but does not get out. Thief messages grow from 1.26 to 18.51 per episode while drops rise to 5.17.
- **3_guard_blind_early_incomplete1** (FAILED; catch-limited, hold-until-timeout, collapse): An earlier try with identical settings, stopped at 1.9M steps (no gate.json). Win starts at 0.22 and reaches 0.00 by about 1M; caught 0.73 and timeout 0.27 in the last 1M, hold_steps 81.09 of 100.85. Ep_len grows from 40 to 109 as the team learns to stall instead of racing to the exit.

Videos (decoded frame by frame; whole episodes only):

| Stage | Videos | Episodes | Win | Caught | Timeout | Painting stolen | Mean steps holding the painting's alarm | Timeouts with that alarm still held at the end | Timeouts with the thief already out |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3_guard_blind_early | 3 | 13 | 0 | 10 | 3 | 7 | 90 of 107 | 3 of 3 | 1 of 3 |


### _archive/curriculum/eight_stage_still_guard_v1/heist_mappo/seed1

*Purpose:* First eight-stage curriculum with the still guard before the slow guard: stages 4 to 8 (still guard, slow guard with catch -1.5 and steal reward 0, one hall alarm, two hall alarms, full), started from nine_stage_slow_guard_v1's stage 3 checkpoint.

**What happened:** This ordering worked: a still guard first (win 0.60), then patrol 0.1 with only a small drop (win 0.52), then hall alarms at win 0.47 and 0.41. The 8_full stage reached win 0.54 in its last 1M steps (from results.csv; the digest has no columns for it). The timeout reward (-1) was cheaper than a catch (-1.5), which the team fixed in later versions.

| Stage | Steps (M) | Gate | Win | Caught | Timeout | Steal | Alarm trips | Hold steps | Episode steps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 4_guard_still | 15.3 | passed | 0.60 | 0.31 | 0.09 | 0.73 | 0.07 | 25.3 | 68.3 |
| 5_guard_slow | 1.0 | passed | 0.52 | 0.42 | 0.07 | 0.69 | 0.08 | 19.9 | 61.8 |
| 6_one_hall_alarm | 15.0 | not passed | 0.46 | 0.36 | 0.17 | 0.59 | 0.15 | 41.3 | 83.3 |
| 7_two_hall_alarms | 15.0 | not passed | 0.41 | 0.36 | 0.24 | 0.55 | 0.15 | 46.3 | 92.5 |
| 8_full | 48.6 | none | 0.53 | 0.28 | 0.19 | 0.63 | 0.11 | 43.2 | 81.7 |

Win, caught, timeout and steal are shares of episodes over the stage's last 1M steps.

- **4_guard_still** (PARTIAL; catch-limited, improving, gate-passed, shock-recovered): Still guard (patrol 0), no hall alarms, caught -1, from the 3_hold_clean checkpoint of the nine-stage run. Win starts at 0.15 (caught 0.76) and dips to 0.09 at 1.5-3.1M with timeouts at 0.25, then climbs steadily to 0.60 with caught 0.31 and timeout 0.09. Gate (win 0.6, timeout 0.15) passed at 15.35M steps. Ground messages stay near 3 and 0.4 per episode.
- **5_guard_slow** (PARTIAL; catch-limited, flat, gate-passed): Patrol probability 0.1, caught -1.5, steal reward 0. Win starts at 0.52 (only a small drop from 0.60) and stays 0.45 to 0.57; last-1M win 0.52 with caught 0.42 and timeout 0.07. The gate passed after 1.0M steps. Steal is 0.69 although it no longer pays.
- **6_one_hall_alarm** (PARTIAL; timeout-limited, improving, gate-failed-cap): hall_alarm_cap 1, no forced unavoidable alarms. Win starts at 0.35 and rises to 0.47 (last-1M 0.46); caught falls from 0.45 to 0.36 and timeout stays 0.17 to 0.25. Alarm_trips are 0.15 per episode. The gate (timeout 0.15) failed at the 15M cap, with last timeout 0.17.
- **7_two_hall_alarms** (PARTIAL; timeout-limited, flat, gate-failed-cap): Up to 2 hall alarms. Win starts at 0.36 and ends at 0.41 (last-1M); caught 0.36 and timeout 0.24. The gate failed at the cap with timeout 0.24 (limit 0.15). Alarm_trips stay about 0.15.
- **8_full** (PARTIAL; catch-limited, improving, no-gate): Full environment, no gate, 48.6M steps. The digest has no outcome columns for this stage (a column-name parsing gap), so these numbers come from results.csv. Win starts at 0.43 and rises slowly to 0.51 (last-1M 0.54), caught falls from 0.34 to 0.28 (last-1M 0.28) and timeout stays 0.19 to 0.23. Steal about 0.63 and alarm_trips 0.11 in the last 1M.

Videos (decoded frame by frame; whole episodes only):

| Stage | Videos | Episodes | Win | Caught | Timeout | Painting stolen | Mean steps holding the painting's alarm | Timeouts with that alarm still held at the end | Timeouts with the thief already out |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 4_guard_still | 5 | 32 | 13 | 17 | 2 | 21 | 30 of 60 | 2 of 2 | 0 of 2 |
| 6_one_hall_alarm | 4 | 21 | 10 | 7 | 4 | 13 | 18 of 86 | 0 of 4 | 0 of 4 |
| 7_two_hall_alarms | 4 | 25 | 10 | 11 | 4 | 12 | 16 of 62 | 1 of 4 | 0 of 4 |
| 8_full | 16 | 89 | 58 | 20 | 11 | 63 | 25 of 68 | 5 of 11 | 0 of 11 |


### _archive/curriculum/eight_stage_still_guard_v2/heist_mappo/seed1

*Purpose:* Second eight-stage curriculum (the direct parent of the final curriculum): stages 4 to 8, continuing from eight_stage_still_guard_v1's still-guard checkpoint, with an added catch gate (caught at most 0.2 then 0.25) so the team must learn to avoid the guard and not just reach a win rate.

**What happened:** The best guard result of any trial: win 0.69 against the still guard, 0.67 against the slow guard (patrol 0.1), 0.50 and 0.43 with one and two hall alarms, and 0.55 in the full environment. Catch gates and a catch cost of -1.5 held catches to 0.20 to 0.34 per stage. This became the final curriculum with stages 1 to 3 added in front.

| Stage | Steps (M) | Gate | Win | Caught | Timeout | Steal | Alarm trips | Hold steps | Episode steps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 4_guard_still | 9.0 | passed | 0.69 | 0.20 | 0.11 | 0.79 | 0.07 | 23.0 | 69.6 |
| 5_guard_slow | 15.0 | not passed | 0.66 | 0.27 | 0.07 | 0.76 | 0.07 | 13.3 | 52.6 |
| 6_one_hall_alarm | 1.4 | passed | 0.50 | 0.39 | 0.11 | 0.62 | 0.34 | 23.2 | 69.5 |
| 7_two_hall_alarms | 15.0 | not passed | 0.43 | 0.34 | 0.23 | 0.57 | 0.14 | 55.1 | 92.7 |
| 8_full | 39.3 | none | 0.55 | 0.30 | 0.14 | 0.66 | 0.19 | 33.7 | 72.3 |

Win, caught, timeout and steal are shares of episodes over the stage's last 1M steps.

- **4_guard_still** (PARTIAL; catch-limited, improving, gate-passed): Still guard (patrol 0), caught -1, no hall alarms, from v1's stage 4 checkpoint. Win starts at 0.62 (a head start) and rises to 0.69 in the last 1M (peak 0.70 at 3.6-4.5M); caught falls from 0.29 to 0.20 and timeout stays 0.08 to 0.12. The gate (win 0.6, timeout 0.15, caught 0.2) passed at 8.96M steps. Thief messages are about 3 and hacker messages 0.47 per episode.
- **5_guard_slow** (PARTIAL; catch-limited, improving, gate-failed-cap): Patrol probability 0.1, caught -1.5, steal reward 0. Win starts at 0.59 (small drop from 0.69) and rises to 0.66 (last-1M 0.67); caught falls from 0.33 to 0.27 and timeout is 0.07. The gate failed at the 15M cap only because caught (0.273) stayed above the 0.25 limit. Hold_steps fall from 18.61 to 13.34 per episode and ep_len from 61.5 to 52.6.
- **6_one_hall_alarm** (PARTIAL; catch-limited, flat, gate-passed): One hall alarm, no forced unavoidable alarms. Win starts at 0.49 and ends at 0.50 (last-1M); caught 0.39, timeout 0.11, alarm_trips 0.35. The gate (win 0.5, timeout 0.15) passed after 1.37M steps.
- **7_two_hall_alarms** (PARTIAL; timeout-limited, improving, gate-failed-cap): Up to 2 hall alarms. Win starts at 0.35 (timeout 0.30) and rises to 0.44 in the last 1M with timeout 0.23 and caught 0.34. Hold_steps fall from 66.90 to 54.29. The gate failed at the 15M cap because timeout stayed above 0.15.
- **8_full** (PARTIAL; improving, no-gate): Full environment, no gate, 39.3M steps. Win starts at 0.46 and rises slowly to 0.54 (last-1M 0.55); caught 0.34 down to 0.30 (last-1M 0.30) and timeout 0.20 down to 0.17 (last-1M 0.15). Steal 0.67, alarm_trips 0.19, entropy falls to 1.64.

Videos (decoded frame by frame; whole episodes only):

| Stage | Videos | Episodes | Win | Caught | Timeout | Painting stolen | Mean steps holding the painting's alarm | Timeouts with that alarm still held at the end | Timeouts with the thief already out |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 4_guard_still | 2 | 12 | 9 | 2 | 1 | 10 | 45 of 70 | 0 of 1 | 0 of 1 |
| 5_guard_slow | 4 | 26 | 16 | 10 | 0 | 23 | 17 of 59 | none | none |
| 7_two_hall_alarms | 4 | 23 | 10 | 9 | 4 | 14 | 15 of 80 | 1 of 4 | 0 of 4 |
| 8_full | 13 | 88 | 47 | 32 | 9 | 60 | 16 of 60 | 1 of 9 | 0 of 9 |


### _archive/curriculum/guard_first_v10_soft_catch/heist_mappo/seed1

*Purpose:* Add a still guard (patrol 0, sight 1) right after the no-guard hold stage on random maps with no hall alarms, with the catch penalty softened from -1 to -0.25, to see if a cheaper catch keeps the team stealing.

**What happened:** It did not help: win stayed at about 0.01 for 10M steps, and the team still lost 0.70 of episodes to a catch and 0.29 to timeouts. A cheap catch alone did not teach the team to get past a still guard.

| Stage | Steps (M) | Gate | Win | Caught | Timeout | Steal | Alarm trips | Hold steps | Episode steps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3_guard_painting_only | 10.0 | not passed | 0.01 | 0.70 | 0.29 | 0.48 | 0.18 | 76.6 | 106.1 |

Win, caught, timeout and steal are shares of episodes over the stage's last 1M steps.

- **3_guard_painting_only** (FAILED; catch-limited, hold-until-timeout, flat, gate-failed-cap): Guard on, patrol probability 0, caught reward -0.25, started from v5's stage 2 checkpoint. Win is 0.02 in the first 1M steps and 0.01 in the last 1M; caught goes 0.80, 0.52 low at 5-6M, and ends at 0.70, timeout 0.29. Steal is 0.41 at the start and 0.48 at the end, so the thief still takes the painting but the pair do not get out. Hold_steps are 76.60 of 106.08 episode steps, thief_sent rises from 6.84 to about 44 to 64 messages per episode.

Videos (decoded frame by frame; whole episodes only):

| Stage | Videos | Episodes | Win | Caught | Timeout | Painting stolen | Mean steps holding the painting's alarm | Timeouts with that alarm still held at the end | Timeouts with the thief already out |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3_guard_painting_only | 3 | 20 | 0 | 19 | 1 | 4 | 25 of 60 | 1 of 1 | 1 of 1 |


### _archive/curriculum/guard_first_v10_spec/heist_mappo/seed1

*Purpose:* Same as guard_first_v10_soft_catch but with the spec's catch reward (-1): a still guard on random maps with no hall alarms, right after the no-guard hold stage.

**What happened:** A complete failure: win was 0.04 in the first 1M steps and exactly 0.00 afterwards. The team learned to avoid being caught by not stealing (steal fell to 0.04), then timeouts took 0.57 to 0.80 of episodes.

| Stage | Steps (M) | Gate | Win | Caught | Timeout | Steal | Alarm trips | Hold steps | Episode steps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3_guard_painting_only | 10.0 | not passed | 0.00 | 0.43 | 0.57 | 0.13 | 0.02 | 90.0 | 147.0 |

Win, caught, timeout and steal are shares of episodes over the stage's last 1M steps.

- **3_guard_painting_only** (FAILED; never-steals, timeout-limited, hold-until-timeout, collapse, gate-failed-cap): Still guard, sight 1, caught -1. Steal falls from 0.42 to 0.04 by 3-4M and caught from 0.79 to 0.20, while timeout climbs from 0.17 to 0.80. Ep_len is about 170 and the communicator sends about 154 messages per episode. In the last 2M steps the team starts stealing again (steal 0.13, caught 0.43, hold_steps 90.05) but win stays 0.00.

Videos (decoded frame by frame; whole episodes only):

| Stage | Videos | Episodes | Win | Caught | Timeout | Painting stolen | Mean steps holding the painting's alarm | Timeouts with that alarm still held at the end | Timeouts with the thief already out |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3_guard_painting_only | 3 | 7 | 0 | 4 | 3 | 0 | 30 of 153 | 0 of 3 | 0 of 3 |


### _archive/curriculum/guard_first_v12_still/heist_mappo/seed1

*Purpose:* Continue v11's chain (clean release, then blind guard) with a still guard (patrol 0, sight 1), random maps with no hall alarms ("painting only"), spec rewards.

**What happened:** The team slowly improves with a still guard (win 0.11 to 0.25 over 10M steps) but 0.68 of episodes still end in a catch and the 0.5 gate was not met. This is the first run where a sight-1 guard did not end at near 0.00 win, so the blind-then-still order helped.

| Stage | Steps (M) | Gate | Win | Caught | Timeout | Steal | Alarm trips | Hold steps | Episode steps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 5_guard_still_painting_only | 10.0 | not passed | 0.25 | 0.68 | 0.08 | 0.57 | 0.06 | 40.9 | 75.5 |

Win, caught, timeout and steal are shares of episodes over the stage's last 1M steps.

- **5_guard_still_painting_only** (WEAK; catch-limited, improving, collapse-recovered, gate-failed-cap): Win starts at 0.11 (caught 0.79) and dips to 0.07 at 2-3M with timeouts at 0.38, then rises to 0.25 in the last 1M with steal at 0.57. Caught is 0.68 and timeout 0.08 at the end. The thief's messages peak at 64.36 per episode at 4-5M and fall to 3.72 by the end, so a quiet policy appears with the improvement. Entropy peaks at 4.09, then falls to 2.91.

Videos (decoded frame by frame; whole episodes only):

| Stage | Videos | Episodes | Win | Caught | Timeout | Painting stolen | Mean steps holding the painting's alarm | Timeouts with that alarm still held at the end | Timeouts with the thief already out |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 5_guard_still_painting_only | 3 | 13 | 2 | 10 | 1 | 6 | 32 of 94 | 0 of 1 | 0 of 1 |


### _archive/curriculum/guard_first_v13_slow/heist_mappo/seed1

*Purpose:* Move v12's still-guard checkpoint (win 0.25) to a slow guard (patrol probability 0.25), still painting-only maps, spec rewards.

**What happened:** Failed and got worse: win fell from 0.16 to 0.01 over 10M steps with caught staying at about 0.78. A guard that moves even a quarter of the time beat the team.

| Stage | Steps (M) | Gate | Win | Caught | Timeout | Steal | Alarm trips | Hold steps | Episode steps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 6_guard_slow_painting_only | 10.0 | not passed | 0.01 | 0.78 | 0.20 | 0.52 | 0.02 | 58.6 | 82.5 |

Win, caught, timeout and steal are shares of episodes over the stage's last 1M steps.

- **6_guard_slow_painting_only** (FAILED; catch-limited, declining, never-exits, gate-failed-cap): Win starts at 0.16 and declines every block to 0.01 (last-1M); caught is 0.80 at the start and 0.79 at the end, timeout rises from 0.04 to 0.20. Steal stays near 0.45 to 0.52, so the thief keeps taking the painting but is caught on the way out. Hold_steps grow from 24.70 to 58.57 of 82.47 steps. Ground-agent messages fall to about 7 (thief) and 0.90 (hacker).

Videos (decoded frame by frame; whole episodes only):

| Stage | Videos | Episodes | Win | Caught | Timeout | Painting stolen | Mean steps holding the painting's alarm | Timeouts with that alarm still held at the end | Timeouts with the thief already out |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 6_guard_slow_painting_only | 3 | 17 | 1 | 16 | 0 | 9 | 33 of 74 | none | none |


### _archive/curriculum/guard_first_v14_slow_soft_catch/heist_mappo/seed1

*Purpose:* Retry v13's slow-guard stage with the catch reward softened from -1 to -0.25, to see if the team keeps trying when a catch is cheaper.

**What happened:** Win stayed at 0.10 to 0.16 and ended at 0.10, better than v13's 0.01 but far from the 0.5 gate. The cheaper catch kept the team from giving up but did not make it win; 0.76 of episodes still end in a catch.

| Stage | Steps (M) | Gate | Win | Caught | Timeout | Steal | Alarm trips | Hold steps | Episode steps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 6_guard_slow_soft_catch | 10.0 | not passed | 0.10 | 0.76 | 0.14 | 0.53 | 0.04 | 49.7 | 71.0 |

Win, caught, timeout and steal are shares of episodes over the stage's last 1M steps.

- **6_guard_slow_soft_catch** (WEAK; catch-limited, declining, gate-failed-cap): Slow guard (0.25), catch -0.25. Win goes from 0.16 at 1-2M to 0.10 in the last 1M; caught 0.83 down to 0.76, timeout rising from 0.02 to 0.14. Steal is steady at 0.50 to 0.55 and ep_len 70.98 at the end. Ground messages are close to silent (thief_sent 0.70, hacker_sent 0.24) and the return is positive (1.45) even though the team loses most episodes, because the steal and shaping pay more than the soft catch costs.

Videos (decoded frame by frame; whole episodes only):

| Stage | Videos | Episodes | Win | Caught | Timeout | Painting stolen | Mean steps holding the painting's alarm | Timeouts with that alarm still held at the end | Timeouts with the thief already out |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 6_guard_slow_soft_catch | 3 | 34 | 2 | 31 | 1 | 11 | 21 of 40 | 1 of 1 | 1 of 1 |


### _archive/curriculum/guard_first_v15_still_more/heist_mappo/seed1

*Purpose:* Give the still guard (patrol 0) more training time: a second still-guard stage from v12's checkpoint with a 20M cap and win gate 0.6, instead of moving on to the slow guard as v13 and v14 did.

**What happened:** This worked: win rose steadily from 0.30 to 0.60 over 12.2M steps and the gate passed. The lesson is that the still guard needs about 20M steps in total, and the slow guard is too hard a step right after it.

| Stage | Steps (M) | Gate | Win | Caught | Timeout | Steal | Alarm trips | Hold steps | Episode steps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 6_guard_still_more | 12.2 | passed | 0.60 | 0.33 | 0.07 | 0.76 | 0.14 | 24.4 | 73.0 |

Win, caught, timeout and steal are shares of episodes over the stage's last 1M steps.

- **6_guard_still_more** (PARTIAL; gate-passed, improving): Still guard, sight 1, no hall alarms, spec rewards, started from v12's win 0.25. Win starts at 0.30 (caught 0.65) and rises every block to 0.59 (last-1M 0.60); caught falls from 0.65 to 0.33, steal from 0.61 to 0.76. Timeout is only 0.03 to 0.07. Messages fall to about 1 per ground agent per episode while the communicator still sends 67.28. Gate passed at 12.17M steps at win 0.600.

Videos (decoded frame by frame; whole episodes only):

| Stage | Videos | Episodes | Win | Caught | Timeout | Painting stolen | Mean steps holding the painting's alarm | Timeouts with that alarm still held at the end | Timeouts with the thief already out |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 6_guard_still_more | 4 | 27 | 14 | 12 | 1 | 21 | 22 of 67 | 0 of 1 | 0 of 1 |


### _archive/curriculum/guard_first_v16_patrol010/heist_mappo/seed1

*Purpose:* Take v15's still-guard policy (win 0.60) and give the guard a small patrol: move probability 0.1, sight 1, no hall alarms, gate win 0.55.

**What happened:** The team handled the 0.1 patrol: it started at win 0.44 (a small drop from 0.60) and stayed in the 0.44 to 0.54 band for 15M steps. It missed the 0.55 gate (last-1M win 0.48) and plateaued with about 0.45 of episodes caught. This patrol speed became the final curriculum's value.

| Stage | Steps (M) | Gate | Win | Caught | Timeout | Steal | Alarm trips | Hold steps | Episode steps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 7_guard_patrol_010 | 15.0 | not passed | 0.48 | 0.45 | 0.07 | 0.75 | 0.05 | 34.6 | 73.0 |

Win, caught, timeout and steal are shares of episodes over the stage's last 1M steps.

- **7_guard_patrol_010** (PARTIAL; catch-limited, flat, gate-failed-cap): Win starts at 0.44 (caught 0.51) and peaks at 0.54 at 10.5-12.0M, ending at 0.49 with caught 0.45 and timeout 0.07. Steal is 0.69 to 0.76. Hold_steps grow from 16 to 34.6 per episode at the end and ep_len from 56 to 73 as the team gets slower late in the stage. Ground messages are about 3 (thief) and 0.10 (hacker) per episode.

Videos (decoded frame by frame; whole episodes only):

| Stage | Videos | Episodes | Win | Caught | Timeout | Painting stolen | Mean steps holding the painting's alarm | Timeouts with that alarm still held at the end | Timeouts with the thief already out |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 7_guard_patrol_010 | 4 | 33 | 13 | 19 | 1 | 21 | 14 of 58 | 0 of 1 | 0 of 1 |


### _archive/curriculum/guard_still_v9_from_sight0/heist_mappo/seed1

*Purpose:* Take v8's blind-guard checkpoint (win 0.62) and give the guard normal sight (1) but no patrol (probability 0), to test whether a still guard is easier than the slow guard.

**What happened:** Much better than v8's slow guard (win 0.02), but slow: win dipped to 0.03 then rose to 0.35 by the end with catches still at 0.54. The stage was not at the 0.7 gate when the log ended at 9.7M of 10M.

| Stage | Steps (M) | Gate | Win | Caught | Timeout | Steal | Alarm trips | Hold steps | Episode steps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 7_guard_still | 9.7 | stopped early | 0.35 | 0.54 | 0.11 | 0.61 | 0.50 | 33.5 | 76.6 |

Win, caught, timeout and steal are shares of episodes over the stage's last 1M steps.

- **7_guard_still** (PARTIAL; catch-limited, improving, shock-recovered): Still guard with sight 1 on random maps, started from the sight-0 policy. Win starts at 0.10 (caught 0.85), sinks to 0.03 at 1.9-2.9M with timeouts at 0.44 and hold_steps 88.9, then climbs steadily to 0.35 (steal 0.61). Caught is 0.54 and timeout 0.11 in the last 1M. Thief messages fall from 78 to 6.60 per episode as the policy firms up. No gate.json, so the run stopped just short of its cap.

Videos (decoded frame by frame; whole episodes only):

| Stage | Videos | Episodes | Win | Caught | Timeout | Painting stolen | Mean steps holding the painting's alarm | Timeouts with that alarm still held at the end | Timeouts with the thief already out |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 7_guard_still | 3 | 15 | 3 | 9 | 3 | 4 | 48 of 84 | 2 of 3 | 0 of 3 |


### _archive/curriculum/guard_still_v9_from_stage4/heist_mappo/seed1

*Purpose:* Test the still guard (patrol probability 0, sight 1) straight from v6's no-guard stage 4 checkpoint, skipping the blind-guard stage.

**What happened:** It failed completely: win was 0.00 after the first 1M steps and the team stopped stealing (steal 0.02). Without a blind-guard stage first, the team fell into hiding and timing out. The blind-guard-first path of v9_from_sight0 did better.

| Stage | Steps (M) | Gate | Win | Caught | Timeout | Steal | Alarm trips | Hold steps | Episode steps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 5_guard_still | 10.0 | not passed | 0.00 | 0.31 | 0.69 | 0.02 | 0.09 | 113.7 | 156.7 |

Win, caught, timeout and steal are shares of episodes over the stage's last 1M steps.

- **5_guard_still** (FAILED; never-steals, hold-until-timeout, timeout-limited, collapse, gate-failed-cap): Still guard, sight 1, random maps, up to 2 hall alarms. Win starts at 0.03 with caught 0.79 and goes to 0.00 from 1M on; steal falls from 0.27 to 0.02, caught drops to 0.31 and timeout rises to 0.69. The hacker holds 113.67 of 156.68 steps, and the thief sends about 105 messages per episode with 43.59 dropped. The team learned to avoid the catch by not doing the task.

Videos (decoded frame by frame; whole episodes only):

| Stage | Videos | Episodes | Win | Caught | Timeout | Painting stolen | Mean steps holding the painting's alarm | Timeouts with that alarm still held at the end | Timeouts with the thief already out |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 5_guard_still | 3 | 6 | 0 | 0 | 6 | 0 | 0 of 191 | 0 of 6 | 0 of 6 |


### _archive/curriculum/hall_alarms_v17/heist_mappo/seed1

*Purpose:* Add one hall alarm to the patrol-0.1 guard policy, with half of the maps forced to have an unavoidable hall alarm (unavoidable_alarm_share 0.5, minimum entrance distance 3), to test the hall-alarm lesson.

**What happened:** A sharp drop that did not recover: win fell from 0.48 (v16's end) to 0.15 and rose only to about 0.20 over 13.4M steps, with 0.52 caught and 0.29 timed out. Forcing unavoidable alarms on half the maps was too much at once, and the final curriculum drops it.

| Stage | Steps (M) | Gate | Win | Caught | Timeout | Steal | Alarm trips | Hold steps | Episode steps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1_one_hall_alarm | 13.4 | stopped early | 0.19 | 0.52 | 0.29 | 0.35 | 0.29 | 60.3 | 108.4 |

Win, caught, timeout and steal are shares of episodes over the stage's last 1M steps.

- **1_one_hall_alarm** (WEAK; catch-limited, shock-recovered, flat, alarm-sloppy): Guard patrol 0.1, hall_alarm_cap 1, half the maps have an unavoidable hall alarm. Win starts at 0.15 and ends at 0.19 (last-1M), peak 0.22 at 9.4-10.7M. Alarm_trips stay about 0.28 to 0.42 per episode, hold_steps 60.35 of 108.40, and steal only 0.35 (v16 ended at 0.75). Caught is 0.52 and timeout 0.29 in the last 1M. The log stops at 13.4M of 15M with no gate.json (gate: win 0.5 and alarm_trips 0.3).

Videos (decoded frame by frame; whole episodes only):

| Stage | Videos | Episodes | Win | Caught | Timeout | Painting stolen | Mean steps holding the painting's alarm | Timeouts with that alarm still held at the end | Timeouts with the thief already out |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1_one_hall_alarm | 4 | 18 | 4 | 11 | 3 | 6 | 55 of 95 | 3 of 3 | 0 of 3 |


### _archive/curriculum/hold_lesson_e1/heist_mappo/seed1

*Purpose:* First "hold lesson" experiment: from v11's clean-release checkpoint, train with no guard on random maps where every map has one unavoidable hall alarm (unavoidable_alarm_share 1.0, distance 1) at alarm penalty -0.5, to see if the hacker learns to hold a hall alarm while the thief crosses it.

**What happened:** The team wins on these maps (win 0.84 to 0.93, steal 0.97) but does not learn to cross cleanly: alarm_trips stay at 1.87 to 3.38 per episode, far above the 0.3 gate, so the thief still sets off the unavoidable alarm about twice per episode. The gate failed at the 12M cap.

| Stage | Steps (M) | Gate | Win | Caught | Timeout | Steal | Alarm trips | Hold steps | Episode steps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1_door_hold | 12.0 | not passed | 0.93 | 0.00 | 0.07 | 0.97 | 1.89 | 38.7 | 94.3 |

Win, caught, timeout and steal are shares of episodes over the stage's last 1M steps.

- **1_door_hold** (LEARNED; gate-failed-cap, improving, alarm-sloppy): Starts at win 0.84 (the stage start is only a small shock from v11's 0.97) and rises to 0.93 in the last 1M. Alarm_trips fall from 3.38 to 1.89, holds per episode rise from 1.45 to 2.02 and hold_steps stay about 39 to 47 per episode. The hacker holds more often but the thief still trips the alarm about twice per win, which costs -0.5 each. Timeout is 0.07 at the end.

Videos (decoded frame by frame; whole episodes only):

| Stage | Videos | Episodes | Win | Caught | Timeout | Painting stolen | Mean steps holding the painting's alarm | Timeouts with that alarm still held at the end | Timeouts with the thief already out |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1_door_hold | 3 | 12 | 12 | 0 | 0 | 12 | 31 of 106 | none | none |


### _archive/curriculum/hold_lesson_e2/heist_mappo/seed1

*Purpose:* Continue e1 with the same unavoidable-alarm maps (penalty -0.5, no guard) for 15M more steps and a looser alarm gate (0.5), to push alarm_trips down.

**What happened:** Win held at 0.94 to 0.96 for 12M steps, then collapsed at 12M to 0.08 as the hacker started holding until the timeout. A later stage (e3) reloads the 9.02M checkpoint from this run, taken before the collapse.

| Stage | Steps (M) | Gate | Win | Caught | Timeout | Steal | Alarm trips | Hold steps | Episode steps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1_door_hold_more | 15.0 | not passed | 0.08 | 0.00 | 0.92 | 0.74 | 1.96 | 182.9 | 202.2 |

Win, caught, timeout and steal are shares of episodes over the stage's last 1M steps.

- **1_door_hold_more** (WEAK; collapse, hold-until-timeout, alarm-sloppy, gate-failed-cap): Win is 0.95 at the start and stays 0.94 to 0.96 until 12M (alarm_trips 1.83 falling to 1.44). From 12M win falls to 0.67 and then 0.13 in the last block; the last 1M is 0.08, timeout 0.92. Hold_steps rise from about 33 to 182.88 per episode (ep_len 202.18) and steal drops from 0.99 to 0.74, so the hacker sits holding and the team times out. Thief messages rise from 5 to 33 per episode as it breaks down. The gate.json says 15.0M steps used.

Videos (decoded frame by frame; whole episodes only):

| Stage | Videos | Episodes | Win | Caught | Timeout | Painting stolen | Mean steps holding the painting's alarm | Timeouts with that alarm still held at the end | Timeouts with the thief already out |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1_door_hold_more | 4 | 20 | 20 | 0 | 0 | 20 | 19 of 92 | none | none |


### _archive/curriculum/hold_lesson_e3/heist_mappo/seed1

*Purpose:* Move the unavoidable hall alarm away from the entrance (minimum distance 3, so it sits mid-map) and train from e2's 9.02M checkpoint, before its collapse, to see if mid-map alarms teach the hold better.

**What happened:** Same collapse as e2, but faster: win fell from 0.88 to 0.00 within 6M steps and the team timed out in 0.99 of episodes. Alarm_trips stayed at 2.36, so the team learned neither to hold nor to cross.

| Stage | Steps (M) | Gate | Win | Caught | Timeout | Steal | Alarm trips | Hold steps | Episode steps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1_midmap_hold | 10.0 | not passed | 0.00 | 0.00 | 1.00 | 0.86 | 2.36 | 175.1 | 200.3 |

Win, caught, timeout and steal are shares of episodes over the stage's last 1M steps.

- **1_midmap_hold** (FAILED; collapse, hold-until-timeout, timeout-limited, gate-failed-cap): Win starts at 0.88 (almost no shock from e2's good checkpoint) and falls to 0.68 at 2-3M, 0.32 at 3-4M and 0.01 at 5-6M; last-1M win 0.005. Hold_steps rise from 41.09 to 175.12 of 200.33 steps and holds per episode fall to 0.99, so the hacker takes one hold and keeps it for the whole episode. Steal falls from 0.96 to 0.34 and then recovers to 0.86 as the thief keeps stealing while nobody exits. Thief messages peak at 80.74 per episode.

Videos (decoded frame by frame; whole episodes only):

| Stage | Videos | Episodes | Win | Caught | Timeout | Painting stolen | Mean steps holding the painting's alarm | Timeouts with that alarm still held at the end | Timeouts with the thief already out |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1_midmap_hold | 3 | 7 | 1 | 0 | 6 | 6 | 106 of 186 | 5 of 6 | 4 of 6 |


### _archive/curriculum/hold_lesson_e4/heist_mappo/seed1

*Purpose:* Repeat e3's mid-map unavoidable-alarm stage from e2's 9.02M checkpoint but with the spec's alarm penalty (-0.125) instead of -0.5, to see if the collapse in e3 came from the harsh penalty.

**What happened:** The same collapse happened with the softer penalty: win fell from 0.85 to 0.01 within 5M steps and the team timed out in 0.99 of episodes, so the penalty size was not the cause. The log stops at 5.4M of 10M with no gate.json (stopped by hand).

| Stage | Steps (M) | Gate | Win | Caught | Timeout | Steal | Alarm trips | Hold steps | Episode steps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1_midmap_hold_spec_penalty | 5.4 | stopped early | 0.01 | 0.00 | 0.99 | 0.87 | 2.71 | 176.0 | 200.5 |

Win, caught, timeout and steal are shares of episodes over the stage's last 1M steps.

- **1_midmap_hold_spec_penalty** (FAILED; collapse, hold-until-timeout, timeout-limited): Penalty -0.125, no guard, one unavoidable mid-map hall alarm on every map. Win starts at 0.85, drops to 0.51 at 1.1-1.6M and 0.05 at 3.2-3.8M, ending at 0.01. Hold_steps rise from 42.79 to 176.01 of 200.49 steps per episode with one hold per episode, and alarm_trips stay about 2.2 to 2.7 per episode. Steal first falls to 0.60 and then recovers to 0.88, so the thief steals but the pair never exit.

Videos (decoded frame by frame; whole episodes only):

| Stage | Videos | Episodes | Win | Caught | Timeout | Painting stolen | Mean steps holding the painting's alarm | Timeouts with that alarm still held at the end | Timeouts with the thief already out |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1_midmap_hold_spec_penalty | 1 | 3 | 1 | 0 | 2 | 3 | 120 of 155 | 2 of 2 | 2 of 2 |


### _archive/curriculum/hold_lesson_e5/heist_mappo/seed1

*Purpose:* Test whether a still guard (patrol 0, sight 1) on top of the mid-map unavoidable-alarm maps (penalty -0.5, from e2's 9.02M checkpoint) makes the alarm matter, so the hacker learns a short, timed hold.

**What happened:** It failed in a different way: the team stopped stealing. Win is 0.00 from 2M on, steal falls to 0.00, and the team stalls with the hacker holding 155 of 183 steps. Caught drops to 0.13 and timeout is 0.87 because the thief no longer goes near the painting.

| Stage | Steps (M) | Gate | Win | Caught | Timeout | Steal | Alarm trips | Hold steps | Episode steps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1_midmap_hold_guard_still | 10.0 | not passed | 0.00 | 0.13 | 0.87 | 0.00 | 0.02 | 155.0 | 182.6 |

Win, caught, timeout and steal are shares of episodes over the stage's last 1M steps.

- **1_midmap_hold_guard_still** (FAILED; never-steals, hold-until-timeout, timeout-limited, shock-recovered, gate-failed-cap): Win starts at 0.04 with caught 0.88 (a large shock from e2's win 0.96 with no guard) and is 0.00 from 2M. Steal drops from 0.21 to 0.00 and caught from 0.88 to 0.13 as timeouts rise to 0.87. The thief sends about 122 messages per episode (40.26 dropped) and the communicator 158, so the radio is jammed. Alarm_trips fall to 0.02 because the thief never reaches the alarms.

Videos (decoded frame by frame; whole episodes only):

| Stage | Videos | Episodes | Win | Caught | Timeout | Painting stolen | Mean steps holding the painting's alarm | Timeouts with that alarm still held at the end | Timeouts with the thief already out |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1_midmap_hold_guard_still | 3 | 6 | 0 | 1 | 5 | 0 | 0 of 180 | 0 of 5 | 0 of 5 |


### _archive/curriculum/nine_stage_slow_guard_v1/heist_mappo/seed1

*Purpose:* First nine-stage curriculum with the guard added late: steal and return, hold, clean hold (-0.5), blind guard, still guard, slow guard (patrol 0.1), one hall alarm, two hall alarms, then full; the 3_hold_clean checkpoint became the parent of the eight-stage runs.

**What happened:** Stages 1 and 2 never won (win 0.00) but stage 3 with the -0.5 alarm penalty fixed it (win 0.87), and the guard stages then worked in the order blind, still, slow (win 0.60, 0.60, 0.50). The two hall-alarm stages, forced to 50% unavoidable alarms, were the weak point (win 0.00, then 0.14), and the final full stage ended at win 0.47. Stages 2, 6 and 9 show no outcome columns in the digest; their numbers below come from the stage's results.csv.

| Stage | Steps (M) | Gate | Win | Caught | Timeout | Steal | Alarm trips | Hold steps | Episode steps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1_steal_and_return | 30.0 | not passed | 0.00 | 0.00 | 1.00 | 0.96 | 11.69 | 41.0 | 206.9 |
| 2_hold | 10.0 | not passed | 0.00 | 0.00 | 1.00 | 0.97 | 0.35 | 101.4 | 205.4 |
| 3_hold_clean | 15.0 | not passed | 0.87 | 0.00 | 0.13 | 0.94 | 0.18 | 20.8 | 90.5 |
| 3_hold_clean_incomplete1 | 10.9 | stopped early | 0.57 | 0.00 | 0.43 | 0.92 | 0.18 | 35.5 | 138.6 |
| 4_guard_blind | 7.9 | passed | 0.60 | 0.34 | 0.06 | 0.78 | 0.16 | 15.6 | 58.2 |
| 5_guard_still | 7.6 | passed | 0.60 | 0.32 | 0.08 | 0.72 | 0.04 | 30.4 | 68.0 |
| 6_guard_slow | 1.0 | passed | 0.50 | 0.44 | 0.06 | 0.71 | 0.05 | 28.4 | 65.4 |
| 7_one_hall_alarm | 15.0 | not passed | 0.00 | 0.34 | 0.66 | 0.27 | 0.01 | 146.6 | 159.0 |
| 8_two_hall_alarms | 15.0 | not passed | 0.14 | 0.40 | 0.47 | 0.25 | 0.15 | 91.9 | 135.5 |
| 9_full | 48.4 | none | 0.46 | 0.38 | 0.15 | 0.61 | 0.27 | 29.4 | 74.7 |

Win, caught, timeout and steal are shares of episodes over the stage's last 1M steps.

- **1_steal_and_return** (FAILED; steals-never-exits, TRIP-noise, alarm-sloppy, chatty-communicator, gate-failed-cap): Random maps, no guard, no alarm penalty, entropy 0.001. Steal reaches 0.79 at 3-6M and about 0.95 later, but win is 0.00 for all 30M steps and every episode times out (ep_len about 205). TRIP is 11.42 and holds 14.24 per episode in the last 1M, alarm_trips 11.69, and the communicator sends about 188 messages per episode. Gate (win 0.8) failed at the cap.
- **2_hold** (FAILED; steals-never-exits, hold-until-timeout, timeout-limited, gate-failed-cap): Alarm penalty -0.125, no guard. From results.csv (the digest has no outcome columns): win is 0.00 in every block and timeout 1.00, steal rises from 0.32 to 0.97, and hold_steps rise from 3.25 to 101.39 per episode. Alarm_trips fall from 2.29 to 0.35, so the team learns to cross cleanly but never exits. gate.json says win 0.0003 and alarm_trips 0.35 at the 10.0M cap.
- **3_hold_clean** (LEARNED; improving, shock-recovered, gate-failed-cap): Alarm penalty -0.5. Win starts at 0.00 (timeout 1.00, hold_steps 126) and rises every block: 0.16 at 3-4.5M, 0.53 at 9-10.5M, 0.85 at the end (last-1M 0.87). Hold_steps fall from 125.92 to 21.57 and ep_len from 205 to 93. Gate (win 0.9, alarm_trips 0.2) was missed at the cap with win 0.86 and alarm_trips 0.18. Its checkpoint feeds the eight-stage runs.
- **3_hold_clean_incomplete1** (PARTIAL; improving, hold-until-timeout): An earlier attempt at the same stage, stopped at 10.9M. Win rises from 0.00 to 0.57 (last-1M) with the same shape as the full run (timeout 0.43, hold_steps 35.49), so it was just slower because it was cut short; no gate.json.
- **4_guard_blind** (PARTIAL; catch-limited, improving, gate-passed): Blind guard (sight 0, patrol 0.5), no hall alarms. Win starts at 0.28 (caught 0.69) and rises to 0.61 at the end (last-1M 0.60); caught falls to 0.34 and timeout stays 0.03 to 0.07. Gate (win 0.6) passed at 7.95M steps.
- **5_guard_still** (PARTIAL; catch-limited, improving, gate-passed): Still guard with sight 1, patrol 0. Win starts at 0.39 and ends at 0.60 (caught 0.32, timeout 0.08), passing the gate at 7.63M steps. Alarm_trips fall to 0.04 and entropy to 1.91.
- **6_guard_slow** (PARTIAL; catch-limited, flat, gate-passed): Patrol probability 0.1. From results.csv: win starts at 0.56 and ends at 0.50 (last-1M), caught 0.44, timeout 0.06. Gate (win 0.5) passed after 1.0M steps. The step from a still guard to patrol 0.1 costs only a few points of win.
- **7_one_hall_alarm** (FAILED; hold-until-timeout, timeout-limited, never-steals, collapse, gate-failed-cap): One hall alarm with half of maps forced unavoidable (distance 3). Win starts at 0.03 and is 0.00 from 3M; timeout 0.66, caught 0.34, steal 0.27. The hacker holds for 146.59 of 159.01 steps per episode and alarm_trips are 0.01, so the team stays away from the alarms and times out. Thief messages grow from 5.61 to 55.74.
- **8_two_hall_alarms** (WEAK; improving, hold-until-timeout, gate-failed-cap): Up to 2 hall alarms, half forced unavoidable. Win begins at 0.00 and climbs slowly: 0.03 at 9-10.5M, 0.14 at the end (last-1M 0.14). Timeout falls from 0.66 to 0.47 and hold_steps from 145.85 to 91.85. Steal is only 0.25.
- **9_full** (PARTIAL; catch-limited, improving, no-gate): Full environment (the unavoidable-alarm forcing is off), 48.4M steps. From results.csv: win starts at 0.33 and rises slowly to 0.49 (last-1M 0.47), caught 0.43 to 0.37 and timeout 0.25 to 0.14. Steal 0.49 to 0.62. Alarm_trips 0.27 in the last 1M.

Videos (decoded frame by frame; whole episodes only):

| Stage | Videos | Episodes | Win | Caught | Timeout | Painting stolen | Mean steps holding the painting's alarm | Timeouts with that alarm still held at the end | Timeouts with the thief already out |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1_steal_and_return | 9 | 17 | 0 | 0 | 17 | 16 | 69 of 204 | 6 of 17 | 0 of 17 |
| 2_hold | 3 | 5 | 0 | 0 | 5 | 4 | 40 of 227 | 0 of 5 | 0 of 5 |
| 3_hold_clean | 4 | 9 | 5 | 0 | 4 | 8 | 29 of 162 | 0 of 4 | 0 of 4 |
| 3_hold_clean_incomplete1 | 3 | 5 | 2 | 0 | 3 | 5 | 41 of 196 | 0 of 3 | 0 of 3 |
| 4_guard_blind | 2 | 16 | 7 | 8 | 1 | 11 | 15 of 55 | 0 of 1 | 0 of 1 |
| 5_guard_still | 2 | 12 | 6 | 4 | 2 | 9 | 36 of 67 | 1 of 2 | 1 of 2 |
| 7_one_hall_alarm | 4 | 13 | 0 | 6 | 7 | 2 | 21 of 123 | 1 of 7 | 1 of 7 |
| 8_two_hall_alarms | 4 | 11 | 1 | 3 | 7 | 4 | 79 of 148 | 3 of 7 | 1 of 7 |
| 9_full | 16 | 106 | 49 | 48 | 9 | 61 | 28 of 63 | 4 of 9 | 0 of 9 |


### _archive/curriculum/random_first_v4_ent0001/heist_mappo/seed1

*Purpose:* Repeat random_first_v3's stage 1 on random maps with entropy_coef lowered from 0.01 to 0.001 so the team settles on a policy.

**What happened:** Lower entropy worked: the team learned to steal and then to exit, ending at win 0.84 after 30M steps. It was slow (wins only start after 15M) and missed the 0.9 gate, so the gate failed at the cap.

| Stage | Steps (M) | Gate | Win | Caught | Timeout | Steal | Alarm trips | Hold steps | Episode steps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1_steal_and_return | 30.0 | not passed | 0.84 | 0.00 | 0.16 | 0.96 | 2.59 | 12.5 | 99.0 |

Win, caught, timeout and steal are shares of episodes over the stage's last 1M steps.

- **1_steal_and_return** (LEARNED; gate-failed-cap, improving, steals-never-exits): Steal reaches 0.81 by 3-6M, but wins stay at 0.00 until about 12M (timeout 1.00) while hold_steps are 139 to 166 of 205 steps, so the hacker holds nearly the whole episode (hold-until-timeout) at 3-9M. Alarm_trips spike to 15.04 at 12-15M, then wins rise: 0.05 at 15-18M, 0.23 at 21-24M, 0.53 at 24-27M and 0.79 at 27-30M. Last-1M win is 0.84, just under the 0.9 gate (gate passed false). Messages collapse as wins appear: thief_sent 3.23 and comm_sent 96 in the last block versus 61 and 180 at the start.

Videos (decoded frame by frame; whole episodes only):

| Stage | Videos | Episodes | Win | Caught | Timeout | Painting stolen | Mean steps holding the painting's alarm | Timeouts with that alarm still held at the end | Timeouts with the thief already out |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1_steal_and_return | 9 | 19 | 2 | 0 | 17 | 18 | 73 of 188 | 8 of 17 | 2 of 17 |


### _archive/curriculum/random_first_v5_continue/heist_mappo/seed1

*Purpose:* Continue random_first_v4's checkpoint through the later stages: alarm penalty, one then two hall alarms, then a blind guard (sight 0), a slow guard, the spec guard on the baseline map and the full environment.

**What happened:** Everything without a guard was learned (win 0.90 to 0.96 through stage 4), but the moment the guard appeared the team never won again: win 0.00 in the blind-guard, slow-guard, spec-guard and full stages. Catch rates of 0.60 to 0.85 and steal near 0.00 show the team gave up on stealing when caught was punished.

| Stage | Steps (M) | Gate | Win | Caught | Timeout | Steal | Alarm trips | Hold steps | Episode steps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2_hold | 10.0 | not passed | 0.96 | 0.00 | 0.04 | 0.99 | 0.77 | 16.7 | 71.7 |
| 3_one_hall_alarm | 1.1 | passed | 0.90 | 0.00 | 0.10 | 0.98 | 1.61 | 32.8 | 91.8 |
| 4_two_hall_alarms | 4.0 | passed | 0.90 | 0.00 | 0.10 | 0.98 | 2.21 | 32.2 | 89.8 |
| 5_guard_blind | 20.0 | not passed | 0.00 | 0.60 | 0.40 | 0.00 | 0.11 | 13.1 | 141.4 |
| 6_guard_slow | 10.0 | not passed | 0.00 | 0.73 | 0.27 | 0.00 | 0.07 | 6.5 | 123.1 |
| 7_guard_spec | 10.0 | not passed | 0.00 | 0.88 | 0.12 | 0.00 | 0.00 | 2.2 | 85.0 |
| 8_full | 24.9 | none | 0.00 | 0.85 | 0.15 | 0.00 | 0.02 | 4.8 | 101.2 |

Win, caught, timeout and steal are shares of episodes over the stage's last 1M steps.

- **2_hold** (LEARNED; gate-failed-cap, improving): Alarm penalty -0.125 on, random maps, no hall alarms. Win starts at 0.88 (almost no shock from stage 1's 0.84) and ends at 0.96; alarm_trips fall from 2.38 to 0.77 but stay above the 0.3 limit, so the gate failed at the 10M cap. Messages are very low (thief_sent 1.71, hacker_sent 0.38 at the end) while the communicator still sends 62 per episode.
- **3_one_hall_alarm** (LEARNED; gate-passed, flat): hall_alarm_cap 1. Win starts at 0.89 and ends at 0.90 with a dip to 0.86 at 0.6-0.8M; the gate passed after only 1.06M steps. Alarm_trips stay about 1.4 to 1.8 and hold_steps rise to 32.8.
- **4_two_hall_alarms** (LEARNED; gate-passed, collapse-recovered): Up to 2 hall alarms. Win starts at 0.91, sinks to 0.69 at 2.4-2.8M (timeout 0.31, hold_steps 76.4) and recovers to 0.92 at the end; the gate passed at 4.04M. Alarm_trips stay about 2.2 throughout.
- **5_guard_blind** (FAILED; catch-limited, collapse, never-steals, gate-failed-cap): Guard on with sight radius 0 (it catches only on its own cell). Win is 0.06 in the first 2M steps with caught 0.81 and falls to 0.00 from 2M on; steal drops from 0.36 to 0.00 by the end. Caught stays at 0.55 to 0.60 and timeout 0.40 to 0.45, and the hacker holds 6.39 times per episode with 13.11 hold steps, so the team keeps holding but never steals.
- **6_guard_slow** (FAILED; catch-limited, never-steals, flat): Sight back to 1, guard moves with probability 0.25. Win 0.00 for the whole stage, caught 0.73 and timeout 0.27 in the last 1M, steal 0.00. Entropy is back at 6.34, so the policy has become random.
- **7_guard_spec** (FAILED; catch-limited, never-steals, flat): Baseline map, patrol probability 0.5. Win 0.00, caught 0.88 (peak 0.89 at 5-6M), steal 0.00. ep_len is about 85, so most episodes end in a catch early.
- **8_full** (FAILED; catch-limited, never-steals, no-gate, flat): Full environment, no gate, 24.9M steps. Win 0.00 all stage, caught rises from 0.76 to 0.85 and timeout falls from 0.24 to 0.15; steal 0.00 and entropy 6.35 throughout. The team learned to avoid reaching the painting at all.

Videos (decoded frame by frame; whole episodes only):

| Stage | Videos | Episodes | Win | Caught | Timeout | Painting stolen | Mean steps holding the painting's alarm | Timeouts with that alarm still held at the end | Timeouts with the thief already out |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2_hold | 3 | 21 | 20 | 0 | 1 | 20 | 19 of 67 | 1 of 1 | 0 of 1 |
| 4_two_hall_alarms | 1 | 1 | 0 | 0 | 1 | 1 | 257 of 273 | 1 of 1 | 1 of 1 |
| 5_guard_blind | 6 | 33 | 0 | 25 | 8 | 0 | 21 of 69 | 3 of 8 | 0 of 8 |
| 6_guard_slow | 3 | 12 | 0 | 9 | 3 | 0 | 2 of 107 | 0 of 3 | 0 of 3 |
| 7_guard_spec | 3 | 0 | | | | | | | |
| 8_full | 8 | 33 | 0 | 26 | 7 | 0 | 2 of 103 | 0 of 7 | 0 of 7 |

A stage with 0 episodes has videos but no whole episode the decoder could read: it ran on the fixed baseline map (the decoder tells episodes apart by the map changing), or no episode both started and ended inside a video.


### _archive/curriculum/random_first_v6_hall_penalty/heist_mappo/seed1

*Purpose:* Retry stages 3 to 5 of random_first_v5 with a harsher alarm penalty (-0.5) on the hall-alarm stages, then add the blind guard, to see if cleaner alarm play helps the guard stages.

**What happened:** The -0.5 penalty did not cut alarm_trips below the gate (still 1.04 and 1.40 per episode), but wins stayed high (0.90 and 0.95). With the blind guard the team reached win 0.37 but 0.62 of episodes ended in a catch, better than v5's 0.00 but still not the 0.7 gate.

| Stage | Steps (M) | Gate | Win | Caught | Timeout | Steal | Alarm trips | Hold steps | Episode steps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3_one_hall_alarm | 10.0 | not passed | 0.90 | 0.00 | 0.10 | 0.97 | 1.04 | 46.8 | 107.2 |
| 4_two_hall_alarms | 10.0 | not passed | 0.95 | 0.00 | 0.05 | 0.99 | 1.40 | 33.1 | 89.3 |
| 5_guard_blind | 10.0 | not passed | 0.37 | 0.62 | 0.01 | 0.64 | 1.09 | 14.7 | 51.3 |

Win, caught, timeout and steal are shares of episodes over the stage's last 1M steps.

- **3_one_hall_alarm** (LEARNED; gate-failed-cap, collapse-recovered, alarm-sloppy): Alarm penalty -0.5 with hall_alarm_cap 1, started from v5's stage 2. Win starts at 0.80, falls to 0.34 at 2-4M (timeout 0.66, hold_steps 144) and recovers to 0.90 in the last block. Alarm_trips fall from 1.47 to 0.76 during the dip, then go back up to 1.04, above the 0.3 limit, so the gate failed at the cap.
- **4_two_hall_alarms** (LEARNED; gate-failed-cap, improving, alarm-sloppy): Up to 2 hall alarms at -0.5. Win rises from 0.90 to 0.95 (last-1M 0.95) with no shock. Alarm_trips stay 1.40 to 1.82, so the 0.3 limit was never close and the gate failed at the cap. The thief sends 7.80 messages and the hacker 0.18 per episode.
- **5_guard_blind** (PARTIAL; catch-limited, improving, shock-recovered): Guard with sight 0, penalty back to -0.125. Win starts at 0.12 (caught 0.82), dips to 0.01 at 2-3M, then climbs to 0.37 by the end; caught falls from 0.82 to 0.62 and timeout is only 0.01. Steal rises from 0.32 to 0.64 and ep_len shortens to 51. Gate (win 0.7, alarm_trips 0.5) failed at the cap, with alarm_trips 1.09.

Videos (decoded frame by frame; whole episodes only):

| Stage | Videos | Episodes | Win | Caught | Timeout | Painting stolen | Mean steps holding the painting's alarm | Timeouts with that alarm still held at the end | Timeouts with the thief already out |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3_one_hall_alarm | 3 | 7 | 4 | 0 | 3 | 6 | 105 of 167 | 2 of 3 | 1 of 3 |
| 4_two_hall_alarms | 3 | 17 | 17 | 0 | 0 | 17 | 24 of 71 | none | none |
| 5_guard_blind | 3 | 26 | 5 | 21 | 0 | 16 | 27 of 53 | none | none |


### _archive/curriculum/random_first_v8_guard/heist_mappo/seed1

*Purpose:* Extend v6's blind-guard stage for 20M more steps, then try the slow guard (patrol probability 0.25, sight 1) from that checkpoint.

**What happened:** More blind-guard training lifted win from 0.39 to 0.62 (caught 0.35), so the blind guard is learnable. Giving the guard sight 1 again destroyed it: win fell to 0.05 at the start and stayed about 0.02, with caught 0.74. The run was stopped at 11.7M of 15M.

| Stage | Steps (M) | Gate | Win | Caught | Timeout | Steal | Alarm trips | Hold steps | Episode steps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 6_guard_blind_more | 20.0 | not passed | 0.62 | 0.35 | 0.03 | 0.82 | 1.28 | 19.3 | 66.6 |
| 7_guard_slow | 11.7 | stopped early | 0.02 | 0.74 | 0.24 | 0.30 | 0.17 | 75.5 | 95.7 |

Win, caught, timeout and steal are shares of episodes over the stage's last 1M steps.

- **6_guard_blind_more** (PARTIAL; catch-limited, improving, gate-failed-cap): Guard with sight 0, from v6's stage 5 checkpoint. Win rises steadily from 0.39 to 0.62 and caught falls from 0.60 to 0.35, timeout stays 0.03 or less. Steal rises from 0.66 to 0.82. The 0.7 gate was not reached, so the stage ended at its 20M cap.
- **7_guard_slow** (FAILED; catch-limited, never-steals, shock-recovered, flat): Sight 1 and guard moves with probability 0.25. Win starts at 0.05 (last-1M 0.02), caught 0.90 falling to 0.74, timeout rising to 0.24, steal only 0.30. The hacker holds for 75.51 steps per episode out of 95.69, so the team stalls holding. No gate.json: the log stops at 11.7M of the 15M cap.

Videos (decoded frame by frame; whole episodes only):

| Stage | Videos | Episodes | Win | Caught | Timeout | Painting stolen | Mean steps holding the painting's alarm | Timeouts with that alarm still held at the end | Timeouts with the thief already out |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 6_guard_blind_more | 6 | 49 | 25 | 24 | 0 | 32 | 15 of 53 | none | none |
| 7_guard_slow | 3 | 12 | 0 | 8 | 4 | 4 | 43 of 113 | 2 of 4 | 1 of 4 |


### _archive/curriculum/seven_stage_v2/heist_mappo/seed1

*Purpose:* First trial curriculum (seven stages, MAPPO seed 1): learn the steal on the fixed baseline map with no guard, add the alarm penalty, then move to random maps with no hall alarms.

**What happened:** Learned the steal-and-return and the hold on the baseline map (win 0.89 then 0.99), but the policy did not transfer to random maps: win stayed at 0.00 for 9M steps with every episode a timeout. This is the result that led the team to train on random maps from the first stage.

| Stage | Steps (M) | Gate | Win | Caught | Timeout | Steal | Alarm trips | Hold steps | Episode steps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1_steal_and_return | 4.4 | passed | 0.89 | 0.00 | 0.11 | 0.89 | 1.96 | 8.3 | 63.5 |
| 2_hold | 10.0 | not passed | 0.99 | 0.00 | 0.01 | 1.00 | 0.16 | 18.8 | 99.9 |
| 3_random_maps | 9.0 | stopped early | 0.00 | 0.00 | 1.00 | 0.25 | 0.74 | 40.8 | 205.8 |

Win, caught, timeout and steal are shares of episodes over the stage's last 1M steps.

- **1_steal_and_return** (LEARNED; gate-passed, improving, shock-recovered): Baseline map, no guard, no alarm penalty. Wins are 0.00 for the first 2.6M steps although steal reaches 0.97 by 1.3-1.7M (the team steals but does not exit, timeout 1.00). Wins then rise to 0.43 at 3.1-3.5M and 0.99 at 3.9-4.4M; gate passed at 4.36M steps with last-1M win 0.89. Messages drop from about 50 per ground agent to 12.35 (thief) and 8.74 (hacker) as wins appear, and alarm_trips fall from 13.96 to 1.45.
- **2_hold** (LEARNED; gate-failed-cap, flat, alarm-sloppy): Alarm penalty -0.125 switched on, still the baseline map. Win starts at 0.998 and ends at 0.99 (last-1M 0.99, the lowest block is 0.94 at 7-8M), so there is no shock. alarm_trips only fall from 0.22 to 0.16, above the 0.1 gate limit, so the stage ran to its 10M cap (gate passed false). The hacker's TRIP use rises from 0.15 to 0.86 per episode and ep_len grows from 57 to 100, so the team gets slower but keeps winning.
- **3_random_maps** (FAILED; never-steals, TRIP-noise, timeout-limited, shock-recovered): First move to random maps (hall_alarm_cap 0, still no guard). Win is 0.00 for the whole stage and every episode times out (ep_len about 205). Steal only reaches 0.25 at the end, TRIP is 7.59 and holds 8.02 per episode in the last 1M, so the hacker flails with HACK, RELEASE and TRIP. The log ends at 9.03M of 15M steps and has no gate.json, so the run was stopped by hand. The communicator sends about 185 messages per episode, nearly every step.

Videos (decoded frame by frame; whole episodes only):

| Stage | Videos | Episodes | Win | Caught | Timeout | Painting stolen | Mean steps holding the painting's alarm | Timeouts with that alarm still held at the end | Timeouts with the thief already out |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1_steal_and_return | 1 | 0 | | | | | | | |
| 2_hold | 3 | 0 | | | | | | | |
| 3_random_maps | 2 | 3 | 0 | 0 | 3 | 1 | 30 of 218 | 0 of 3 | 0 of 3 |

A stage with 0 episodes has videos but no whole episode the decoder could read: it ran on the fixed baseline map (the decoder tells episodes apart by the map changing), or no episode both started and ended inside a video.


### _archive/curriculum/stage1_s2_long/heist_mappo/seed2

*Purpose:* Seed 2 of the first stage (steal and return, random maps, no guard, no alarm penalty, entropy 0.001) given 45M steps, to see how long that stage takes to reach win 0.9.

**What happened:** Seed 2 learned the steal quickly (0.91 by 4.5-9M) but took until about 31M to start winning and reached win 0.76 at 45M, short of the 0.9 gate. For 9M to 31M the team stole in 0.95 of episodes with zero wins. A checkpoint from 9M was later used (stage2_from_s2_9m) and was a trap.

| Stage | Steps (M) | Gate | Win | Caught | Timeout | Steal | Alarm trips | Hold steps | Episode steps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1_steal_and_return | 45.0 | not passed | 0.76 | 0.00 | 0.24 | 0.89 | 2.57 | 13.3 | 108.4 |

Win, caught, timeout and steal are shares of episodes over the stage's last 1M steps.

- **1_steal_and_return** (PARTIAL; steals-never-exits, hold-until-timeout, gate-failed-cap, improving, alarm-sloppy): Steal climbs from 0.18 to 0.91 by 4.5-9M, but win is 0.00 until 31.5M (timeout 1.00) while the hacker holds 160.61 of 205 steps at 4.5-9M. Alarm_trips peak at 22.14 and TRIP at 43.91 per episode at 13.5-18M, with the radio jammed (comm_sent about 184). Wins start at 0.09 at 31.5-36M, then 0.36 and 0.67 in the last blocks; the last 1M is 0.76 with alarm_trips 2.57 and ground messages down to 5.42 (thief) and 2.50 (hacker). The gate failed at the cap.

Videos (decoded frame by frame; whole episodes only):

| Stage | Videos | Episodes | Win | Caught | Timeout | Painting stolen | Mean steps holding the painting's alarm | Timeouts with that alarm still held at the end | Timeouts with the thief already out |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1_steal_and_return | 14 | 32 | 5 | 2 | 25 | 29 | 54 of 177 | 11 of 25 | 3 of 25 |


### _archive/curriculum/stage2_from_s2_9m/heist_mappo/seed2

*Purpose:* Start the hold stage (alarm penalty -0.125) from the 9.0M checkpoint of stage1_s2_long, to save time instead of waiting for stage 1 to reach its gate.

**What happened:** This failed: the 9M checkpoint was the policy where the hacker holds the alarm for the whole episode. Win stayed exactly 0.00 for 15M steps and every episode timed out, so a checkpoint taken before the team learned to exit cannot be used as a stage-2 start.

| Stage | Steps (M) | Gate | Win | Caught | Timeout | Steal | Alarm trips | Hold steps | Episode steps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1_hold_from_9m | 15.0 | not passed | 0.00 | 0.00 | 1.00 | 0.96 | 0.16 | 181.6 | 205.2 |

Win, caught, timeout and steal are shares of episodes over the stage's last 1M steps.

- **1_hold_from_9m** (FAILED; steals-never-exits, hold-until-timeout, timeout-limited, flat, gate-failed-cap): Win 0.00 in every block, timeout 1.00, ep_len about 205. Steal is 0.95 to 0.97 and the hacker holds about 181 of 205 steps from the first block, one hold per episode. Alarm_trips fall from 0.71 to 0.16 because the thief only crosses while the hold is on, but nobody leaves. The thief sends about 52 to 80 messages per episode and the communicator about 186.

Videos (decoded frame by frame; whole episodes only):

| Stage | Videos | Episodes | Win | Caught | Timeout | Painting stolen | Mean steps holding the painting's alarm | Timeouts with that alarm still held at the end | Timeouts with the thief already out |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1_hold_from_9m | 4 | 9 | 0 | 0 | 9 | 9 | 186 of 203 | 9 of 9 | 1 of 9 |


- **curriculum/random_first_v3/heist_mappo/seed1/1_steal_and_return** (FAILED; 21.4M steps; last 1M: win 0.00, caught 0.00, timeout 1.00, steal 0.90). *Purpose:* Train stage 1 (steal and return, no guard, no alarm penalty) directly on random maps with entropy_coef 0.01, to avoid the baseline-to-random failure of seven_stage_v2. *What happened:* Steal climbs from 0.02 to 0.83 by 6.4-8.6M and stays near 0.90, but win is 0.00 in every block and timeout 1.00 (ep_len about 205). Alarm_trips peak at 15.16 per episode and are still 8.05 at the end, with TRIP 8.20 and holds 9.46 per episode, so the hacker keeps tripping and holding without a pattern. The communicator sends about 185 messages per episode and the thief about 76, so the radio is jammed and many messages drop (thief_drop 30.35). Entropy stays high (6.27 at the end). *Tags:* steals-never-exits, timeout-limited, alarm-sloppy, TRIP-noise, chatty-communicator, flat.

## 4. The first start of the final curriculum (Nov 24) and the two guard_still tests


Observations across the runs:

- The first start mostly failed. Of 6 runs, only MAPPO seed 1 got through all 8 stages with real wins (0.51 in the last 1M steps of 8_full). MAPPO seed 3 learned up to 3_hold_clean and collapsed afterward. MAPPO seed 2, MAA2C seed 1 and IA2C seed 1 had 0.00 wins in all 8 stages. MAA2C seed 2 was stopped in stage 4.
- Stage 1 is a problem for every run. Nobody gets a gate pass in 1_steal_and_return (all 6 hit the 30M cap): win is 0.00 for 5 of 6 runs and only MAPPO seed 3 reaches 0.33. In every run steal reaches 0.78 to 0.97 (IA2C only after 15M steps), but nobody exits, so the episodes time out and the hacker holds the alarm (hold_steps 154 to 178 of ep_len about 205 in MAPPO seed 2, MAA2C and IA2C in stages 2 and 3).
- Seed differences inside MAPPO are large. Seed 1 turns on wins in 3_hold_clean (0.00 to 0.87), seed 3 in stage 1 (0.33), seed 2 never. Same code, same rewards.
- Messages tell the two groups apart. In runs that learn, messages collapse once they win: MAPPO seed 1 thief 4.16 and hacker 0.99 messages per episode at the end of 3_hold_clean, seed 3 thief 1.87 and hacker 0.26. In the failed runs the ground agents and communicator stay chatty (comm_sent about 185 of ep_len 205). MAPPO seed 3's collapse in guard_still comes with the thief's messages rising from 4.05 to 37.84 and the communicator's from 77.25 to 161.97.
- Algorithm comparison here is not usable. MAA2C and IA2C show 0.00 wins everywhere, and MAPPO has 1 of 3 seeds working, so this start cannot separate the algorithms. IA2C started stealing latest (steal 0.00 until 15M steps), MAA2C was slow too (steal 0.55 only at 9 to 12M).

**Q1: MAPPO seeds in guard_still (first start)**

The team's record says 2 of 3 MAPPO seeds learned to hold the painting's alarm until the time limit in guard_still. The digests show this for seed 3 only; seed 2 already had it before guard_still.

- Seed 1: no collapse. win 0.14 at the start (caught 0.75), 0.68 in the last 1M, timeout 0.12, caught 0.20, and the gate passed at 20.98M of 25M steps. hold_steps 26.24 to 27.85 (ep_len 58.98 to 72.11). Later stages: 5_guard_slow win 0.63, 6 0.55, 7 0.48, 8 0.51, never below 0.46 and never collapsing; timeouts 0.10 to 0.20, caught 0.27 to 0.32.
- Seed 2: win 0.00 for the whole stage, but this is not new. In stages 1 to 3 (no guard) it already had win 0.00, steal 0.95 to 0.98 and hold_steps 154 to 186 of ep_len 204 to 206. In guard_still: caught 0.44 to 0.24, timeout 0.56 to 0.76, hold_steps 64.21 to 142.06 of ep_len 135.84 to 167.46, win 0.00. Later stages did not recover: win 0.00 in 5, 6, 7 and 8 (timeout 0.59 to 0.71).
- Seed 3: this is the real collapse. It ended 3_hold_clean with win 0.91, timeout 0.09 and ep_len 80.82. In guard_still win was 0.10 in the first 2.5M steps, 0.00 from 5M, 0.01 in the last 1M, timeout 0.25 to 0.80, caught 0.65 to 0.19, hold_steps 42.07 to 150.07 and ep_len 80.29 to 176.77. Steal still rose from 0.33 to 0.76, so the thief takes the painting while the hacker holds until the time limit. It did not recover: win 0.00 in 5_guard_slow, 0.00 in 6_one_hall_alarm, 0.03 in the last 1M of 7_two_hall_alarms (stopped at 9.56M of 15M, no stage 8).
- So the digests support "hold until the time limit" for seeds 2 and 3, but they show it as two different cases: seed 3 collapsed in guard_still, seed 2 never learned to exit, from stage 1 on. Seed 1 is the working seed.

**Q2: MAA2C and IA2C in the first start**

- MAA2C seed 1: completed all 8 stages with win 0.00 in each. It steals in the early stages (steal 0.79 at 12 to 15M in stage 1, 0.92 in 2_hold last 1M) and the hacker holds (hold_steps 160 of 207), so every episode times out. From guard_still on caught is 0.28 to 0.57 and timeout 0.43 to 0.72; steal falls to 0.36 (stage 4), 0.12 (stage 5), 0.22, 0.21 and 0.16.
- MAA2C seed 2: stages 1 to 3 with win 0.00, then stopped in 4_guard_still after 1.36M steps (no gate.json). Not run to the end.
- IA2C seed 1: completed all 8 stages with win 0.00 in each. Steal was 0.00 for the first 15M steps, so it learned the first step much later than the others. After the guard it is caught 0.60 to 0.62 in stages 4 and 5 and in stage 8 caught 0.29, timeout 0.71, steal 0.15.
- No MAA2C or IA2C run in this start ever had a win above 0.00 in the training logs.

**Q3: the two tests**

Both tests are final.yaml's guard_still stage on its own, started from a stage-3 checkpoint of the first start. Those stopped early have no gate.json. Rewards come from each digest's env: line.

- guard_still_timeout_test (timeout -2, catch -1, a timeout now costs more than a catch):
  - seed 3 (from seed 3's 3_hold_clean checkpoint): stopped at 10.39M of 25M steps. Win 0.15 at the start, 0.09 in the last 1M, timeout 0.45, caught 0.46, hold_steps 95.47. Not fixed in this time.
  - seed 2 (same seed 3 checkpoint, load_path points to seed 3 under C:/Users/aiden/Repos, a different training seed): ran the full 25M steps. Win dips to 0.06 (2.5 to 5M), timeout up to 0.38, then recovers: win 0.33 at 10 to 12.5M, 0.59 in the last 1M, timeout 0.08, caught 0.33. The gate failed narrowly (win 0.59 against 0.6, caught 0.33 against 0.2).
  - At about 10M steps both seeds look alike (win 0.13 and 0.09, timeout 0.35 and 0.45), so the -2 timeout alone does not clearly prevent the dip, and whether seed 3 would have recovered is unknown.
- guard_still_cheap_catch_test (catch -0.5, timeout -1.5):
  - seed 1 (from seed 1's checkpoint): stopped at 10.41M of 25M. Win 0.13 to 0.46, timeout 0.03 to 0.07, caught 0.84 to 0.47.
  - seed 3 (from seed 3's checkpoint): stopped at 10.13M of 25M. Win 0.18 to 0.43, timeout 0.04 to 0.10, caught 0.78 to 0.47.
  - Both avoid the hold behaviour (hold_steps 26.30 and 28.23, timeout at most 0.14) and are still improving when stopped. This is the setup that final.yaml adopted (its header gives 44% to 45% wins at 10M steps, the digests show 0.46 and 0.43).
- Starting checkpoints: seed 1 was already fine in the first start (0.68 in the same stage), so the cheap catch tests do not show it fixes seed 1. The evidence for the fix is seed 3 (win 0.43 against 0.00 for the original at the same step count).

**Q4: archived evaluation (first start)**

Source: outputs/_archive/eval/final_v1_equal_catch_timeout/<algorithm>/seed<k>/maps.csv, 8 maps. Only 4 runs have one (none for MAPPO seed 3 or MAA2C seed 2, which did not finish).

| map | MAPPO s1 | MAPPO s2 | MAA2C s1 | IA2C s1 |
| --- | --- | --- | --- | --- |
| baseline | 0.87 | 0.00 | 0.00 | 0.00 |
| eval_no_alarms | 0.41 | 0.00 | 0.00 | 0.00 |
| eval_one_alarm_avoidable | 0.30 | 0.00 | 0.00 | 0.00 |
| eval_one_alarm_avoidable_large | 0.13 | 0.00 | 0.00 | 0.00 |
| eval_two_alarms_avoidable | 0.35 | 0.00 | 0.00 | 0.00 |
| eval_rand_232090_two_alarms | 0.14 | 0.00 | 0.00 | 0.00 |
| eval_rand_511533_no_alarms | 0.69 | 0.00 | 0.00 | 0.00 |
| eval_rand_678681_one_alarm | 0.60 | 0.00 | 0.00 | 0.00 |

Only MAPPO seed 1 wins anything. Over the 7 maps other than baseline its mean win is about 0.37. Its timeout rate goes from 0.00 (baseline) to 0.55 on the large one-alarm map, and caught is 0.25 to 0.57, so on harder maps both losses grow. The other three runs have 0.00 wins everywhere, which matches their training logs; MAA2C seed 1 steals on baseline (0.63) and rand_511533 (0.69), MAPPO seed 2 on baseline (0.75) and rand_511533 (0.88), but nobody exits.

**Other notes**

- The digests contain no Evaluation table for these runs; evaluation comes only from the archived maps.csv.
- The timeout_test "seed 2" is not a repeat of the same run: its load_path is seed 3's checkpoint on Aiden's machine, so it should be read as a second seed from that checkpoint.

### _archive/curriculum/final_v1_equal_catch_timeout/heist_ia2c/seed1

*Purpose:* First start of the final curriculum (Nov 24) with IA2C seed 1, the independent-critic baseline for the MAA2C and MAPPO comparison, with catch and timeout both at -1 in guard_still.

**What happened:** All 8 stages ran and win was 0.00 in every one. The thief did not steal at all for the first 15M steps, learned to steal later, and the team never got both agents out; with a guard every episode ends in a catch or a timeout.

| Stage | Steps (M) | Gate | Win | Caught | Timeout | Steal | Alarm trips | Hold steps | Episode steps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1_steal_and_return | 30.0 | not passed | 0.00 | 0.00 | 1.00 | 0.86 | 25.05 | 85.5 | 206.6 |
| 2_hold | 10.0 | not passed | 0.00 | 0.00 | 1.00 | 0.94 | 0.39 | 174.1 | 205.5 |
| 3_hold_clean | 15.0 | not passed | 0.00 | 0.00 | 1.00 | 0.94 | 0.12 | 177.9 | 205.3 |
| 4_guard_still | 25.0 | not passed | 0.00 | 0.60 | 0.40 | 0.47 | 0.03 | 87.2 | 106.9 |
| 5_guard_slow | 15.0 | not passed | 0.00 | 0.62 | 0.38 | 0.12 | 0.01 | 83.2 | 111.1 |
| 6_one_hall_alarm | 15.0 | not passed | 0.00 | 0.43 | 0.57 | 0.12 | 0.03 | 91.9 | 146.0 |
| 7_two_hall_alarms | 15.0 | not passed | 0.00 | 0.38 | 0.62 | 0.17 | 0.02 | 116.3 | 154.7 |
| 8_full | 24.9 | none | 0.00 | 0.29 | 0.71 | 0.15 | 0.01 | 111.5 | 168.8 |

Win, caught, timeout and steal are shares of episodes over the stage's last 1M steps.

- **1_steal_and_return** (FAILED; never-steals, steals-never-exits, TRIP-noise, alarm-sloppy, gate-failed-cap): Steal is 0.00 for the first 15M steps and then rises to 0.72 (18 to 21M), 0.78, falls to 0.41 and ends at 0.86 in the last 1M. Alarm_trips climb to 25.05 and TRIP to 4.69 per episode at the end (no penalty yet), holds 27.12. Win is 0.00 and timeout 1.00 for all 30M steps.
- **2_hold** (FAILED; steals-never-exits, hold-until-timeout, gate-failed-cap): With the penalty, alarm_trips fall from 6.40 to 0.40 per episode, steal about 0.94, hold_steps 145.95 to 174.15 of ep_len 205. Win is 0.00 and timeout 1.00, so the hacker holds nearly the whole episode.
- **3_hold_clean** (FAILED; steals-never-exits, hold-until-timeout, gate-failed-cap, flat): Alarm_trips 0.29 to 0.12 and steal 0.88 to 0.94, hold_steps 173.48 to 178.10, win 0.00 and timeout 1.00. Alarm_trips would have passed the 0.2 gate but the win did not.
- **4_guard_still** (FAILED; catch-limited, timeout-limited, gate-failed-cap, flat): The still guard gives caught 0.68 and timeout 0.32 at the start, caught 0.62 and timeout 0.39 at the end. Steal 0.36 to 0.47, hold_steps 71.62 to 84.58, win 0.00 all stage. The ground agents send many messages (thief 37.86 to 36.01 per episode, communicator about 85 to 98 per episode).
- **5_guard_slow** (FAILED; catch-limited, shock-recovered, gate-failed-cap): Steal falls from 0.38 to 0.07 and recovers to 0.12 with the steal reward removed. Caught 0.70 to 0.62, timeout 0.30 to 0.38, win 0.00.
- **6_one_hall_alarm** (FAILED; timeout-limited, flat): Caught 0.54 to 0.44 and timeout 0.47 to 0.56, steal 0.06 to 0.12, hold_steps 107.46 to 90.55, win 0.00.
- **7_two_hall_alarms** (FAILED; timeout-limited, flat): Caught 0.40 to 0.39, timeout 0.60 to 0.62, steal 0.10 to 0.17, hold_steps about 121 to 126, win 0.00.
- **8_full** (FAILED; timeout-limited, flat, no-gate): Steal 0.13 rises to 0.25 and falls to 0.15, caught 0.35 to 0.29, timeout 0.65 to 0.71, hold_steps 108.83 then about 110. Win 0.00 for 24.94M steps.

**Evaluation:** The digest has no evaluation table; this uses maps.csv in outputs/_archive/eval/final_v1_equal_catch_timeout/heist_ia2c/seed1. Win is 0.00 on all 8 maps, steal is 0.02 on baseline and 0.00 on the others, caught 0.04 to 0.37 and timeout 0.63 to 0.96.

Videos (decoded frame by frame; whole episodes only):

| Stage | Videos | Episodes | Win | Caught | Timeout | Painting stolen | Mean steps holding the painting's alarm | Timeouts with that alarm still held at the end | Timeouts with the thief already out |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1_steal_and_return | 9 | 17 | 0 | 0 | 17 | 5 | 54 of 204 | 6 of 17 | 0 of 17 |
| 2_hold | 3 | 5 | 0 | 0 | 5 | 5 | 200 of 227 | 5 of 5 | 0 of 5 |
| 3_hold_clean | 4 | 7 | 0 | 0 | 7 | 7 | 198 of 220 | 7 of 7 | 0 of 7 |
| 4_guard_still | 8 | 28 | 0 | 17 | 11 | 15 | 88 of 114 | 10 of 11 | 1 of 11 |
| 5_guard_slow | 4 | 20 | 0 | 15 | 5 | 1 | 57 of 79 | 5 of 5 | 0 of 5 |
| 6_one_hall_alarm | 4 | 12 | 0 | 6 | 6 | 1 | 50 of 140 | 3 of 6 | 0 of 6 |
| 7_two_hall_alarms | 4 | 11 | 0 | 4 | 7 | 2 | 39 of 158 | 2 of 7 | 0 of 7 |
| 8_full | 8 | 21 | 0 | 8 | 13 | 4 | 36 of 151 | 3 of 13 | 0 of 13 |


### _archive/curriculum/final_v1_equal_catch_timeout/heist_maa2c/seed1

*Purpose:* First start of the final curriculum (Nov 24) with MAA2C seed 1 (the proposal's main algorithm, centralised critic), the comparison run for MAPPO, with catch and timeout both at -1 in guard_still.

**What happened:** All 8 stages ran and win was 0.00 in every one. The team learned to steal and the hacker holds the alarm for most of each episode, but nobody exits, so every episode ends in a timeout, and after the guard arrives in a catch or a timeout.

| Stage | Steps (M) | Gate | Win | Caught | Timeout | Steal | Alarm trips | Hold steps | Episode steps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1_steal_and_return | 30.0 | not passed | 0.00 | 0.00 | 1.00 | 0.88 | 0.91 | 160.0 | 206.9 |
| 2_hold | 10.0 | not passed | 0.00 | 0.00 | 1.00 | 0.92 | 0.27 | 172.7 | 205.5 |
| 3_hold_clean | 15.0 | not passed | 0.00 | 0.00 | 1.00 | 0.59 | 0.17 | 135.8 | 205.3 |
| 4_guard_still | 25.0 | not passed | 0.00 | 0.56 | 0.44 | 0.36 | 0.03 | 88.9 | 113.9 |
| 5_guard_slow | 15.0 | not passed | 0.00 | 0.52 | 0.48 | 0.11 | 0.02 | 60.0 | 134.9 |
| 6_one_hall_alarm | 15.0 | not passed | 0.00 | 0.47 | 0.53 | 0.22 | 0.03 | 98.7 | 148.1 |
| 7_two_hall_alarms | 15.0 | not passed | 0.00 | 0.39 | 0.61 | 0.21 | 0.02 | 123.9 | 158.3 |
| 8_full | 24.9 | none | 0.00 | 0.28 | 0.72 | 0.16 | 0.01 | 115.7 | 173.8 |

Win, caught, timeout and steal are shares of episodes over the stage's last 1M steps.

- **1_steal_and_return** (FAILED; steals-never-exits, hold-until-timeout, timeout-limited, gate-failed-cap, collapse-recovered): Steal rises from 0.00 to 0.79 by 12 to 15M, falls to 0.35 (18 to 21M) and recovers to 0.86; hold_steps follow it (2.66 to 138.95, then 66.10, then 153.15). Win stays 0.00 and timeout 1.00 all 30M steps. This is much slower than MAPPO seed 1, which had steal 0.79 by 3 to 6M.
- **2_hold** (FAILED; steals-never-exits, hold-until-timeout, gate-failed-cap, flat): Steal is 0.79 to 0.93 and hold_steps 152.52 to 172.70 of ep_len about 205 all stage. Alarm_trips fall from 0.71 to 0.27 per episode, but win is 0.00 and timeout 1.00.
- **3_hold_clean** (FAILED; steals-never-exits, hold-until-timeout, gate-failed-cap, flat): Alarm_trips fall further to 0.16, steal stays 0.89 to 0.93 until the last third and then drops to 0.68 (last 1M 0.59); hold_steps 172.55 to 146.60. Win stays 0.00, timeout 1.00.
- **4_guard_still** (FAILED; catch-limited, timeout-limited, gate-failed-cap, flat): The guard stage starts at caught 0.58, timeout 0.42 and steal 0.25, and stays about there: caught 0.61, timeout 0.39, steal 0.39 in the last 2.5M. Win is 0.00 all stage, hold_steps 58 to 83 and ep_len about 98 to 137. The agents were already unable to win before the guard arrived.
- **5_guard_slow** (FAILED; catch-limited, timeout-limited, shock-recovered): Steal falls from 0.17 to 0.02 with the steal reward removed and recovers only to 0.11. Caught 0.69 to 0.52, timeout 0.31 to 0.48. Win 0.00 throughout.
- **6_one_hall_alarm** (FAILED; timeout-limited, flat): Steal rises from 0.04 to 0.22, caught 0.45 to 0.47, timeout 0.55 to 0.53, hold_steps about 97. Win is 0.00.
- **7_two_hall_alarms** (FAILED; timeout-limited, flat): Steal 0.18 to 0.21, caught 0.41 to 0.39, timeout 0.59 to 0.62, hold_steps 117.87 to 123.77. Win is 0.00.
- **8_full** (FAILED; timeout-limited, flat, no-gate): Steal 0.21 at the start and 0.16 at the end, caught 0.37 to 0.28, timeout 0.63 to 0.72, hold_steps about 127 then 113. Win 0.00 for 24.94M steps.

**Evaluation:** The digest has no evaluation table; this uses maps.csv in outputs/_archive/eval/final_v1_equal_catch_timeout/heist_maa2c/seed1. Win is 0.00 on all 8 maps. Steal is 0.63 on baseline and 0.69 on rand_511533_no_alarms, between 0.00 and 0.12 on the others; caught 0.24 to 0.57.

Videos (decoded frame by frame; whole episodes only):

| Stage | Videos | Episodes | Win | Caught | Timeout | Painting stolen | Mean steps holding the painting's alarm | Timeouts with that alarm still held at the end | Timeouts with the thief already out |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1_steal_and_return | 9 | 17 | 0 | 0 | 17 | 5 | 55 of 204 | 7 of 17 | 0 of 17 |
| 2_hold | 3 | 5 | 0 | 0 | 5 | 5 | 201 of 227 | 5 of 5 | 0 of 5 |
| 3_hold_clean | 4 | 7 | 0 | 0 | 7 | 6 | 186 of 220 | 7 of 7 | 2 of 7 |
| 4_guard_still | 8 | 31 | 0 | 15 | 16 | 11 | 68 of 112 | 13 of 16 | 1 of 16 |
| 5_guard_slow | 4 | 13 | 0 | 9 | 4 | 0 | 76 of 132 | 2 of 4 | 0 of 4 |
| 6_one_hall_alarm | 4 | 10 | 0 | 4 | 6 | 0 | 30 of 172 | 1 of 6 | 0 of 6 |
| 7_two_hall_alarms | 4 | 10 | 0 | 5 | 5 | 0 | 18 of 152 | 2 of 5 | 0 of 5 |
| 8_full | 8 | 24 | 0 | 9 | 15 | 3 | 26 of 142 | 5 of 15 | 0 of 15 |


### _archive/curriculum/final_v1_equal_catch_timeout/heist_maa2c/seed2

*Purpose:* First start of the final curriculum (Nov 24) with MAA2C seed 2, the comparison run for MAPPO, with catch and timeout both at -1 in guard_still; it was stopped early.

**What happened:** Win was 0.00 in every stage that ran. The run stops at the start of 4_guard_still, after 1.36M of 25M steps, so stages 5 to 8 and the evaluation do not exist.

| Stage | Steps (M) | Gate | Win | Caught | Timeout | Steal | Alarm trips | Hold steps | Episode steps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1_steal_and_return | 30.0 | not passed | 0.00 | 0.00 | 1.00 | 0.44 | 1.66 | 82.9 | 205.8 |
| 2_hold | 10.0 | not passed | 0.00 | 0.00 | 1.00 | 0.91 | 0.42 | 167.3 | 204.0 |
| 3_hold_clean | 15.0 | not passed | 0.00 | 0.00 | 1.00 | 0.88 | 0.16 | 169.6 | 205.2 |
| 4_guard_still | 1.4 | stopped early | 0.00 | 0.56 | 0.44 | 0.29 | 0.04 | 60.6 | 118.7 |

Win, caught, timeout and steal are shares of episodes over the stage's last 1M steps.

- **1_steal_and_return** (FAILED; steals-never-exits, hold-until-timeout, timeout-limited, gate-failed-cap): Steal rises from 0.00 to 0.78 (12 to 15M), then bounces between 0.42 and 0.69 and ends at 0.44 in the last 1M. Hold_steps follow steal (4.28 to 137.94, then 111.57 at the end). Win stays 0.00 and timeout 1.00, with alarm_trips 1.66 per episode in the last 1M.
- **2_hold** (FAILED; steals-never-exits, hold-until-timeout, gate-failed-cap, flat): Steal 0.79 to 0.93 and hold_steps 152.52 to 167.32 of ep_len about 205. Alarm_trips fall from 1.01 to 0.42, which is above the 0.3 gate, and win stays 0.00.
- **3_hold_clean** (FAILED; steals-never-exits, hold-until-timeout, gate-failed-cap, flat): Alarm_trips fall to 0.14 (gate 0.2 would have passed), steal 0.89 and hold_steps 171.49 at the end, win 0.00, timeout 1.00.
- **4_guard_still** (FAILED; catch-limited, stopped-early): Only 1.36M steps (98 rows) with no gate.json. Caught falls from 0.77 to 0.37 and timeout rises from 0.23 to 0.63 over the short stage, with steal 0.37 to 0.21 and win 0.00 throughout. The last 1M shows caught 0.56 and timeout 0.44.

Videos (decoded frame by frame; whole episodes only):

| Stage | Videos | Episodes | Win | Caught | Timeout | Painting stolen | Mean steps holding the painting's alarm | Timeouts with that alarm still held at the end | Timeouts with the thief already out |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1_steal_and_return | 9 | 19 | 0 | 0 | 19 | 9 | 89 of 197 | 11 of 19 | 0 of 19 |
| 2_hold | 3 | 7 | 0 | 0 | 7 | 6 | 154 of 195 | 7 of 7 | 1 of 7 |
| 3_hold_clean | 4 | 9 | 0 | 0 | 9 | 9 | 184 of 203 | 9 of 9 | 1 of 9 |


### _archive/curriculum/final_v1_equal_catch_timeout/heist_mappo/seed1

*Purpose:* First start of the final curriculum (Nov 24) with MAPPO seed 1, with catch and timeout both at -1 in the guard_still stage, the setup later changed so a timeout costs more than a catch.

**What happened:** This seed learned the whole task despite the equal catch and timeout rewards. Stages 1 and 2 had 0 wins, wins appeared in 3_hold_clean (0.87), guard_still passed its gate at 0.68, and later stages settled at about 0.48 to 0.55 wins, with all 8 stages run.

| Stage | Steps (M) | Gate | Win | Caught | Timeout | Steal | Alarm trips | Hold steps | Episode steps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1_steal_and_return | 30.0 | not passed | 0.00 | 0.00 | 1.00 | 0.96 | 11.69 | 41.0 | 206.9 |
| 2_hold | 10.0 | not passed | 0.00 | 0.00 | 1.00 | 0.97 | 0.35 | 101.4 | 205.4 |
| 3_hold_clean | 15.0 | not passed | 0.87 | 0.00 | 0.13 | 0.94 | 0.18 | 20.8 | 90.5 |
| 4_guard_still | 21.0 | passed | 0.68 | 0.20 | 0.12 | 0.75 | 0.06 | 25.7 | 72.6 |
| 5_guard_slow | 15.0 | not passed | 0.63 | 0.27 | 0.10 | 0.74 | 0.07 | 14.8 | 61.3 |
| 6_one_hall_alarm | 15.0 | not passed | 0.55 | 0.27 | 0.18 | 0.65 | 0.12 | 36.1 | 79.8 |
| 7_two_hall_alarms | 15.0 | not passed | 0.48 | 0.32 | 0.20 | 0.59 | 0.15 | 43.2 | 84.3 |
| 8_full | 29.0 | none | 0.51 | 0.29 | 0.20 | 0.61 | 0.12 | 41.6 | 82.1 |

Win, caught, timeout and steal are shares of episodes over the stage's last 1M steps.

- **1_steal_and_return** (FAILED; steals-never-exits, timeout-limited, gate-failed-cap, TRIP-noise, flat, chatty-communicator): Without a guard the team learns to steal (steal 0.13 in the first 3M steps, 0.96 at the end) but nobody ever exits, so win stays 0.00 and timeout 1.00 for all 30M steps. Hold time falls from 124.60 steps per episode (3 to 6M) to 41.02 at the end of the stage (ep_len 206.90), while TRIP rises from 0.92 to 11.42 and alarm_trips to 11.69 per episode, which cost nothing in this stage. The communicator sends about 188 messages per episode and the thief about 61.
- **2_hold** (FAILED; steals-never-exits, hold-until-timeout, gate-failed-cap, shock-recovered): The alarm penalty (-0.125) switches on and steal drops from 0.96 to 0.32 in the first 1M steps, then recovers to 0.97. Alarm_trips fall from 2.29 to 0.35 and TRIP from 18.13 to 1.73 per episode, but win stays 0.00, timeout 1.00, and the hacker holds 101.39 of 205.42 steps. The gate failed on win 0.00 (alarm_trips 0.35 was also just over the 0.3 limit).
- **3_hold_clean** (LEARNED; improving, gate-failed-cap): With the penalty at -0.5 wins finally appear and grow steadily from 0.00 to 0.87 (0.03 at 1.5 to 3M, 0.43 at 7.5 to 9M, 0.80 at 12 to 13.5M). Ep_len falls from 205.52 to 90.54, hold_steps from 125.92 to 20.81 and messages collapse (comm_sent 188.27 to 91.49, hacker 15.96 to 0.99). The gate (win 0.9) was missed by a little: win 0.86, alarm_trips 0.18.
- **4_guard_still** (PARTIAL; shock-recovered, improving, gate-passed, catch-limited): The guard starts at win 0.14 and caught 0.75 (steal 0.43, ep_len 58.98), a big drop from 0.87. Catches fall steadily to 0.22 (thief caught 0.39 to 0.13, hacker caught 0.38 to 0.10) while wins rise to 0.68 and timeouts stay 0.12 to 0.26. The gate passed at 20.98M steps (win 0.68, timeout 0.12, caught 0.20), so this seed did not hold until timeout under the equal catch and timeout rewards. The communicator sends on most steps (comm_sent 71.79 of ep_len 72.11) and the ground agents send very little (thief 2.13, hacker 0.25).
- **5_guard_slow** (PARTIAL; catch-limited, flat, gate-failed-cap): With a patrolling guard, catch -1.5 and steal reward 0, win starts at 0.54 and creeps to 0.63 (last 1M), caught 0.39 to 0.27, timeout stays 0.06 to 0.08. Steal stays 0.71 to 0.76, so removing the steal reward did not break the behaviour. The gate failed only on caught (0.27 against 0.25).
- **6_one_hall_alarm** (PARTIAL; improving, gate-failed-cap, catch-limited): One hall alarm lowers win from 0.63 to 0.46 at the start, then it climbs to 0.55 by the end. Caught 0.38 to 0.27 and timeout 0.16 to 0.18, so timeout is slightly over the 0.15 gate (0.18). Alarm_trips run 0.27 at the start and 0.12 at the end.
- **7_two_hall_alarms** (PARTIAL; flat, gate-failed-cap): Win starts at 0.42 and ends at 0.48, with caught about 0.32 and timeout falling from 0.25 to 0.20. Steal is 0.54 to 0.59, ep_len about 85 to 92, alarm_trips 0.16. No collapse, only a small slow gain.
- **8_full** (PARTIAL; improving, no-gate): The full environment is about the same as stage 7: win 0.47 in the first 2.9M steps and 0.52 in the last, caught 0.31 to 0.29, timeout 0.22 to 0.20. The stage ran 28.96M steps and the slope is slow. TRIP stays at 0.00, so there are no decoys.

**Evaluation:** The digest has no evaluation table; this uses maps.csv in outputs/_archive/eval/final_v1_equal_catch_timeout/heist_mappo/seed1. Win is 0.87 on baseline (steal 1.00) but only 0.13 to 0.69 on the other 7 maps (no_alarms 0.41, one_alarm_avoidable 0.30, one_alarm_avoidable_large 0.13, two_alarms_avoidable 0.35, rand_232090_two_alarms 0.14, rand_511533_no_alarms 0.69, rand_678681_one_alarm 0.60), so the policy is not general across map sizes and alarm counts.

Videos (decoded frame by frame; whole episodes only):

| Stage | Videos | Episodes | Win | Caught | Timeout | Painting stolen | Mean steps holding the painting's alarm | Timeouts with that alarm still held at the end | Timeouts with the thief already out |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1_steal_and_return | 9 | 17 | 0 | 0 | 17 | 16 | 69 of 204 | 6 of 17 | 0 of 17 |
| 2_hold | 3 | 5 | 0 | 0 | 5 | 4 | 40 of 227 | 0 of 5 | 0 of 5 |
| 3_hold_clean | 4 | 9 | 5 | 0 | 4 | 8 | 29 of 162 | 0 of 4 | 0 of 4 |
| 4_guard_still | 6 | 38 | 19 | 17 | 2 | 27 | 30 of 62 | 2 of 2 | 0 of 2 |
| 5_guard_slow | 4 | 31 | 22 | 9 | 0 | 26 | 28 of 54 | none | none |
| 6_one_hall_alarm | 4 | 30 | 18 | 9 | 3 | 22 | 13 of 60 | 0 of 3 | 1 of 3 |
| 7_two_hall_alarms | 4 | 17 | 8 | 6 | 3 | 10 | 38 of 95 | 2 of 3 | 0 of 3 |
| 8_full | 9 | 44 | 25 | 10 | 9 | 29 | 31 of 84 | 4 of 9 | 0 of 9 |


### _archive/curriculum/final_v1_equal_catch_timeout/heist_mappo/seed2

*Purpose:* First start of the final curriculum (Nov 24) with MAPPO seed 2, with catch and timeout both at -1 in the guard_still stage, the setup later changed so a timeout costs more than a catch.

**What happened:** This seed never won a single episode in any of the 8 stages. The hacker held the painting's alarm for about 178 of 205 steps already in stages 1 to 3 (no guard at all), so the hold-until-timeout behaviour was learned before guard_still and carried through every later stage.

| Stage | Steps (M) | Gate | Win | Caught | Timeout | Steal | Alarm trips | Hold steps | Episode steps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1_steal_and_return | 30.0 | not passed | 0.00 | 0.00 | 1.00 | 0.96 | 3.29 | 154.3 | 205.8 |
| 2_hold | 10.0 | not passed | 0.00 | 0.00 | 1.00 | 0.95 | 0.18 | 180.0 | 204.0 |
| 3_hold_clean | 15.0 | not passed | 0.00 | 0.00 | 1.00 | 0.98 | 0.02 | 185.9 | 205.2 |
| 4_guard_still | 25.0 | not passed | 0.00 | 0.24 | 0.76 | 0.76 | 0.01 | 142.8 | 167.7 |
| 5_guard_slow | 15.0 | not passed | 0.00 | 0.41 | 0.59 | 0.58 | 0.01 | 91.3 | 156.5 |
| 6_one_hall_alarm | 15.0 | not passed | 0.00 | 0.35 | 0.65 | 0.44 | 0.01 | 131.1 | 164.6 |
| 7_two_hall_alarms | 15.0 | not passed | 0.00 | 0.30 | 0.70 | 0.30 | 0.01 | 142.9 | 169.3 |
| 8_full | 25.0 | none | 0.00 | 0.29 | 0.71 | 0.33 | 0.01 | 140.0 | 171.5 |

Win, caught, timeout and steal are shares of episodes over the stage's last 1M steps.

- **1_steal_and_return** (FAILED; steals-never-exits, hold-until-timeout, timeout-limited, gate-failed-cap, flat): Steal rises from 0.05 to 0.97 by 15M steps but win stays 0.00 and timeout 1.00 all stage. Hold_steps rise from 13.91 to 178.49 of an ep_len of about 205, so the hacker holds until the time limit and the team never exits. At the very end the team becomes messier (alarm_trips 0.55 to 2.21, holds 1.00 to 2.99 in the last 3M steps). The hacker sends about 7 messages and the thief 56 per episode at the end.
- **2_hold** (FAILED; steals-never-exits, hold-until-timeout, gate-failed-cap, flat): With the alarm penalty on, alarm_trips fall from 1.05 to 0.18 per episode and steal stays about 0.95, but win is still 0.00 and timeout 1.00. Hold_steps reach 179.96 of 204.01 steps, so the hacker holds nearly the whole episode.
- **3_hold_clean** (FAILED; steals-never-exits, hold-until-timeout, gate-failed-cap, flat): Alarm_trips fall to 0.02 (the gate wanted 0.2 or less) because the thief now keeps out of alarms, but win stays 0.00. Steal 0.98, hold_steps 185.88 of 205.23, so the hold is even longer than before; the hacker never releases.
- **4_guard_still** (FAILED; hold-until-timeout, timeout-limited, steals-never-exits, gate-failed-cap): The guard is added and every episode ends in a catch or a timeout (caught 0.44, timeout 0.56 at the start). Steal climbs from 0.26 to 0.75 but win stays 0.00; caught falls to 0.24 while timeout rises to 0.76, and hold_steps rise from 64.21 to 142.06 (ep_len 135.84 to 167.46). Because this seed had no wins before the guard, guard_still did not teach this behaviour, it only added catches.
- **5_guard_slow** (FAILED; timeout-limited, catch-limited, shock-recovered, gate-failed-cap): With the steal reward removed steal falls from 0.34 to 0.06 (1.5 to 6M steps) and then recovers to 0.58. Caught 0.49 and timeout 0.51 at the start, 0.41 and 0.59 at the end, win 0.00 all the way. The agents send more messages than before (hacker 11.20 to 34.84 per episode, thief 61.08 to 49.84).
- **6_one_hall_alarm** (FAILED; timeout-limited, flat): Steal is 0.36 to 0.44, caught 0.35 to 0.36, timeout 0.64 to 0.65, hold_steps 113.47 to 130.49. Nothing changes during the stage.
- **7_two_hall_alarms** (FAILED; timeout-limited, flat): Steal 0.29 to 0.31, caught 0.30, timeout 0.69 to 0.70, hold_steps about 140. A flat line of 0.00 win.
- **8_full** (FAILED; timeout-limited, flat, no-gate): The 25M steps of the full environment stay flat: steal 0.32 to 0.34, caught 0.30 to 0.29, timeout 0.70 to 0.71, hold_steps 144.41 to 136.97. Win is 0.00 for the whole stage.

**Evaluation:** The digest has no evaluation table; this uses maps.csv in outputs/_archive/eval/final_v1_equal_catch_timeout/heist_mappo/seed2. Win is 0.00 on all 8 maps, with timeout 0.49 to 0.74 and caught 0.26 to 0.51. Steal is high only on baseline (0.75) and rand_511533_no_alarms (0.88), so the thief can still steal on easy maps but nobody exits.

Videos (decoded frame by frame; whole episodes only):

| Stage | Videos | Episodes | Win | Caught | Timeout | Painting stolen | Mean steps holding the painting's alarm | Timeouts with that alarm still held at the end | Timeouts with the thief already out |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1_steal_and_return | 9 | 19 | 0 | 0 | 19 | 16 | 149 of 197 | 18 of 19 | 1 of 19 |
| 2_hold | 3 | 7 | 0 | 0 | 7 | 7 | 172 of 195 | 7 of 7 | 2 of 7 |
| 3_hold_clean | 4 | 9 | 0 | 0 | 9 | 8 | 180 of 203 | 9 of 9 | 8 of 9 |
| 4_guard_still | 8 | 27 | 0 | 12 | 15 | 12 | 65 of 125 | 11 of 15 | 10 of 15 |
| 5_guard_slow | 4 | 10 | 0 | 5 | 5 | 1 | 77 of 172 | 3 of 5 | 1 of 5 |
| 6_one_hall_alarm | 4 | 13 | 0 | 7 | 6 | 8 | 71 of 122 | 5 of 6 | 5 of 6 |
| 7_two_hall_alarms | 4 | 11 | 0 | 6 | 5 | 5 | 81 of 139 | 3 of 5 | 3 of 5 |
| 8_full | 8 | 20 | 0 | 7 | 13 | 4 | 26 of 162 | 2 of 13 | 2 of 13 |


### _archive/curriculum/final_v1_equal_catch_timeout/heist_mappo/seed3

*Purpose:* First start of the final curriculum (Nov 24) with MAPPO seed 3, with catch and timeout both at -1 in the guard_still stage, the setup later changed so a timeout costs more than a catch.

**What happened:** This seed learned the task without a guard (0.91 wins at the end of 3_hold_clean) and then collapsed in guard_still to 0.01 wins with 0.78 timeouts, the hold-until-timeout failure the team recorded. It never recovered in stages 5 to 7 (0.00 to 0.03 wins), and the run was stopped early in stage 7 at 9.56M of its 15M steps, so stage 8 does not exist.

| Stage | Steps (M) | Gate | Win | Caught | Timeout | Steal | Alarm trips | Hold steps | Episode steps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1_steal_and_return | 30.0 | not passed | 0.33 | 0.00 | 0.67 | 0.88 | 5.38 | 21.7 | 163.4 |
| 2_hold | 10.0 | not passed | 0.69 | 0.00 | 0.31 | 0.91 | 1.56 | 15.9 | 116.8 |
| 3_hold_clean | 15.0 | not passed | 0.91 | 0.00 | 0.09 | 0.96 | 0.29 | 26.2 | 80.8 |
| 4_guard_still | 25.0 | not passed | 0.01 | 0.20 | 0.78 | 0.75 | 0.01 | 145.4 | 174.3 |
| 5_guard_slow | 15.0 | not passed | 0.00 | 0.36 | 0.64 | 0.20 | 0.01 | 93.0 | 165.8 |
| 6_one_hall_alarm | 15.0 | not passed | 0.00 | 0.33 | 0.67 | 0.41 | 0.03 | 83.7 | 168.8 |
| 7_two_hall_alarms | 9.6 | stopped early | 0.03 | 0.36 | 0.60 | 0.38 | 0.06 | 85.8 | 161.2 |

Win, caught, timeout and steal are shares of episodes over the stage's last 1M steps.

- **1_steal_and_return** (PARTIAL; improving, steals-never-exits, TRIP-noise, alarm-sloppy, gate-failed-cap): Steal is above 0.9 by 6M steps but wins appear only after 12M (0.00 at 12 to 15M, 0.09 at 18 to 21M, 0.33 at 27 to 30M). Alarm_trips peak at 17.72 and TRIP at 32.34 per episode (nothing is penalized yet), then both fall (TRIP 1.25, alarm_trips 5.38 in the last 1M). Timeout falls from 1.00 to 0.67 and ep_len from 205.25 to 164.36, so the gate (0.8) failed at the 30M cap.
- **2_hold** (PARTIAL; improving, gate-failed-cap, alarm-sloppy): Win rises from 0.34 to 0.69 (0.51 at 6 to 7M). Alarm_trips fall from 3.22 to 1.56 per episode, still far above the 0.3 gate, and ep_len falls from 162.41 to 116.78. The gate failed on both win and alarm_trips.
- **3_hold_clean** (LEARNED; improving, gate-failed-cap): Win grows from 0.68 to 0.90 (0.91 in the last 1M), timeout 0.32 to 0.10, alarm_trips 0.92 to 0.29, ep_len 116.71 to 80.82. The gate failed only because alarm_trips 0.29 was above 0.2. Messages almost vanish (thief 5.01 to 1.87, hacker 1.77 to 0.26 at the end of stage 2 and 3).
- **4_guard_still** (FAILED; collapse, hold-until-timeout, timeout-limited, steals-never-exits, gate-failed-cap): The still guard drops win to 0.10 in the first 2.5M steps (caught 0.65, timeout 0.25), and win is 0.00 from 5M on. From there timeout climbs from 0.48 to 0.80 and caught falls from 0.65 to 0.19, while hold_steps rise from 42.07 to 150.07 and ep_len from 80.29 to 176.77. Steal still rises from 0.33 to 0.76, so the thief takes the painting but the hacker holds until the time limit. The thief's messages jump from 4.05 to 37.84 and the communicator's from 77.25 to 161.97 per episode, so the team also becomes chatty as it collapses.
- **5_guard_slow** (FAILED; timeout-limited, hold-until-timeout, gate-failed-cap): The start is the collapsed state: win 0.02, steal 0.36 and timeout 0.50 in the first 1.5M steps. Removing the steal reward drops steal to 0.06 to 0.18, and timeout rises to 0.64 with caught 0.36. Win stays between 0.00 and 0.02, hold_steps 110.78 to 89.77, and the thief sends 38.37 then 76.53 messages per episode.
- **6_one_hall_alarm** (FAILED; timeout-limited, flat): Win stays at 0.00 (0.00 in the last 1M), timeout 0.60 to 0.67, caught 0.40 to 0.33. Steal rises slowly from 0.14 to 0.39, and alarm_trips are 0.09 at the start and 0.03 at the end.
- **7_two_hall_alarms** (FAILED; timeout-limited, stopped-early): This stage was stopped at 9.56M of the 15M cap and has no gate.json. Win is 0.00 at the start and rises only at the end, to 0.02 (7.6 to 8.6M) and 0.03 (last 1M), with timeout 0.64 to 0.60 and steal 0.33 to 0.38. No stage 8 exists for this seed.

**Evaluation:** The digest has no evaluation table and no maps.csv was archived for this seed (the run did not finish).

Videos (decoded frame by frame; whole episodes only):

| Stage | Videos | Episodes | Win | Caught | Timeout | Painting stolen | Mean steps holding the painting's alarm | Timeouts with that alarm still held at the end | Timeouts with the thief already out |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1_steal_and_return | 9 | 19 | 1 | 0 | 18 | 15 | 58 of 197 | 6 of 18 | 2 of 18 |
| 2_hold | 3 | 8 | 4 | 0 | 4 | 8 | 30 of 150 | 1 of 4 | 2 of 4 |
| 3_hold_clean | 4 | 17 | 14 | 0 | 3 | 15 | 26 of 102 | 1 of 3 | 1 of 3 |
| 4_guard_still | 8 | 20 | 0 | 6 | 14 | 11 | 126 of 160 | 13 of 14 | 0 of 14 |
| 5_guard_slow | 4 | 13 | 0 | 7 | 6 | 1 | 58 of 121 | 4 of 6 | 0 of 6 |
| 6_one_hall_alarm | 4 | 9 | 0 | 4 | 5 | 3 | 60 of 172 | 4 of 5 | 0 of 5 |
| 7_two_hall_alarms | 3 | 10 | 0 | 7 | 3 | 4 | 62 of 129 | 2 of 3 | 1 of 3 |


### _archive/curriculum/guard_still_cheap_catch_test/heist_mappo/seed1

*Purpose:* Test whether a cheap catch and an expensive timeout in guard_still (catch -0.5, timeout -1.5) lets the team learn instead of hiding, starting from MAPPO seed 1's 3_hold_clean checkpoint.

**What happened:** It learns steadily and does not hide: win rises from 0.13 to 0.46 in 10.41M steps, timeout stays at or below 0.08, and catches fall from 0.84 to 0.47. The run was stopped early (no gate.json, 10.41M of 25M steps), before any gate could pass.

| Stage | Steps (M) | Gate | Win | Caught | Timeout | Steal | Alarm trips | Hold steps | Episode steps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1_guard_still | 10.4 | stopped early | 0.46 | 0.47 | 0.07 | 0.62 | 0.04 | 26.4 | 61.2 |

Win, caught, timeout and steal are shares of episodes over the stage's last 1M steps.

- **1_guard_still** (PARTIAL; improving, catch-limited, shock-recovered): The still guard first catches 0.84 of episodes (ep_len 36.97), then wins climb 0.15, 0.20, 0.23, 0.26, 0.28, 0.33, 0.37, 0.41, 0.46 and catches fall to 0.47 while timeout stays 0.03 to 0.08. Steal rises from 0.44 to 0.62 and ep_len grows to 61.17, hold_steps 9.96 to 26.30. With the equal rewards, seed 1 was at win 0.30 and timeout 0.26 over 8.4 to 10.5M steps.

Videos (decoded frame by frame; whole episodes only):

| Stage | Videos | Episodes | Win | Caught | Timeout | Painting stolen | Mean steps holding the painting's alarm | Timeouts with that alarm still held at the end | Timeouts with the thief already out |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1_guard_still | 3 | 21 | 10 | 11 | 0 | 14 | 15 of 60 | none | none |


### _archive/curriculum/guard_still_cheap_catch_test/heist_mappo/seed3

*Purpose:* Test whether a cheap catch and an expensive timeout in guard_still (catch -0.5, timeout -1.5) avoids the collapse of MAPPO seed 3, starting from that seed's 3_hold_clean checkpoint.

**What happened:** It avoids the collapse in the 10.13M steps that ran: win rises from 0.18 to 0.43, timeout stays between 0.04 and 0.14, and catches fall from 0.78 to 0.47. The run was stopped early (no gate.json, 10.13M of 25M steps).

| Stage | Steps (M) | Gate | Win | Caught | Timeout | Steal | Alarm trips | Hold steps | Episode steps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1_guard_still | 10.1 | stopped early | 0.43 | 0.47 | 0.10 | 0.65 | 0.17 | 28.1 | 62.3 |

Win, caught, timeout and steal are shares of episodes over the stage's last 1M steps.

- **1_guard_still** (PARTIAL; improving, catch-limited, shock-recovered): The still guard first catches 0.78 of episodes (ep_len 40.42). Win stays near 0.18 for 3M steps and then grows to 0.24, 0.29, 0.32, 0.31, 0.38, 0.40, 0.43 while caught falls to 0.47. Timeout is 0.04 to 0.14 and hold_steps 14.73 to 28.23, so the hacker releases; steal rises from 0.44 to 0.65. The original run on the same checkpoint had win 0.00 and timeout 0.63 at 7.5 to 10M steps.

Videos (decoded frame by frame; whole episodes only):

| Stage | Videos | Episodes | Win | Caught | Timeout | Painting stolen | Mean steps holding the painting's alarm | Timeouts with that alarm still held at the end | Timeouts with the thief already out |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1_guard_still | 3 | 17 | 8 | 7 | 2 | 14 | 38 of 70 | 2 of 2 | 0 of 2 |


### _archive/curriculum/guard_still_timeout_test/heist_mappo/seed2

*Purpose:* Test whether a timeout that costs more than a catch (timeout -2, catch -1) lets the team learn in guard_still; this run starts from the stage-3 checkpoint of MAPPO seed 3 (the seed that collapsed) with a different training seed (2).

**What happened:** The team dips first, then recovers: wins fall from 0.13 to 0.06, climb from 10M steps and end at 0.59 after the full 25M steps. The gate failed only narrowly (win 0.59 against 0.6, caught 0.33 against 0.2); timeout ended at 0.08.

| Stage | Steps (M) | Gate | Win | Caught | Timeout | Steal | Alarm trips | Hold steps | Episode steps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1_guard_still | 25.0 | not passed | 0.59 | 0.33 | 0.08 | 0.78 | 0.14 | 23.6 | 69.0 |

Win, caught, timeout and steal are shares of episodes over the stage's last 1M steps.

- **1_guard_still** (PARTIAL; shock-recovered, improving, gate-failed-cap): Timeout rises from 0.20 to 0.38 (5 to 7.5M) with hold_steps 82.90 per episode and ep_len 112.31, the same drift to hiding that ended in the collapse under the equal rewards. From 10M on it turns around: win 0.33, 0.39, 0.47, 0.55, 0.57, 0.59 and timeout falls to 0.08, hold_steps to 23.74, caught 0.67 to 0.33. Steal ends at 0.77. Note the digest's load_path points to seed 3's checkpoint under C:/Users/aiden/..., so this "seed 2" is a second training seed from the same starting checkpoint.

Videos (decoded frame by frame; whole episodes only):

| Stage | Videos | Episodes | Win | Caught | Timeout | Painting stolen | Mean steps holding the painting's alarm | Timeouts with that alarm still held at the end | Timeouts with the thief already out |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1_guard_still | 8 | 41 | 10 | 23 | 8 | 25 | 37 of 86 | 4 of 8 | 2 of 8 |


### _archive/curriculum/guard_still_timeout_test/heist_mappo/seed3

*Purpose:* Test whether a timeout that costs more than a catch (timeout -2, catch -1) fixes the guard_still collapse of MAPPO seed 3, starting from that seed's 3_hold_clean checkpoint.

**What happened:** It did not fix it within the 10.39M steps run: win falls from 0.15 to 0.09 and timeout rises to 0.45, the same hold-until-timeout direction as the original collapse. The run was stopped early (no gate.json, 10.39M of 25M steps), so whether it would have recovered later, as the seed 2 test did after 10M, is unknown.

| Stage | Steps (M) | Gate | Win | Caught | Timeout | Steal | Alarm trips | Hold steps | Episode steps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1_guard_still | 10.4 | stopped early | 0.09 | 0.46 | 0.45 | 0.49 | 0.07 | 95.5 | 123.4 |

Win, caught, timeout and steal are shares of episodes over the stage's last 1M steps.

- **1_guard_still** (WEAK; collapse, hold-until-timeout, timeout-limited, stopped-early): Win starts at 0.15 and falls to 0.02 (5 to 6M), then 0.09 at the end, while timeout rises from 0.05 to 0.50 and hold_steps from 17.74 to 95.47 (ep_len 42.66 to 123.41). Caught falls from 0.80 to 0.46. Steal is 0.49 in the last 1M, up from 0.31 in the middle, so the thief again takes the painting but the hacker holds. At the same step count the original run had win 0.00 and timeout 0.63 (7.5 to 10M).

Videos (decoded frame by frame; whole episodes only):

| Stage | Videos | Episodes | Win | Caught | Timeout | Painting stolen | Mean steps holding the painting's alarm | Timeouts with that alarm still held at the end | Timeouts with the thief already out |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1_guard_still | 3 | 13 | 2 | 6 | 5 | 6 | 55 of 100 | 2 of 5 | 0 of 5 |

