# COMP4900-MARL-PROJECT

## Contributors

| Name | Student Number | Email |
| --- | --- | --- |
| Ethan Abraham | 101324864 | ethanabraham@cmail.carleton.ca |
| Aiden Dsouza | 101263725 | aidendsouza@cmail.carleton.ca |


## Tests and linting

Install our package with its dev tools (pytest, Black, flake8), then run all
three from the repo root. `codebase/` is excluded from Black and flake8, and
pytest only collects `tests/`.

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m black --check .
.\.venv\Scripts\python.exe -m flake8
.\.venv\Scripts\python.exe -m pytest
```

or

```powershell
pytest; black .; flake8
```
to get everything PR ready in one go once setup

Run `black .` (without `--check`) to reformat before committing.

## Smoke run

A quick end-to-end check that the environment and training loop work: about 20k
steps of IA2C on a small LBF map, which takes roughly 20 seconds on CPU.

To have Claude Code do it, say: *"Follow the Smoke run section of README.md and do a smoke run."*

### Set up

From the repo root, with Python 3.12:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r codebase/requirements.txt
.\.venv\Scripts\python.exe -m pip install -e codebase
.\.venv\Scripts\python.exe -m pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install lbforaging
```

### Run it

From the repo root:

```powershell
.\.venv\Scripts\python.exe codebase/marlbase/run.py +algorithm=ia2c env.name="lbforaging:Foraging-8x8-2p-3f-v3" env.time_limit=25 algorithm.total_steps=20000 algorithm.eval_interval=10000 algorithm.log_interval=10000 seed=1 'hydra.run.dir=outputs/smoke/${algorithm.name}/${random:4}'
```

**Pass:** the log ends with `Completed: 100.00%` and output appears under
`outputs/smoke/ia2c/<id>/`. A mean return of `0.000` is normal: 20k steps is too
short to learn the task.

### Known failures and fixes

#### `OSError: [WinError 126] ... torch\lib\fbgemm.dll or one of its dependencies`

`codebase/requirements.txt` pins torch **2.4.0**, which on Windows needs
`libomp140.x86_64.dll`. The wheel doesn't include it and the VC++
Redistributable doesn't install it. Fix: install torch 2.4.1 into the venv, as
in the set-up step above (the pin in `codebase/requirements.txt` is unchanged):

```powershell
.\.venv\Scripts\python.exe -m pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__)"
```

To confirm the missing DLL is the cause, rather than something else, check
`fbgemm.dll`'s imports. Any import that fails to load with `ctypes.WinDLL` is
the culprit.

#### `OSError: [WinError 123] ... 'outputs\lbforaging:Foraging-...'`

Windows doesn't allow `:` in folder names, and the codebase's
`configs/default.yaml` builds the run dir from `env.name`. The run command above
avoids this by setting `hydra.run.dir` itself. Keep that override on any run
whose `env.name` contains `:`.

### Environment notes

- Python 3.12, venv at `.venv/` in the repo root.
- Working combination: `torch==2.4.1+cpu`, `numpy==2.5.4`.

### Environment speed

`python -m heist_env.benchmark --episodes 1000 --seed 0` plays 1,000 episodes of
random valid actions on random training maps for each of two policies and prints
the steps per second. "uniform" picks from every valid action. Both ground agents
start on the exit, so most of its episodes end at once with an early exit.
"no_early_exit" never picks EXIT before the steal, so its episodes run on to a
catch or a timeout.

Measured Nov 7 2026 on Ethan's PC (one CPU core; Python 3.12.10, numpy 2.5.4,
gymnasium 0.29.1), through `gym.make`, with main as of PR #59 (padded masks and
episode metrics):

| Policy | Steps | Steps/s (step only) | Steps/s (with resets) | Outcomes |
| --- | --- | --- | --- | --- |
| uniform | 9,797 | 1,808 | 1,305 | 847 early exit, 151 caught, 2 timeout |
| no_early_exit | 54,872 | 1,805 | 1,691 | 973 caught, 27 timeout, 1 steal |

These numbers are from before EXIT was masked until the painting is stolen.
With that mask, "uniform" can no longer exit early, so it now plays the same
episodes as "no_early_exit" and the "uniform" row above no longer applies.

So the environment runs at about 1,800 steps per second, and 10M environment
steps take about 1.5 hours before any network cost. The steps and outcomes are
the same on every run with the same seed; the rates vary by up to about 25% from
run to run with what else the PC is doing, so take the best of a few runs. The same 1,000-episode runs
are a test (`tests/test_benchmark.py`, marked `slow`; skip them with
`python -m pytest -m "not slow"`).

## Training run

One Heist training run, from the repo root. The run length (30M environment
steps), a checkpoint every 3M steps, a video every 3M steps, the learning rate
(1e-4) and gradient clipping (0.5) are defaults in
`configs/algorithm/heist_ia2c.yaml`, `heist_maa2c.yaml`, `heist_ippo.yaml` and
`heist_mappo.yaml`, so the command only names the algorithm, the map, the seed
and the output folder:

```powershell
.\.venv\Scripts\python.exe codebase/marlbase/run.py --config-dir configs +env=heist +algorithm=heist_maa2c env.map=baseline seed=1 'hydra.run.dir=outputs/baseline/${algorithm.name}/${now:%Y-%m-%d_%H-%M-%S}_default_seed${seed}'
```

- Use `+algorithm=heist_ia2c` for IA2C, `+algorithm=heist_ippo` for IPPO and
  `+algorithm=heist_mappo` for MAPPO. The four configs differ only in the critic
  (independent or centralised) and the update (A2C or PPO).
  Leave out `env.map=baseline` to train on
  random maps, and change `outputs/baseline` in the folder to `outputs/random`.
- Any other change goes on the command line as an override, and its short name
  goes into the folder name in place of `default`, so the folder says what the
  run changed. The settings the baseline runs have used so far (learning
  rate 1e-4 and gradient clipping 0.5 were overrides too, before they became
  the defaults):

  | Override | In the folder name |
  | --- | --- |
  | `algorithm.entropy_coef=0.01` | `ent0-01` |
  | `env.guard=false` | `noguard` |
  | `env.rewards.alarm_triggered=0` | `noalarm` |
  | `env.rewards.alarm_triggered=-0.125` | `alarm0-125` |
  | `algorithm.total_steps=1e8` | `100M` |

  For example, the MAA2C run on the baseline map with no guard:

  ```powershell
  .\.venv\Scripts\python.exe codebase/marlbase/run.py --config-dir configs +env=heist +algorithm=heist_maa2c env.map=baseline seed=1 env.guard=false 'hydra.run.dir=outputs/baseline/${algorithm.name}/${now:%Y-%m-%d_%H-%M-%S}_noguard_seed${seed}'
  ```

- To start a run from a checkpoint an earlier run saved, add
  `algorithm.load_path=<full path to a model_s*.pt file>` (change 10.15). The
  path must be absolute, because Hydra runs from the run's output folder. The
  new run must use the same algorithm and network settings, and its step count
  starts at 0.
- Every run ends by saving its last model to `checkpoints/model_s<step>.pt` and
  writing `gate.json` to its folder (change 10.16). To stop a run once it is
  good enough, set `algorithm.stop_when` (`window`, `min_steps` and
  `conditions`; see the comment in the codebase's `configs/default.yaml`).
- The folder starts with the run's start time, so runs sort in the order they
  ran. It holds `config.yaml`, `results.csv`, `run.log`, `gate.json`, `checkpoints/` and
  `videos/`. `outputs/` is not in Git.
- Run one training job at a time. Two at once start 96 worker processes and
  run out of Windows paging file (`WinError 1455`).

## Curriculum run

A curriculum trains each seed through the stages in
`configs/curriculum/heist.yaml`. Each stage starts from the stage before it and
stops at its gate or its step cap. The stages, gates and step budget live in
that file, so tuning the curriculum changes only the file. Print the commands
first, then run them:

```powershell
.\.venv\Scripts\python.exe -m heist_env.curriculum --algorithm heist_maa2c --dry-run
```

```powershell
.\.venv\Scripts\python.exe -m heist_env.curriculum --algorithm heist_maa2c
```

- `--seeds 1 2` trains only those seeds; the default is the file's `seeds`.
- Each stage runs in
  `outputs/curriculum/<name>/<algorithm>/seed<seed>/<k>_<stage>/`. Each seed's
  `manifest.json` records every stage's steps, gate result, checkpoint and git
  commit; it is what the report cites.
- A rerun skips the stages the manifest holds, so a stopped curriculum carries
  on where it ended. The rerun refuses to start if the file has changed since
  the seed started: give the curriculum a new `name` instead.

## Evaluation run

The evaluation script plays a run's checkpoint on every map in
`configs/eval/heist.yaml` (the 6 evaluation maps, then `baseline`, 500 episodes
each) and writes two CSVs. A run is a folder that training wrote, with
`config.yaml` and `checkpoints/`; for a curriculum seed, use the last stage's
folder for the final model, or an earlier one to see what it had learned by
then:

```powershell
.\.venv\Scripts\python.exe -m heist_env.evaluate outputs/curriculum/six_stage_v1/heist_maa2c/seed1/8_full
```

The CSVs go in the run's own folder, one folder per checkpoint, so evaluating
another run or checkpoint never replaces an earlier result:

- `<run>/eval/s<step>/episodes.csv` has one row per episode: the run,
  algorithm, training seed and checkpoint step, the map, the episode and its
  seed, the return, the steps, the outcome, every metric and the hold list.
- `<run>/eval/s<step>/maps.csv` has one row per run and map: the mean of every
  episode column (`mean_win` is the win rate) and the ratios (steps to win,
  drop rates, mean hold length, unshaped return).
- Actions are sampled from the policy, as in training, not taken greedily.
- Each map is played with `configs/env/heist.yaml` and only the run's own
  ablation switch (`ablation_keys` in the eval config), never the last
  curriculum stage's settings.
- Episode i on every map uses seed `base_seed` + i, so every run meets the same
  guard starts, and the same command gives the same files again.
- `--out` and `--summary`, given together, put every run's rows in one pair of
  CSVs instead (replaced on each call). `--maps`, `--episodes` and `--step`
  override the config for a quick check.

To combine a configuration's 5 seeds into the primary result, the mean per map
with its 95% confidence interval (`mean +/- 2.776 * s / sqrt(5)`), pass each
seed's `maps.csv` to the aggregation script. `--label` names the configuration
(an ablation shares MAA2C's algorithm name, so give it its own), and
`configs/eval/aggregate.yaml` holds the seed count and t-value:

```powershell
.\.venv\Scripts\python.exe -m heist_env.aggregate (Get-ChildItem outputs/curriculum/seven_stage_v1/heist_maa2c/seed*/7_full/eval/s*/maps.csv) --label maa2c --out outputs/eval/maa2c.csv
```
