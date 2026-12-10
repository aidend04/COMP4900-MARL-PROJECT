# Heist on a Budget

A MARL heist game with suboptimal communication: the term project for COMP 4900I (Multiagent Aspects of Deep RL, Carleton University, Fall 2026).

A communicator with an incomplete map guides a thief and a hacker over a half-duplex radio, against a scripted guard. The thief must steal the painting and both must get out unseen. `CLAUDE.md` is the full spec.

| Name | Student Number | Email |
| --- | --- | --- |
| Ethan Abraham | 101324864 | ethanabraham@cmail.carleton.ca |
| Aiden Dsouza | 101263725 | aidendsouza@cmail.carleton.ca |

## What is where

| Path | What |
| --- | --- |
| `heist_env/` | The environment (`Heist-v0`), the curriculum driver and the evaluation script |
| `codebase/` | The MARL book's codebase (IA2C, MAA2C, MAPPO), with our changes |
| `configs/` | Hydra configs: `env/`, `algorithm/`, `curriculum/`, `eval/` |
| `tests/` | pytest tests for `heist_env` |
| `queue_*.ps1` | The scripts that run the final runs on each PC |
| `docs/ai-use.md` | The AI-use log |
| `outputs/` | Runs, checkpoints and videos. Not in Git |
| `results-archive/` | The combined outputs of our runs, plus the docs folder from the results analysis (graphs and summary CSVs), as a 7-Zip archive split into 9 parts. Not in Git: download all 9 parts into one folder from the [Results archive release](https://github.com/aidend04/COMP4900-MARL-PROJECT/releases/tag/results-archive) and open `results.7z.001` with 7-Zip |

### Where each part of the model lives

| Part | File |
| --- | --- |
| Environment, step order, rewards and reward shaping | `heist_env/env.py` |
| Maps: file format, rules, BFS | `heist_env/grid_map.py`, `heist_env/maps/` |
| Random training maps | `heist_env/map_generator.py` |
| Alarm zones and states | `heist_env/alarms.py` |
| Line of sight | `heist_env/line_of_sight.py` |
| Scripted guard | `heist_env/guard.py` |
| Actions and action rules | `heist_env/actions.py`, `heist_env/masks.py` |
| Radio and messages | `heist_env/radio.py`, `heist_env/comm_map.py` |
| Observations and the critics' true state | `heist_env/observations/` |
| Episode metrics | `heist_env/metrics.py` |
| Actors and critics (IA2C, MAA2C, IPPO, MAPPO) | `codebase/marlbase/ac/model.py`, `codebase/marlbase/utils/models.py` |
| Training loop, checkpoints, gate | `codebase/marlbase/ac/train.py`, `codebase/marlbase/utils/gate.py` |
| Curriculum | `heist_env/curriculum.py`, `configs/curriculum/` |
| Evaluation | `heist_env/evaluate.py`, `configs/eval/` |

Every change to `codebase/` is marked `Heist change 10.x`, numbered as in the table of changes in `CLAUDE.md`.

## Set up

Windows with Python 3.12.10 and an NVIDIA GPU (the final runs used an RTX 5070):

```powershell
git clone https://github.com/aidend04/COMP4900-MARL-PROJECT.git
cd COMP4900-MARL-PROJECT
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r codebase/requirements.txt
.\.venv\Scripts\python.exe -m pip install -e codebase
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
```

The last line replaces the pinned torch 2.4.0, which fails on Windows with `WinError 126 ... fbgemm.dll` and has no build for the RTX 50 series. Every Heist algorithm config trains on `cuda`. To run only the tests on a PC without a GPU, install `torch==2.4.1 --index-url https://download.pytorch.org/whl/cpu` instead.

## Tests and linting

```powershell
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m black .
.\.venv\Scripts\python.exe -m flake8
```

`codebase/` is left out of Black and flake8. `python -m pytest -m "not slow"` skips the slow tests.

## Reproduce a main run

The main result is MAPPO trained with the final curriculum (8 stages, 150M steps). One seed takes about 8.5 hours on an RTX 5070. Train seed 1:

```powershell
.\.venv\Scripts\python.exe -m heist_env.curriculum --algorithm heist_mappo --config configs/curriculum/final.yaml --seeds 1
```

It writes `outputs/curriculum/final/heist_mappo/seed1/`, one folder per stage, and `manifest.json` with every stage's steps and gate result. Then evaluate the last stage, 500 episodes on each of the 8 maps of `configs/eval/final.yaml`:

```powershell
.\.venv\Scripts\python.exe -m heist_env.evaluate outputs/curriculum/final/heist_mappo/seed1/8_full --config configs/eval/final.yaml --out outputs/eval/final/heist_mappo/seed1/episodes.csv --summary outputs/eval/final/heist_mappo/seed1/maps.csv
```

`maps.csv` has one row per map; `mean_win` is the win rate. Evaluating the same checkpoint again gives the same rows. Seeds 2 and 3 use `--seeds 2` and `seed2` in the paths. Combining seeds is left to the reader: the per-seed `maps.csv` and `episodes.csv` files hold the raw results.

## Final runs

**[configs/curriculum/README.md](configs/curriculum/README.md)** has the run list and every step: start, check in, stop, restart. In short, each PC runs its queue from the repo root:

```powershell
powershell -ExecutionPolicy Bypass -File queue_ethan.ps1
```

## Other runs

One training run (30M steps; leave out `env.map=baseline` for random maps):

```powershell
.\.venv\Scripts\python.exe codebase/marlbase/run.py --config-dir configs +env=heist +algorithm=heist_mappo env.map=baseline seed=1 'hydra.run.dir=outputs/baseline/${algorithm.name}/${now:%Y-%m-%d_%H-%M-%S}_default_seed${seed}'
```

One curriculum seed (add `--dry-run` to print the plan without training):

```powershell
.\.venv\Scripts\python.exe -m heist_env.curriculum --algorithm heist_mappo --config configs/curriculum/final.yaml --seeds 1
```

Evaluate a run folder (always pass `--out` and `--summary`, or the default files are overwritten):

```powershell
.\.venv\Scripts\python.exe -m heist_env.evaluate outputs/curriculum/final/heist_mappo/seed1/8_full --config configs/eval/final.yaml --out outputs/eval/final/heist_mappo/seed1/episodes.csv --summary outputs/eval/final/heist_mappo/seed1/maps.csv
```

- Algorithms: `heist_ia2c`, `heist_maa2c`, `heist_ippo`, `heist_mappo`, and `heist_maa2c_memoryless` and `heist_mappo_memoryless` for the memoryless ablation. Any other setting is a Hydra override on the command line.
- Run one training job at a time. Two at once run out of Windows paging file (`WinError 1455`).
- A run folder holds `config.yaml`, `results.csv`, `run.log`, `gate.json`, `checkpoints/` and `videos/`. A curriculum seed also has `manifest.json`, which records every stage's steps, gate result and Git commit.
- A stopped curriculum carries on where it ended when its command is run again. It refuses to resume if its file changed: give the curriculum a new `name`.
- The comments at the top of each config file, `heist_env/curriculum.py` and `heist_env/evaluate.py` have the details.

## Smoke run

A 20-second check that the codebase trains at all: 20k steps of IA2C on a small LBF map.

```powershell
.\.venv\Scripts\python.exe -m pip install lbforaging
.\.venv\Scripts\python.exe codebase/marlbase/run.py +algorithm=ia2c env.name="lbforaging:Foraging-8x8-2p-3f-v3" env.time_limit=25 algorithm.total_steps=20000 algorithm.eval_interval=10000 algorithm.log_interval=10000 seed=1 'hydra.run.dir=outputs/smoke/${algorithm.name}/${random:4}'
```

It passes when the log ends with `Completed: 100.00%`. A mean return of 0 is normal at 20k steps. Keep the `hydra.run.dir` override on any run whose `env.name` has a `:` in it, since Windows does not allow `:` in folder names (`WinError 123`).

`python -m heist_env.benchmark --episodes 1000 --seed 0` measures the environment's speed: about 1,800 steps a second on one CPU core (measured Nov 7).

## Credits

- The learning code is the MARL book's codebase, <https://github.com/marl-book/codebase>: Albrecht, Christianos & Schäfer (2024), *Multi-Agent Reinforcement Learning: Foundations and Modern Approaches*, MIT Press.
- Every AI use is logged in [docs/ai-use.md](docs/ai-use.md).
- [CONTRIBUTING.md](CONTRIBUTING.md) has the branch and pull-request rules.
