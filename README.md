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
| `heist_env/` | The environment (`Heist-v0`), the curriculum driver, the evaluation script and the results scripts (`win_rate.py`, `plot_results.py`) |
| `codebase/` | The MARL book's codebase (IA2C, MAA2C, MAPPO), with our changes |
| `configs/` | Hydra configs: `env/`, `algorithm/`, `curriculum/`, `eval/` |
| `tests/` | pytest tests for `heist_env` |
| `queue_*.ps1` | The scripts that run the final runs on each PC |
| `docs/ai-use.md` | The AI-use log |
| `docs/run-analysis.md` | What happened in every final run, stage by stage (`run-analysis-archive.md` has the early runs) |
| `docs/figures/` | The result charts and `summary.csv`, made by `heist_env.plot_results` (`working_seeds/`: the same without the collapsed seeds; `frame_sheets/`: the frame sheets of example episodes that `run-analysis.md` shows) |
| `outputs/` | Runs, checkpoints and videos. Not in Git |

## Set up

Python 3.12, from the repo root:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r codebase/requirements.txt
.\.venv\Scripts\python.exe -m pip install -e codebase
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cpu
```

The last line replaces the pinned torch 2.4.0, which fails on Windows with `WinError 126 ... fbgemm.dll`. Training on the GPU needs a CUDA build of torch instead (Aiden's PC has 2.7.1+cu128).

## Tests and linting

```powershell
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m black .
.\.venv\Scripts\python.exe -m flake8
```

`codebase/` is left out of Black and flake8. `python -m pytest -m "not slow"` skips the slow tests.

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

## Results: win rates and charts

`heist_env/win_rate.py` gives the mean win rate across seeds with a confidence interval, `mean ± t * s / sqrt(n)` (s is the standard deviation across the n seeds, t is Student's t for n - 1). Give it one or more run folders, each holding one `seed<k>` folder per seed.

The evaluation win rate (the main result): each seed's `maps.csv`, averaged over the 7 maps without `baseline`.

```powershell
.\.venv\Scripts\python.exe -m heist_env.win_rate outputs/eval/final/heist_mappo outputs/eval/final/heist_ippo
```

It prints one line per folder, for example `outputs/eval/final/heist_mappo: win 0.255 +/- 0.225 (90% CI, n=5; seeds: 0.472, 0.000, 0.431, 0.373, 0.000)`.

The training win rate against environment steps: each seed's `results.csv` files, the 8 stages joined end to end and cut into bins.

```powershell
.\.venv\Scripts\python.exe -m heist_env.win_rate --training outputs/curriculum/final/heist_mappo --out outputs/mappo_curve.csv
```

- The interval is 90% by default, the level we report (with at most 5 seeds a 95% interval is mostly noise). `--confidence 0.95` gives a 95% interval; the choices are 0.80, 0.90, 0.95 and 0.99.
- `--out file.csv` also saves the table: one row per folder, or with `--training` one row per folder and bin (steps, seeds, mean, half-width).
- `--bin 2e6` sets the training bin in steps (the default is 1M).
- `--seeds 1 3 4` uses only those seeds of every folder given.
- A folder with one seed has no interval. A table of t-values in the script covers 2 to 10 seeds.

All the charts and the table of secondary metrics (`summary.csv`: catch rate, timeout rate, messages, hold length and the rest, each with its interval):

```powershell
.\.venv\Scripts\python.exe -m heist_env.plot_results --confidence 0.90 --out docs/figures
```

The runs it reads are listed in `RUNS` at the top of `heist_env/plot_results.py`. It takes about a minute.

A second set of the same charts without the seeds that ended with no working policy, for comparison only:

```powershell
.\.venv\Scripts\python.exe -m heist_env.plot_results --min-win 0.05 --out docs/figures/working_seeds
```

`--min-win 0.05` drops every seed whose evaluation win rate on the 7 maps is under 0.05, prints which seeds it dropped and writes the same line along the bottom of each chart. The seeds are picked after seeing their results, so these charts show what a run reaches when it works; the main result stays the one with every seed.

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
