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
