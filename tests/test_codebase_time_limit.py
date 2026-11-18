"""
Tests for turning off the codebase's time-limit wrapper (change 10.3): the env
config key time_limit_wrapper (True in the codebase's default.yaml, false in
configs/env/heist.yaml) tells make_env whether to add gym.wrappers.TimeLimit.
With it off, HeistEnv alone ends each episode at its own T_max; other envs,
such as the README's LBF smoke run, keep the wrapper. env.time_limit stays in
the config, because run.py asserts it is set and the algorithm uses it as the
rollout buffer length.

The last section tests change 10.10 with the same fixtures: run.py and eval.py
pass algorithm.gamma to make_env, which hands it to the environment as gamma
when env.pass_gamma is set (true in configs/env/heist.yaml, False in the
codebase's default.yaml), so reward shaping always uses the algorithm's
discount.

The tests need torch, hydra and the codebase (marlbase) installed. They are
skipped where those are missing, so the rest of the suite runs without them.
"""

from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest
from omegaconf import OmegaConf

from heist_env.metrics import HeistMetrics

pytest.importorskip("torch")
hydra = pytest.importorskip("hydra")
run = pytest.importorskip("marlbase.run")
envs = pytest.importorskip("marlbase.utils.envs")
mwrappers = pytest.importorskip("marlbase.utils.wrappers")

# run.py and eval.py both register the "random" resolver when imported, and
# OmegaConf refuses a second registration, so clear it before importing eval.py.
OmegaConf.clear_resolver("random")
marl_eval = pytest.importorskip("marlbase.eval")

REPO = Path(__file__).resolve().parents[1]
CODEBASE_CONFIGS = Path(run.__file__).resolve().parent / "configs"
OUR_CONFIGS = REPO / "configs"

# A time limit far below any map's T_max (the 10x10 baseline map has 59 floor
# cells or more, so T_max is over 100). An episode that ends at this step was
# cut by the wrapper; one that goes past it was not.
SHORT_LIMIT = 5

# Thief STAY, hacker STAY, communicator SILENT (see Action IDs in CLAUDE.md).
STAY = (4, 4, 0)

# The README's smoke-run environment, a non-Heist env that keeps the wrapper.
# Nothing is built from it, so lbforaging need not be installed.
LBF_NAME = "lbforaging:Foraging-8x8-2p-3f-v3"
LBF_LIMIT = 25

# A seed where the guard never catches the still agents on the baseline map, so
# the episode runs to T_max (138). Seed 0 ends with a catch at step 50.
TIMEOUT_SEED = 1


def compose(*overrides, heist=True):
    """
    Return the config that run.py builds for `--config-dir configs +env=heist
    +algorithm=maa2c seed=0`, plus any extra overrides. With heist=False,
    +env=heist is left out, so the env block is the codebase's default.
    """
    env = ["+env=heist"] if heist else []
    with hydra.initialize_config_dir(
        config_dir=str(CODEBASE_CONFIGS), version_base="1.3"
    ):
        return hydra.compose(
            "default",
            overrides=[
                f"hydra.searchpath=[file://{OUR_CONFIGS.as_posix()}]",
                *env,
                "+algorithm=maa2c",
                "seed=0",
                *overrides,
            ],
        )


class FakeLogger:
    """
    Stands in for the codebase's logger, so run.main writes no files.
    """

    def warning(self, message):
        pass

    def get_state(self):
        return None


@pytest.fixture
def run_main(monkeypatch):
    """
    Fixture that runs run.main on a config with hydra.utils.call and
    hydra.utils.instantiate replaced, so nothing is built or trained. Returns
    a function that takes the config and returns the recorded calls as
    (env_calls, algorithm_calls), each a list of keyword dicts in call order.
    """

    def _run(cfg):
        env_calls, algorithm_calls = [], []

        def fake_call(config, *args, **kwargs):
            if config is cfg.env:
                # Copy the config so the eval call's `del parallel_envs`
                # doesn't change what the first call recorded.
                env_calls.append({"config": OmegaConf.to_container(config), **kwargs})
            else:
                algorithm_calls.append(kwargs)

        monkeypatch.setattr(hydra.utils, "call", fake_call)
        monkeypatch.setattr(
            hydra.utils, "instantiate", lambda *args, **kwargs: FakeLogger()
        )
        run.main(cfg)
        return env_calls, algorithm_calls

    return _run


def build_like_run(run_main, *overrides):
    """
    Build the evaluation environment with the keywords run.main passes to its
    eval_env call, through the codebase's real make_env. Returns the env.
    """
    env_calls, _ = run_main(compose(*overrides))
    eval_call = env_calls[1]
    config = eval_call.pop("config")
    config.pop("_target_")
    return envs.make_env(**{**config, **eval_call})


def wrapper_chain(env):
    """
    Return the classes of every wrapper around env, outermost first.
    """
    chain = []
    while isinstance(env, gym.Wrapper):
        chain.append(type(env))
        env = env.env
    return chain


# --- What run.main passes ------------------------------------------------------


def test_run_builds_both_heist_envs_with_the_wrapper_off(run_main):
    """
    Test that run.main builds the training and the evaluation environment from
    the Heist config, with time_limit_wrapper false and time_limit 432, and
    overrides neither by keyword, so make_env skips the TimeLimit wrapper for
    both.
    """
    env_calls, _ = run_main(compose())

    assert len(env_calls) == 2
    for call in env_calls:
        assert "time_limit" not in call
        assert "time_limit_wrapper" not in call
        assert call["config"]["time_limit_wrapper"] is False
        assert call["config"]["time_limit"] == 432


def test_other_envs_keep_the_time_limit_wrapper(run_main):
    """
    Test that a non-Heist run, the README's LBF smoke run, gets the codebase's
    default time_limit_wrapper (True) and its own time_limit in both env
    calls, so make_env still adds TimeLimit for it.
    """
    cfg = compose(f"env.name={LBF_NAME}", f"env.time_limit={LBF_LIMIT}", heist=False)
    env_calls, _ = run_main(cfg)

    assert len(env_calls) == 2
    for call in env_calls:
        assert call["config"]["time_limit_wrapper"] is True
        assert call["config"]["time_limit"] == LBF_LIMIT


def test_the_algorithm_still_gets_the_config_time_limit(run_main):
    """
    Test that the algorithm still gets env.time_limit (432) as its time_limit,
    which ac/train.py uses as the rollout buffer length.
    """
    cfg = compose()
    _, algorithm_calls = run_main(cfg)

    assert len(algorithm_calls) == 1
    assert algorithm_calls[0]["time_limit"] == cfg.env.time_limit == 432


def test_the_config_time_limit_is_left_unchanged(run_main):
    """
    Test that run.main does not set env.time_limit to None in the config
    itself: the wrapper is skipped by the call keyword only.
    """
    cfg = compose()
    run_main(cfg)

    assert cfg.env.time_limit == 432


def test_run_still_requires_a_time_limit(run_main):
    """
    Test that run.main still refuses to start without env.time_limit, as the
    codebase's assert does.
    """
    with pytest.raises(AssertionError, match="Time limit must be set"):
        run_main(compose("env.time_limit=null"))


# --- The environment run.main builds ---------------------------------------------


def test_the_built_env_has_no_time_limit_wrapper(run_main):
    """
    Test that the evaluation environment, built with run.main's keywords,
    has no TimeLimit anywhere in its wrapper chain, while the config's other
    wrappers are still there.
    """
    env = build_like_run(run_main, "env.map=baseline")
    chain = wrapper_chain(env)

    assert gym.wrappers.TimeLimit not in chain
    assert mwrappers.FlattenObservation in chain
    assert HeistMetrics in chain
    env.close()


def test_the_switch_not_the_name_decides(run_main):
    """
    Test that the Heist env built with time_limit_wrapper on gets TimeLimit,
    so the switch decides, not the env's name.
    """
    env = build_like_run(run_main, "env.map=baseline", "env.time_limit_wrapper=true")

    assert gym.wrappers.TimeLimit in wrapper_chain(env)
    env.close()


def test_a_config_without_the_switch_keeps_the_wrapper():
    """
    Test that make_env still adds TimeLimit for a config with no
    time_limit_wrapper key, such as a run's config.yaml saved before the key
    existed, as the codebase did before change 10.3.
    """
    cfg = compose("env.map=baseline")
    config = OmegaConf.to_container(cfg.env)
    for key in ("_target_", "parallel_envs", "time_limit_wrapper"):
        config.pop(key)
    env = envs.make_env(seed=0, gamma=cfg.algorithm.gamma, **config)

    assert gym.wrappers.TimeLimit in wrapper_chain(env)
    env.close()


def test_a_short_config_time_limit_does_not_cut_the_episode(run_main):
    """
    Test the change end to end: with env.time_limit set to 5, an episode on
    the baseline map where every agent stays still runs past step 5, is never
    truncated, and ends with terminated at the environment's own T_max as a
    timeout. With the wrapper, it would be truncated at step 5.
    """
    env = build_like_run(run_main, "env.map=baseline", f"env.time_limit={SHORT_LIMIT}")
    env.reset(seed=TIMEOUT_SEED)
    t_max = env.unwrapped.T_max

    steps, terminated, truncated, info = 0, False, False, {}
    while not (terminated or truncated):
        _, _, terminated, truncated, info = env.step(STAY)
        steps += 1
        assert not truncated, f"truncated at step {steps}"

    assert steps > SHORT_LIMIT
    assert steps == t_max
    assert info["heist/timeout"] == 1
    env.close()


def test_the_vector_env_runs_past_a_short_config_time_limit(run_main):
    """
    Test that the training environment (the parallel vector env run.main
    builds first) is not cut at a short env.time_limit either: two
    environments on the baseline map, every agent staying still, are not done
    after step 5.
    """
    env_calls, _ = run_main(
        compose(
            "env.map=baseline",
            f"env.time_limit={SHORT_LIMIT}",
            "env.parallel_envs=2",
        )
    )
    train_call = env_calls[0]
    config = train_call.pop("config")
    config.pop("_target_")
    vector = envs.make_env(**{**config, **train_call})
    actions = tuple(np.array([a, a]) for a in STAY)

    try:
        for _ in range(SHORT_LIMIT + 1):
            _, _, terminated, truncated, _ = vector.step(actions)
            assert not np.any(truncated)
            assert not np.any(terminated)
    finally:
        vector.close()


# --- eval.py ---------------------------------------------------------------------


def test_eval_builds_its_env_from_the_saved_switch(monkeypatch, tmp_path):
    """
    Test that eval.py, which rebuilds the environment from a run's saved
    config.yaml to evaluate a checkpoint, builds it from the saved config with
    time_limit_wrapper false and no time_limit override, so evaluation
    episodes are not wrapped in TimeLimit either.
    """
    run_cfg = compose()
    OmegaConf.save(run_cfg, tmp_path / "config.yaml")
    (tmp_path / "checkpoints").mkdir()
    (tmp_path / "checkpoints" / "model_s0.pt").touch()

    env_calls = []

    def fake_call(config, *args, **kwargs):
        if "_target_" in config and config._target_ == run_cfg.env._target_:
            env_calls.append({"config": OmegaConf.to_container(config), **kwargs})

    monkeypatch.setattr(hydra.utils, "call", fake_call)
    marl_eval.main(OmegaConf.create({"path": str(tmp_path), "seed": 0, "load_step": 0}))

    assert len(env_calls) == 1
    assert "time_limit" not in env_calls[0]
    assert env_calls[0]["config"]["time_limit_wrapper"] is False
    assert env_calls[0]["config"]["time_limit"] == 432


# --- Change 10.10: the algorithm's gamma reaches the environment -----------------


def test_run_passes_the_algorithms_gamma_to_both_envs(run_main):
    """
    Test that run.main passes algorithm.gamma to the training and the
    evaluation environment, and that the Heist config asks for it.
    """
    cfg = compose()
    env_calls, _ = run_main(cfg)

    assert len(env_calls) == 2
    for call in env_calls:
        assert call["gamma"] == cfg.algorithm.gamma
        assert call["config"]["pass_gamma"] is True
        assert "shaping_gamma" not in call["config"]


@pytest.mark.parametrize("gamma", [0.9, 1.0])
def test_the_built_env_shapes_with_the_algorithms_gamma(run_main, gamma):
    """
    Test the change end to end: whatever algorithm.gamma is set to, the Heist
    environment run.main builds uses that value as its shaping discount.
    """
    env = build_like_run(run_main, "env.map=baseline", f"algorithm.gamma={gamma}")

    assert env.unwrapped.gamma == gamma
    env.close()


def test_the_vector_env_gets_the_algorithms_gamma(run_main):
    """
    Test that the training environment (the parallel vector env) gets the
    algorithm's gamma in every copy.
    """
    env_calls, _ = run_main(
        compose("env.map=baseline", "env.parallel_envs=2", "algorithm.gamma=0.9")
    )
    train_call = env_calls[0]
    config = train_call.pop("config")
    config.pop("_target_")
    vector = envs.make_env(**{**config, **train_call})

    try:
        assert vector.get_attr("gamma") == (0.9, 0.9)
    finally:
        vector.close()


def test_other_envs_are_not_given_gamma(run_main):
    """
    Test that a non-Heist run keeps the codebase's default pass_gamma (False),
    so make_env does not hand its environment a gamma argument it would not
    accept.
    """
    cfg = compose(f"env.name={LBF_NAME}", f"env.time_limit={LBF_LIMIT}", heist=False)
    env_calls, _ = run_main(cfg)

    for call in env_calls:
        assert call["config"]["pass_gamma"] is False
    assert envs._with_gamma({"sight": 2}, False, cfg.algorithm.gamma) == {"sight": 2}


def test_pass_gamma_without_a_gamma_is_rejected():
    """
    Test that asking for gamma when the algorithm config has none raises a
    clear error, not a missing-argument error from deep inside gym.make.
    """
    with pytest.raises(ValueError, match="pass_gamma"):
        envs._with_gamma({}, True, None)


def test_eval_passes_the_saved_runs_gamma(monkeypatch, tmp_path):
    """
    Test that eval.py, which rebuilds the environment from a run's saved
    config.yaml, passes that run's own algorithm.gamma to it.
    """
    run_cfg = compose("algorithm.gamma=0.9")
    OmegaConf.save(run_cfg, tmp_path / "config.yaml")
    (tmp_path / "checkpoints").mkdir()
    (tmp_path / "checkpoints" / "model_s0.pt").touch()

    env_calls = []

    def fake_call(config, *args, **kwargs):
        if "_target_" in config and config._target_ == run_cfg.env._target_:
            env_calls.append(kwargs)

    monkeypatch.setattr(hydra.utils, "call", fake_call)
    marl_eval.main(OmegaConf.create({"path": str(tmp_path), "seed": 0, "load_step": 0}))

    assert len(env_calls) == 1
    assert env_calls[0]["gamma"] == 0.9
