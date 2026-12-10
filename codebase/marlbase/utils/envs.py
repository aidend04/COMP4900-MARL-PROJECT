from functools import partial
import random

import gymnasium as gym
from gymnasium.envs.registration import load_env_creator
from omegaconf import DictConfig

from marlbase.utils import wrappers as mwrappers
from marlbase.utils.smaclite_wrapper import SMACliteWrapper


def _with_gamma(kwargs, pass_gamma, gamma):
    """
    Heist change 10.10: return the environment's keyword arguments, with the
    algorithm's discount added as gamma when env.pass_gamma is set, so an
    environment's reward shaping uses the same discount as the algorithm. Off
    by default, so other environments are built as before.

    Raises:
        ValueError: If pass_gamma is set but gamma is None.
    """
    if not pass_gamma:
        return kwargs
    if gamma is None:
        raise ValueError(
            "env.pass_gamma is set, but no gamma was given: the algorithm "
            "config needs a gamma."
        )
    return {**kwargs, "gamma": gamma}


def _make_parallel_envs(
    name,
    parallel_envs,
    wrappers,
    time_limit,
    clear_info,
    observe_id,
    standardise_rewards,
    seed,
    enable_video,
    time_limit_wrapper=True,
    pass_gamma=False,
    gamma=None,
    **kwargs,
):
    """
    Build parallel_envs copies of the environment in an async vector env.

    Heist changes: time_limit_wrapper False skips the TimeLimit wrapper (10.3);
    a "module:Class" entry in wrappers loads a wrapper from outside the
    codebase (10.9); pass_gamma hands gamma to the environment (10.10).
    """
    kwargs = _with_gamma(kwargs, pass_gamma, gamma)

    def _env_thunk(seed):
        if "smaclite" in name:
            import smaclite  # noqa

            env = gym.make(
                name,
                seed=seed,
                render_mode="rgb_array" if enable_video else None,
                **kwargs,
            )
            env = SMACliteWrapper(env)
        else:
            env = gym.make(
                name, **kwargs, render_mode="rgb_array" if enable_video else None
            )
        if clear_info:
            env = mwrappers.ClearInfo(env)
        # Heist change 10.3: env.time_limit_wrapper turns the TimeLimit wrapper
        # off for an env that ends its own episodes, while time_limit stays set
        # for the algorithm.
        if time_limit and time_limit_wrapper:
            env = gym.wrappers.TimeLimit(env, time_limit)
        env = mwrappers.RecordEpisodeStatistics(env)
        if observe_id:
            env = mwrappers.ObserveID(env)
        if standardise_rewards:
            env = mwrappers.StandardiseReward(env)
        if wrappers is not None:
            for wrapper in wrappers:
                # Heist change 10.9: an entry like "module:Class" names a
                # wrapper outside the codebase, loaded the way gymnasium loads
                # an environment's entry point.
                if ":" in wrapper:
                    wrapper = load_env_creator(wrapper)
                else:
                    wrapper = (
                        getattr(mwrappers, wrapper)
                        if hasattr(mwrappers, wrapper)
                        else getattr(gym.wrappers, wrapper)
                    )
                env = wrapper(env)
        env.reset(seed=seed)
        return env

    if seed is None:
        seed = random.randint(0, 99999)

    envs = gym.vector.AsyncVectorEnv(
        [partial(_env_thunk, seed + i) for i in range(parallel_envs)]
    )

    return envs


def _make_env(
    name,
    time_limit,
    clear_info,
    observe_id,
    standardise_rewards,
    wrappers,
    seed,
    enable_video,
    time_limit_wrapper=True,
    pass_gamma=False,
    gamma=None,
    **kwargs,
):
    """
    Build one environment with the configured wrappers.

    Heist changes: the same as _make_parallel_envs (10.3, 10.9, 10.10).
    """
    kwargs = _with_gamma(kwargs, pass_gamma, gamma)
    if "smaclite" in name:
        import smaclite  # noqa

        env = gym.make(
            name,
            seed=seed,
            render_mode="rgb_array" if enable_video else None,
            **kwargs,
        )
        env = SMACliteWrapper(env)
    else:
        env = gym.make(
            name, render_mode="rgb_array" if enable_video else None, **kwargs
        )
    if clear_info:
        env = mwrappers.ClearInfo(env)
    # Heist change 10.3: env.time_limit_wrapper turns the TimeLimit wrapper off
    # for an env that ends its own episodes, while time_limit stays set for the
    # algorithm.
    if time_limit and time_limit_wrapper:
        env = gym.wrappers.TimeLimit(env, time_limit)
    env = mwrappers.RecordEpisodeStatistics(env)
    if observe_id:
        env = mwrappers.ObserveID(env)
    if standardise_rewards:
        env = mwrappers.StandardiseReward(env)
    if wrappers is not None:
        for wrapper in wrappers:
            # Heist change 10.9: an entry like "module:Class" names a wrapper
            # outside the codebase, loaded the way gymnasium loads an
            # environment's entry point.
            if ":" in wrapper:
                wrapper = load_env_creator(wrapper)
            else:
                wrapper = (
                    getattr(mwrappers, wrapper)
                    if hasattr(mwrappers, wrapper)
                    else getattr(gym.wrappers, wrapper)
                )
            env = wrapper(env)

    env.reset(seed=seed)
    return env


def make_env(seed, enable_video=False, gamma=None, **env_config):
    """
    Build the environment from the env config: a vector env when
    parallel_envs is set, otherwise one environment.

    Heist change 10.10: gamma is the algorithm's discount, from run.py and
    eval.py. It only reaches the environment when env.pass_gamma is set.
    """
    env_config = DictConfig(env_config)
    if "parallel_envs" in env_config and env_config.parallel_envs:
        return _make_parallel_envs(
            **env_config, enable_video=enable_video, seed=seed, gamma=gamma
        )
    return _make_env(**env_config, enable_video=enable_video, seed=seed, gamma=gamma)
