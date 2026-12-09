import os

import hydra
import numpy as np
from omegaconf import OmegaConf, DictConfig
import torch

OmegaConf.register_new_resolver(
    "random",
    lambda x: os.urandom(x).hex(),
)


@hydra.main(config_path="configs", config_name="default", version_base="1.3")
def main(cfg: DictConfig):
    """
    Build the logger and environments from the Hydra config and run the
    algorithm's training loop.

    Heist change 10.10: the algorithm's gamma goes to make_env, which passes
    it to the environment when env.pass_gamma is set.
    """
    logger = hydra.utils.instantiate(cfg.logger, cfg=cfg, _recursive_=False)

    # Heist change 10.10: the algorithm's discount goes to make_env, which
    # passes it to the environment only when env.pass_gamma is set.
    gamma = cfg.algorithm.get("gamma")

    env = hydra.utils.call(cfg.env, seed=cfg.seed, gamma=gamma)

    # Use singular env for evaluation/ recording
    if "parallel_envs" in cfg.env:
        del cfg.env.parallel_envs
    eval_env = hydra.utils.call(
        cfg.env,
        enable_video=True if cfg.algorithm.video_interval else False,
        seed=cfg.seed,
        gamma=gamma,
    )

    torch.set_num_threads(1)

    if cfg.seed is not None:
        torch.manual_seed(cfg.seed)
        np.random.seed(cfg.seed)
    else:
        logger.warning("No seed has been set.")

    assert cfg.env.time_limit is not None, "Time limit must be set."
    hydra.utils.call(
        cfg.algorithm,
        env,
        eval_env,
        logger,
        time_limit=cfg.env.time_limit,
        _recursive_=False,
    )

    return logger.get_state()


if __name__ == "__main__":
    main()
