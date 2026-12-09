import hydra
from omegaconf import DictConfig
import torch

from marlbase.ac.train import record_episodes, state_space_from_info


def main(env, ckpt_path, **cfg):
    """
    Load an actor-critic checkpoint and record videos of it.

    Heist change 10.1: the critics are built with the true state's size, as in
    training, so the checkpoint's weights fit.
    """
    cfg = DictConfig(cfg)

    # Heist change 10.1: build the critics with the same true-state size as in
    # training, or the checkpoint's critic weights won't fit.
    _, info = env.reset()
    state_space = state_space_from_info(info)

    model = hydra.utils.instantiate(
        cfg.model, env.observation_space, env.action_space, cfg, state_space=state_space
    )
    print(f"Loading model from {ckpt_path}")
    state_dict = torch.load(ckpt_path, weights_only=True)
    model.load_state_dict(state_dict)

    record_episodes(
        env,
        model,
        cfg.video_frames,
        "./eval.mp4",
        cfg.model.device,
    )

    env.close()
