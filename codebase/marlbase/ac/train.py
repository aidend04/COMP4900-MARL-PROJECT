from collections import namedtuple
from pathlib import Path

from einops import rearrange
import numpy as np
from gymnasium.spaces import Box, flatdim
import hydra
from omegaconf import DictConfig
import torch

from marlbase.utils.video import VideoRecorder

# Heist change 10.1: states holds the true state at every step, or None when
# the model's critics don't read it. It defaults to None, so a Batch built
# without it still works.
Batch = namedtuple(
    "Batch",
    ["obss", "actions", "rewards", "dones", "filled", "action_masks", "states"],
    defaults=(None,),
)


def state_space_from_info(info):
    """
    Heist change 10.1: return the space of the environment's true state, read
    from a reset's info, so the model can size its critics. Return None when
    the environment puts no "state" in info.

    The size comes from info rather than from an attribute on the environment:
    asking a vector environment's worker for an attribute its environment
    doesn't have raises inside the worker, and gymnasium then shuts that worker
    down. Reading info works the same for every environment.

    Parameters:
        info: The info dict from env.reset() (one environment, so
            info["state"] is an array of shape (state_dim,)) or from
            envs.reset() (a vector environment: info["state"] is an object
            array with one state array per environment, as for the action
            masks).

    Returns:
        A float32 Box of shape (state_dim,) with bounds 0 and 1, or None.
    """
    # TODO (Ethan, Change the MAA2C critic input):
    #   1. Return None when "state" is not in info.
    #   2. Take state_dim from the last dimension of np.stack(info["state"]).
    #      np.stack turns the vector environment's object array into
    #      (envs, state_dim) and leaves one environment's (state_dim,) as it
    #      is, so both give the same size.
    #   3. Return Box(0.0, 1.0, (state_dim,), np.float32). Every true-state
    #      value is between 0 and 1 (CLAUDE.md, True state).
    #   Gotcha: reading info["state"].shape[-1] directly gives the number of
    #   environments for a vector environment, not the state's size. Its info
    #   also has a "_state" key (which environments returned a state); that is
    #   not the state, so ignore it.
    raise NotImplementedError("state_space_from_info is not implemented yet")


def _log_progress(infos, step, updates, logger):
    infos.append({"updates": updates, "environment_steps": step})
    logger.log_metrics(infos)


def _collect_trajectories(
    envs, model, max_ep_length, parallel_envs, n_agents, device, use_proper_termination
):
    running = torch.ones(parallel_envs, device=device, dtype=torch.bool)

    # creates and initialises storage
    obss, info = envs.reset()
    obss = [torch.tensor(o, device=device) for o in obss]
    parallel_envs = envs.observation_space[0].shape[0]
    obs_dim = flatdim(envs.single_observation_space)
    num_actions = max(action_space.n for action_space in envs.single_action_space)

    batch_obs = torch.zeros(
        max_ep_length + 1,
        parallel_envs,
        obs_dim,
        device=device,
    )
    batch_done = torch.zeros(
        max_ep_length + 1, parallel_envs, device=device, dtype=torch.bool
    )
    batch_act = torch.zeros(
        max_ep_length, parallel_envs, n_agents, device=device, dtype=torch.long
    )
    batch_rew = torch.zeros(max_ep_length, parallel_envs, n_agents, device=device)
    batch_filled = torch.zeros(max_ep_length, parallel_envs, device=device)
    t = 0
    infos = []

    # if the environment provides action masks, use them
    if "action_mask" in info:
        batch_action_masks = torch.ones(
            max_ep_length + 1, parallel_envs, n_agents, num_actions, device=device
        )
        mask = np.stack(info["action_mask"], dtype=np.float32)
        action_mask = torch.tensor(mask, dtype=torch.float32, device=device)
        batch_action_masks[0] = action_mask
        action_mask = action_mask.swapaxes(0, 1)
    else:
        batch_action_masks = None
        action_mask = None

    # Heist change 10.1: keep the true state at every step when the model's
    # critics read it, laid out like batch_obs: row t is the state at the
    # start of step t.
    if model.state_dim is not None:
        # TODO (Ethan, Change the MAA2C critic input): make the state buffer.
        #   1. If "state" is not in info, raise a ValueError: the model was
        #      built with a state space but the environment gives no state.
        #   2. batch_state = zeros of shape (max_ep_length + 1, parallel_envs,
        #      model.state_dim), float32, on device (like batch_obs).
        #   3. Row 0 is the reset's state. info["state"] is an object array
        #      with one state per environment, so stack it first, as the
        #      masks above are (np.stack(..., dtype=np.float32)), then make it
        #      a tensor on device.
        #   Delete the raise below once done.
        raise NotImplementedError("the rollout's state buffer is not implemented yet")
    else:
        batch_state = None

    # set initial obs
    batch_obs[0] = torch.cat(obss, dim=-1)

    actor_hiddens = model.init_actor_hiddens(parallel_envs)

    while running.any():
        with torch.no_grad():
            actions, actor_hiddens = model.act(
                obss,
                actor_hiddens,
                action_mask=action_mask,
            )

        next_obss, rewards, done, truncated, info = envs.step(
            actions.squeeze().tolist()
        )
        next_obss = [torch.tensor(o, device=device) for o in next_obss]

        done = torch.tensor(done, dtype=torch.bool, device=device)
        truncated = torch.tensor(truncated, dtype=torch.bool, device=device)
        if not use_proper_termination:
            # TODO: does this make sense?
            done = torch.logical_or(done, truncated)

        batch_obs[t + 1, running, :] = torch.cat(next_obss, dim=1)[running]
        batch_act[t, running] = rearrange(actions, "N B 1 -> B N")[running]
        batch_done[t + 1, running] = done[running]
        batch_rew[t, running] = torch.tensor(
            rewards, dtype=torch.float32, device=device
        )[running]
        batch_filled[t, running] = 1
        if "action_mask" in info:
            mask = np.stack(info["action_mask"], dtype=np.float32)
            action_mask = torch.tensor(mask, dtype=torch.float32, device=device)
            batch_action_masks[t + 1, running] = action_mask[running]
            action_mask = action_mask.swapaxes(0, 1)

        # TODO (Ethan, Change the MAA2C critic input): when batch_state is not
        # None, store this step's info["state"] (stacked as at reset) in row
        # t + 1 for the running environments only, as batch_obs does above.
        # Raise the same ValueError if a step's info has no state. When an
        # episode ends here, the vector environment has already reset that
        # environment, so its state is the next episode's first, like its
        # observation. That is fine: the environment stops running below, and
        # its done flag stops the return from bootstrapping off that row.

        if done.any():
            for i, d in enumerate(done):
                if d:
                    assert (
                        "final_info" in info
                        and info["final_info"][i] is not None
                        and "episode_returns" in info["final_info"][i]
                    ), "Finished episode info does not contain expected statistics."
                    infos.append(info["final_info"][i])
                    running[i] = False

        t += 1
        obss = next_obss

    batch = Batch(
        batch_obs,
        batch_act,
        batch_rew,
        batch_done,
        batch_filled,
        batch_action_masks,
        batch_state,
    )

    return t, batch, infos


def record_episodes(env, model, n_timesteps, path, device):
    # Heist change 10.7: play the video at the environment's own frame rate
    # (render_fps in its metadata), or at 30 if it does not set one.
    recorder = VideoRecorder(fps=env.unwrapped.metadata.get("render_fps", 30))
    done = True

    for _ in range(n_timesteps):
        if done:
            obss, info = env.reset()
            hiddens = model.init_actor_hiddens(1)
            if "action_mask" in info:
                # Heist change 10.10: the action mask is a list of arrays,
                # one per agent, so we need to stack them into a single array
                # and then convert to a tensor. (Fixes issue #63)
                mask = np.stack(info["action_mask"], dtype=np.float32)
                action_mask = torch.tensor(mask, dtype=torch.float32, device=device)
            else:
                action_mask = None
            done = False
        else:
            with torch.no_grad():
                # Heist change 10.8: the agents' observations can differ in
                # length, so they can't be one tensor. Make one tensor per
                # agent, each a batch of 1, as the training loop does.
                obss = [
                    torch.tensor(o, dtype=torch.float32, device=device).unsqueeze(0)
                    for o in obss
                ]
                actions, hiddens = model.act(obss, hiddens, action_mask)
                obss, _, done, truncated, info = env.step([a.item() for a in actions])
                if "action_mask" in info:
                    # Heist change 10.10: the action mask is a list of arrays,
                    # one per agent, so we need to stack them into a single array
                    # and then convert to a tensor. (Fixes issue #63)
                    mask = np.stack(info["action_mask"], dtype=np.float32)
                    action_mask = torch.tensor(mask, dtype=torch.float32, device=device)
            done = done or truncated
        recorder.record_frame(env)

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    recorder.save(path)


def main(envs, eval_env, logger, time_limit, **cfg):
    cfg = DictConfig(cfg)

    # Heist change 10.1: size the critics from the true state in a reset's
    # info (None for an environment without one). The rollout resets again
    # before it starts, so this only shifts the random maps by one episode.
    _, info = envs.reset()
    state_space = state_space_from_info(info)

    model = hydra.utils.instantiate(
        cfg.model,
        envs.single_observation_space,
        envs.single_action_space,
        cfg,
        state_space=state_space,
    )
    logger.watch(model)

    parallel_envs = envs.observation_space[0].shape[0]

    step = 0
    updates = 0
    last_eval = 0
    last_save = 0
    last_video = 0
    while step < cfg.total_steps + 1:
        t, batch, infos = _collect_trajectories(
            envs,
            model,
            time_limit,
            parallel_envs,
            model.n_agents,
            cfg.model.device,
            cfg.use_proper_termination,
        )

        metrics = model.update(batch, step)
        infos.append(metrics)

        if (step - last_eval) >= cfg.eval_interval:
            _log_progress(infos, step, updates, logger)
            last_eval = step

        if cfg.save_interval and (step - last_save) >= cfg.save_interval:
            Path("checkpoints").mkdir(exist_ok=True)
            torch.save(model.state_dict(), f"checkpoints/model_s{step}.pt")
            last_save = step

        if cfg.video_interval and (step - last_video) >= cfg.video_interval:
            record_episodes(
                eval_env,
                model,
                cfg.video_frames,
                f"./videos/step-{step}.mp4",
                cfg.model.device,
            )
            last_video = step

        updates += 1
        step += t * parallel_envs

    envs.close()
