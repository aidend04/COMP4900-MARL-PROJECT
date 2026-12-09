from collections import namedtuple
import json
from pathlib import Path

from einops import rearrange
import numpy as np
from gymnasium.spaces import Box, flatdim
import hydra
from omegaconf import DictConfig
import torch

from marlbase.utils.gate import Gate
from marlbase.utils.video import VideoRecorder

# Heist change 10.1: states holds the true state at every step, or None when
# the model's critics don't read it. It defaults to None, so a Batch built
# without it still works.
Batch = namedtuple(
    "Batch",
    ["obss", "actions", "rewards", "dones", "filled", "action_masks", "states"],
    defaults=(None,),
)


def state_space_from_info(info: dict) -> Box | None:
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

    # If state is not in info, return None.
    if "state" not in info:
        return None

    # Get the state's dimensions
    state_dim = np.stack(info["state"]).shape[-1]

    # Return a Box space with bounds 0 and 1, and the correct shape.
    return Box(low=0.0, high=1.0, shape=(state_dim,), dtype=np.float32)


def _log_progress(infos, step, updates, logger):
    infos.append({"updates": updates, "environment_steps": step})
    logger.log_metrics(infos)


def _collect_trajectories(
    envs, model, max_ep_length, parallel_envs, n_agents, device, use_proper_termination
):
    """
    Play one rollout of up to max_ep_length steps in every parallel
    environment and return the last step, the Batch and the finished
    episodes' infos.

    Heist changes: the Batch keeps the true state at every step when the
    critics read it (10.1); an environment's episode is logged only while it
    is still running, so each environment logs at most one episode (10.14).
    """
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
    # start of step t. IA2C gets a state space too but never reads it, so it
    # keeps no buffer.
    if model.critic_reads_state:
        if "state" not in info:
            raise ValueError(
                "The model's critics read the true state, but the environment "
                "gave no state in its reset info."
            )
        batch_state = torch.zeros(
            max_ep_length + 1, parallel_envs, model.state_dim, device=device
        )

        # Set initial state (the true state at the start of step 0) from the
        # reset info.
        batch_state[0] = torch.tensor(
            np.stack(info["state"], dtype=np.float32), device=device
        )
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

        # Heist change 10.1:
        # Store the true state at the start of step t + 1 in row [t + 1]
        # for the running environments.
        if batch_state is not None:
            if "state" not in info:
                raise ValueError(
                    "The model's critics read the true state, but the environment "
                    "gave no state in its step info."
                )
            batch_state[t + 1, running] = torch.tensor(
                np.stack(info["state"], dtype=np.float32), device=device
            )[running]

        if done.any():
            for i, d in enumerate(done):
                # Heist change 10.14: do not include info for an environment that
                # has already finished
                if d and running[i]:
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
    """
    Play the model for n_timesteps steps in one environment and save the
    frames as a video at path.

    Heist changes: the video plays at the environment's render_fps (10.7);
    each agent's observation becomes its own tensor, and the per-agent masks
    are stacked into one, since the agents' sizes differ (10.8).
    """
    # Heist change 10.7: play the video at the environment's own frame rate
    # (render_fps in its metadata), or at 30 if it does not set one.
    recorder = VideoRecorder(fps=env.unwrapped.metadata.get("render_fps", 30))
    done = True

    for _ in range(n_timesteps):
        if done:
            obss, info = env.reset()
            hiddens = model.init_actor_hiddens(1)
            if "action_mask" in info:
                # Heist change 10.8: the action mask is a list of arrays,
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
                    # Heist change 10.8: the action mask is a list of arrays,
                    # one per agent, so we need to stack them into a single array
                    # and then convert to a tensor. (Fixes issue #63)
                    mask = np.stack(info["action_mask"], dtype=np.float32)
                    action_mask = torch.tensor(mask, dtype=torch.float32, device=device)
            done = done or truncated
        recorder.record_frame(env)

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    recorder.save(path)


def load_checkpoint(model, load_path, device):
    """
    Heist change 10.15: load a saved checkpoint's weights into a model that
    has just been built, so a run can start from an earlier run's model (each
    curriculum stage starts from the stage before it).

    The file is one that main saves: torch.save(model.state_dict(), ...), so
    it holds the actors, the critics and the target critics, and nothing else.
    The optimiser is not in it, so the new run's optimiser starts fresh, and
    the run's step and update counts start at 0.

    The path must be absolute. Hydra changes into the run's output folder
    before main runs, so a relative path would be looked up there, not where
    the command was typed.

    The model must have the same layers and sizes as the one that was saved.
    load_state_dict checks this (strict by default) and raises on a missing
    key or a size mismatch, which stops the run rather than training a model
    that was only partly loaded.

    Parameters:
        model: The model main has just built (A2CNetwork or PPONetwork).
        load_path: The checkpoint file's absolute path, a str or a Path.
        device: The device the model is on (cfg.model.device), so a
            checkpoint saved on "cuda" also loads on "cpu".

    Raises:
        ValueError: If load_path is not absolute.
        FileNotFoundError: If there is no file at load_path.
        RuntimeError: From load_state_dict, if the checkpoint does not fit
            the model.
    """
    path = Path(load_path)
    if not path.is_absolute():
        raise ValueError(
            f"load_path {load_path} is not absolute. Hydra runs from the "
            "run's output folder, so give the checkpoint's full path."
        )
    if not path.is_file():
        raise FileNotFoundError(f"load_path {load_path} is not a file.")

    # Strict by default: a checkpoint that does not fit the model raises.
    # The weights are copied into the tensors the optimiser already holds, so
    # the optimiser needs no rebuild.
    state_dict = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    print(f"Loaded checkpoint from {load_path}.")


def finish_run(model, step, gate):
    """
    Heist change 10.16: end a run by saving its last model and writing
    gate.json, whether the run stopped at its gate or reached total_steps.

    The model goes to checkpoints/model_s<step>.pt, the name eval.py looks
    for, so the run's newest checkpoint is always its last step. Without
    this a run that stopped between two save_interval marks would only have
    the earlier one.

    gate.json, in the run's output folder, is what the curriculum driver
    reads to decide what the next stage loads:
        steps: the environment steps the run used (an int).
        passed: true or false with a gate (gate.passed(step)); null without
            one.
        means: the gate's means over its last window (gate.means(step)), or
            null without a gate or with no episode in the window.
        checkpoint: the saved file's path, relative to the run's folder.

    Both paths are relative: Hydra has already changed into the run's output
    folder.

    Parameters:
        model: The trained model.
        step: The run's environment-step count.
        gate: The run's Gate, or None when stop_when is null.
    """
    # Save the last model under the name eval.py looks for.
    checkpoint = f"checkpoints/model_s{step}.pt"
    Path("checkpoints").mkdir(exist_ok=True)
    torch.save(model.state_dict(), checkpoint)

    data = {
        "steps": int(step),
        "passed": gate.passed(step) if gate is not None else None,
        "means": gate.means(step) if gate is not None else None,
        "checkpoint": checkpoint,
    }
    with open("gate.json", "w") as f:
        json.dump(data, f, indent=2)


def main(envs, eval_env, logger, time_limit, **cfg):
    """
    Train an actor-critic model (IA2C, MAA2C, IPPO, MAPPO) for
    total_steps environment steps.

    Heist changes: the critics are sized from the true state (10.1); the
    model can start from a checkpoint, algorithm.load_path (10.15); a gate,
    algorithm.stop_when, can stop the run early, and every run ends by saving
    its last model and writing gate.json (10.16).
    """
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

    # Heist change 10.15: start from a saved checkpoint when the config
    # names one. null (the default) trains from scratch. get, so a config
    # built without the key also trains from scratch.
    load_path = cfg.get("load_path")
    if load_path is not None:
        load_checkpoint(model, load_path, cfg.model.device)

    # Heist change 10.16: a gate that stops the run once it is good enough.
    # null (the default) runs to total_steps.
    stop_when = cfg.get("stop_when")
    if stop_when is not None:
        gate = Gate(stop_when.window, stop_when.min_steps, stop_when.conditions)
    else:
        gate = None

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

        # Heist change 10.16: keep this rollout's finished episodes for the
        # gate, before the update's metrics are appended to the same list.
        episodes = list(infos)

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

        # Heist change 10.16: stop once the gate passes. This comes after
        # step is advanced, so the gate sees the steps this rollout used.
        if gate is not None:
            gate.add(step, episodes)
            if gate.passed(step):
                break

    # Heist change 10.16: every run, gate or not, saves its last model and
    # writes gate.json.
    finish_run(model, step, gate)

    envs.close()
