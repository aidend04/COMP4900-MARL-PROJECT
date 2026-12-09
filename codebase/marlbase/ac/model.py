from collections import defaultdict

from einops import rearrange
from gymnasium.spaces import flatdim
import torch
from torch.distributions import Categorical
import torch.nn as nn
from torch import optim

from marlbase.utils.models import MultiAgentIndependentNetwork, MultiAgentSharedNetwork
from marlbase.utils.utils import (
    MultiCategorical,
    compute_nstep_returns,
    dones_after_end,
)
from marlbase.utils.standardise_stream import RunningMeanStd


def _split_batch(splits):
    def thunk(batch):
        return torch.split(batch, splits, dim=-1)

    return thunk


class A2CNetwork(nn.Module):
    """
    The actors and critics for IA2C and MAA2C (and, through PPONetwork, IPPO
    and MAPPO), one per agent, with the A2C update.

    Heist changes: the centralised critic reads its own agent's history plus
    the true state (10.1); each agent has its own GRU switch (10.2, in
    utils/models.py); masks are cut to each agent's action count (10.6); the
    update logs grad_norm and update_norm (10.12), keeps padded steps done
    (10.11) and refreshes the target critics by update count (10.13).
    """

    def __init__(
        self,
        obs_space,
        action_space,
        cfg,
        actor,
        critic,
        device,
        state_space=None,
    ):
        """
        Build the actors, critics, target critics and optimiser.

        Parameters:
            obs_space, action_space: One space per agent.
            cfg: The algorithm config.
            actor, critic: The model config's actor and critic sections.
            device: The torch device.
            state_space: The true state's Box (change 10.1), or None for an
                environment without one, which keeps the codebase's critic.
        """
        super(A2CNetwork, self).__init__()
        self.gamma = cfg.gamma
        self.entropy_coef = cfg.entropy_coef
        self.n_steps = cfg.n_steps
        self.grad_clip = cfg.grad_clip
        self.value_loss_coef = cfg.value_loss_coef
        self.device = device

        self.n_agents = len(obs_space)
        obs_dims = [flatdim(o) for o in obs_space]
        act_dims = [flatdim(a) for a in action_space]

        if not actor.parameter_sharing:
            self.actor = MultiAgentIndependentNetwork(
                obs_dims,
                list(actor.layers),
                act_dims,
                actor.use_rnn,
                actor.use_orthogonal_init,
            )
        else:
            self.actor = MultiAgentSharedNetwork(
                obs_dims,
                list(actor.layers),
                act_dims,
                actor.parameter_sharing,
                actor.use_rnn,
                actor.use_orthogonal_init,
            )

        self.centralised_critic = critic.centralised

        # Heist change 10.1: a centralised critic reads its own agent's
        # observation plus the environment's true state (info["state"]), not
        # every agent's observation joined. state_space is the true state's
        # Box (see ac/train.py, state_space_from_info), or None for an
        # environment without one, which keeps the codebase's joined input. A
        # critic that is not centralised (IA2C) never reads the state.
        self.state_dim = flatdim(state_space) if state_space is not None else None
        self.critic_reads_state = critic.centralised and self.state_dim is not None
        if self.critic_reads_state:
            critic_obs_shape = [obs_dim + self.state_dim for obs_dim in obs_dims]
        else:
            critic_obs_shape = (
                self.n_agents * [sum(obs_dims)] if critic.centralised else obs_dims
            )

        if not critic.parameter_sharing:
            self.critic = MultiAgentIndependentNetwork(
                critic_obs_shape,
                list(critic.layers),
                [1] * self.n_agents,
                critic.use_rnn,
                critic.use_orthogonal_init,
            )
            self.target_critic = MultiAgentIndependentNetwork(
                critic_obs_shape,
                list(critic.layers),
                [1] * self.n_agents,
                critic.use_rnn,
                critic.use_orthogonal_init,
            )
        else:
            self.critic = MultiAgentSharedNetwork(
                critic_obs_shape,
                list(critic.layers),
                [1] * self.n_agents,
                critic.parameter_sharing,
                critic.use_rnn,
                critic.use_orthogonal_init,
            )
            self.target_critic = MultiAgentSharedNetwork(
                critic_obs_shape,
                list(critic.layers),
                [1] * self.n_agents,
                critic.parameter_sharing,
                critic.use_rnn,
                critic.use_orthogonal_init,
            )

        self.soft_update(1.0)
        self.to(device)

        optimizer = getattr(optim, cfg.optimizer)
        if type(optimizer) is str:
            optimizer = getattr(optim, optimizer)
        self.optimizer_class = optimizer

        lr = cfg.lr
        self.optimizer = optimizer(self.parameters(), lr=lr)
        self.target_update_interval_or_tau = cfg.target_update_interval_or_tau

        self.updates = 0
        self.last_target_update = 0

        self.standardise_returns = cfg.standardise_returns
        if self.standardise_returns:
            self.ret_ms = RunningMeanStd(shape=(self.n_agents,), device=device)

        self.split_obs = _split_batch([flatdim(s) for s in obs_space])
        self.split_act = _split_batch(self.n_agents * [1])

        print(self)

    def init_critic_hiddens(self, batch_size, target=False):
        if target:
            return self.target_critic.init_hiddens(batch_size, self.device)
        else:
            return self.critic.init_hiddens(batch_size, self.device)

    def init_actor_hiddens(self, batch_size):
        return self.actor.init_hiddens(batch_size, self.device)

    def forward(self, inputs, rnn_hxs, masks):
        raise NotImplementedError(
            "Forward not implemented. Use act, get_value, get_target_value or evaluate_actions instead."
        )

    def get_dist(self, action_logits, action_mask=None):
        """
        Return the agents' action distribution, with masked actions given a
        logit of -1e8.

        Heist change 10.6: each agent's mask is cut to its own action count,
        since the environment pads every mask to the longest action set.
        """
        if action_mask is not None:
            masked_logits = []
            for logits, mask in zip(action_logits, action_mask):
                # Heist change 10.6: the environment pads every agent's mask to
                # the same length, with the extra entries at the end. Keep only
                # the first entries, one per action this agent actually has (the
                # last size of its logits), so the shapes match.
                mask = mask[..., : logits.shape[-1]]
                masked_logits.append(logits * mask + (1 - mask) * -1e8)
            action_logits = masked_logits

        dist = MultiCategorical(
            [Categorical(logits=logits) for logits in action_logits]
        )
        return dist

    def act(self, inputs, actor_hiddens, action_mask=None):
        inputs = [i.unsqueeze(0) for i in inputs]
        actor_logits, actor_hiddens = self.actor(inputs, actor_hiddens)
        actor_logits = [logits.squeeze(0) for logits in actor_logits]
        dist = self.get_dist(actor_logits, action_mask)
        actions = dist.sample()
        return torch.stack(actions, dim=0), actor_hiddens

    def get_value(self, inputs, critic_hiddens, target=False, states=None):
        """
        Return every agent's value estimate and the critics' new hidden states.

        Heist change 10.1: a critic that reads the state gets its own agent's
        input joined with the true state, not every agent's input joined. IA2C
        ignores states.

        Parameters:
            inputs: One tensor per agent.
            critic_hiddens: The critics' hidden states, or None.
            target: Use the target critics.
            states: The true state at every step, (steps, envs, state_dim), or
                None. Required when the critic reads the state.
        """
        if self.critic_reads_state:
            # raise if states is None
            if states is None:
                raise ValueError(
                    "The critic reads the true state, but no state was given."
                )
            # replace inputs with one tensor per agent, each joined with states
            inputs = [
                torch.cat([inputs[i], states], dim=-1) for i in range(self.n_agents)
            ]
        elif self.centralised_critic:
            inputs = self.n_agents * [torch.cat(inputs, dim=-1)]

        if target:
            values, critic_hiddens = self.target_critic(inputs, critic_hiddens)
        else:
            values, critic_hiddens = self.critic(inputs, critic_hiddens)
        return torch.cat(values, dim=-1), critic_hiddens

    def evaluate_actions(
        self,
        inputs,
        action,
        critic_hiddens,
        actor_hiddens,
        action_mask=None,
        states=None,
    ):
        """
        Return the values, the actions' log probabilities, the entropy and both
        sets of hidden states, for the update.

        Heist change 10.1: the critics read the agents' own inputs, plus the
        true state when one is given. The codebase's `state` argument (passed
        to the critic in place of the inputs) was never used, so it became
        `states`.
        """
        value, critic_hiddens = self.get_value(inputs, critic_hiddens, states=states)
        actor_features, actor_hiddens = self.actor(inputs, actor_hiddens)
        dist = self.get_dist(actor_features, action_mask)
        action_log_probs = torch.cat(dist.log_probs(action), dim=-1)
        dist_entropy = torch.stack(dist.entropy(), dim=-1).sum(dim=-1)

        return (value, action_log_probs, dist_entropy, critic_hiddens, actor_hiddens)

    def optimiser_step(self, loss):
        """
        Take one optimiser step on the loss and return two numbers for the log
        (change 10.12): the size of the gradient before clipping, and the size
        of the change the step made to the parameters. Training is unchanged:
        the gradient is clipped only when grad_clip is set.
        """
        params = [p for group in self.optimizer.param_groups for p in group["params"]]
        before = [p.detach().clone() for p in params]

        self.optimizer.zero_grad()
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(
            self.parameters(), self.grad_clip if self.grad_clip else float("inf")
        )
        self.optimizer.step()

        # Summed in float64: the changes are tiny next to the parameters, and a
        # float32 sum over every parameter loses digits.
        update_norm = torch.sqrt(
            sum(((p.detach() - b).double() ** 2).sum() for p, b in zip(params, before))
        )
        return grad_norm.item(), update_norm.item()

    def soft_update(self, t):
        source, target = self.critic, self.target_critic
        for target_param, source_param in zip(target.parameters(), source.parameters()):
            target_param.data.copy_((1 - t) * target_param.data + t * source_param.data)

    def update_target(self):
        """
        Heist change 10.13: count this update and refresh the target critics
        on the update schedule, not the environment-step schedule.

        target_update_interval_or_tau above 1 is a number of updates: the
        targets are copied from the critics (soft_update(1.0)) once every that
        many updates, whatever the rollouts' lengths and the number of parallel
        environments. Below 1 it is tau: the targets move that share of the way
        toward the critics on every update. Exactly 1 does nothing, as before.

        Call it once at the end of each update, after the optimiser step. A
        PPO update counts once, however many epochs it runs.
        """
        self.updates += 1

        if (
            self.target_update_interval_or_tau > 1.0
            and (self.updates - self.last_target_update)
            >= self.target_update_interval_or_tau
        ):
            self.soft_update(1.0)
            self.last_target_update = self.updates

        elif self.target_update_interval_or_tau < 1.0:
            self.soft_update(self.target_update_interval_or_tau)

    def update(self, batch, step):
        """
        Take one A2C update on a rollout and return its metrics for the log.

        Heist changes: the critics read batch.states, the true state at every
        step, (steps + 1, envs, state_dim) like batch.obss, or None (10.1);
        padded steps after an episode's end count as done (10.11); the log
        gains grad_norm and update_norm (10.12); the target critics refresh by
        update count (10.13).
        """
        states = batch.states

        with torch.no_grad():
            next_value, _ = self.get_value(
                self.split_obs(batch.obss),
                critic_hiddens=None,
                target=True,
                states=states,
            )

        if self.standardise_returns:
            next_value = next_value * torch.sqrt(self.ret_ms.var) + self.ret_ms.mean

        # Change 10.11: padded steps after an episode's end count as done.
        ended = dones_after_end(batch.dones)
        batch_done = ended.float().unsqueeze(-1).repeat(1, 1, self.n_agents)
        returns = compute_nstep_returns(
            batch.rewards, batch_done, next_value, self.n_steps, self.gamma
        )
        if self.standardise_returns:
            self.ret_ms.update(returns)
            returns = (returns - self.ret_ms.mean) / torch.sqrt(self.ret_ms.var)

        values, action_log_probs, entropy, _, _ = self.evaluate_actions(
            self.split_obs(batch.obss[:-1]),
            self.split_act(batch.actions),
            critic_hiddens=None,
            actor_hiddens=None,
            action_mask=rearrange(batch.action_masks[:-1], "E B N A -> N E B A")
            if batch.action_masks is not None
            else None,
            states=states[:-1] if states is not None else None,
        )

        advantage = returns - values

        actor_loss = (
            -(action_log_probs * advantage.detach()).sum(dim=-1)
            - self.entropy_coef * entropy
        )
        actor_loss = (actor_loss * batch.filled).sum() / batch.filled.sum()
        value_loss = (returns - values).pow(2).sum(dim=-1)
        value_loss = (value_loss * batch.filled).sum() / batch.filled.sum()

        loss = actor_loss + self.value_loss_coef * value_loss
        grad_norm, update_norm = self.optimiser_step(loss)

        # Heist change 10.13: update the target critics on the update schedule,
        # not the environment-step schedule. See self.update_target().
        # Similar to QNetwork.update_target
        self.update_target()

        return {
            "loss": loss.item(),
            "actor_loss": actor_loss.item(),
            "value_loss": value_loss.item(),
            "entropy": ((entropy * batch.filled).sum() / batch.filled.sum()).item(),
            "grad_norm": grad_norm,
            "update_norm": update_norm,
        }


class PPONetwork(A2CNetwork):
    """
    A2CNetwork with the PPO update, for IPPO and MAPPO. It carries every Heist
    change in A2CNetwork, so MAPPO's critic reads the same input as MAA2C's.
    """

    def __init__(
        self,
        obs_space,
        action_space,
        cfg,
        actor,
        critic,
        device,
        state_space=None,
    ):
        """
        Build the network as A2CNetwork does, passing on the true state's
        space (change 10.1), and read the PPO settings.
        """
        super(PPONetwork, self).__init__(
            obs_space, action_space, cfg, actor, critic, device, state_space
        )
        self.num_epochs = cfg.num_epochs
        self.ppo_clip = cfg.ppo_clip

    def update(self, batch, step):
        """
        Take one PPO update (num_epochs epochs) on a rollout and return the
        metrics averaged over the epochs.

        Heist changes: the same as A2CNetwork.update (10.1, 10.11, 10.12,
        10.13). The target critics refresh once per update, after the last
        epoch.
        """
        states = batch.states

        # compute returns
        with torch.no_grad():
            next_value, _ = self.get_value(
                self.split_obs(batch.obss),
                critic_hiddens=None,
                target=True,
                states=states,
            )

        if self.standardise_returns:
            next_value = next_value * torch.sqrt(self.ret_ms.var) + self.ret_ms.mean

        # Change 10.11: padded steps after an episode's end count as done.
        ended = dones_after_end(batch.dones)
        batch_done = ended.float().unsqueeze(-1).repeat(1, 1, self.n_agents)
        returns = compute_nstep_returns(
            batch.rewards, batch_done, next_value, self.n_steps, self.gamma
        ).detach()
        if self.standardise_returns:
            self.ret_ms.update(returns)
            returns = (returns - self.ret_ms.mean) / torch.sqrt(self.ret_ms.var)

        # compute old policy log probs
        with torch.no_grad():
            actor_features, _ = self.actor(self.split_obs(batch.obss[:-1]), None)
            dist = self.get_dist(
                actor_features,
                action_mask=rearrange(batch.action_masks[:-1], "E B N A -> N E B A")
                if batch.action_masks is not None
                else None,
            )
            old_action_log_probs = torch.cat(
                dist.log_probs(self.split_act(batch.actions)), dim=-1
            ).detach()

        metrics = defaultdict(list)
        for _ in range(self.num_epochs):
            # sample from current policy
            values, action_log_probs, entropy, _, _ = self.evaluate_actions(
                self.split_obs(batch.obss[:-1]),
                self.split_act(batch.actions),
                critic_hiddens=None,
                actor_hiddens=None,
                action_mask=rearrange(batch.action_masks[:-1], "E B N A -> N E B A")
                if batch.action_masks is not None
                else None,
                states=states[:-1] if states is not None else None,
            )

            # compute advantage and value loss
            advantage = returns - values
            value_loss = advantage.pow(2).sum(dim=-1)

            # compute policy loss
            ratio = torch.exp(action_log_probs - old_action_log_probs)
            surr1 = ratio * advantage.detach()
            surr2 = (
                torch.clamp(ratio, 1.0 - self.ppo_clip, 1.0 + self.ppo_clip)
                * advantage.detach()
            )
            actor_loss = (
                -torch.min(surr1, surr2).sum(dim=-1) - self.entropy_coef * entropy
            )

            # apply masks and compute total loss per epoch
            actor_loss = (actor_loss * batch.filled).sum() / batch.filled.sum()
            value_loss = (value_loss * batch.filled).sum() / batch.filled.sum()
            loss = actor_loss + self.value_loss_coef * value_loss

            # optimisation step
            grad_norm, update_norm = self.optimiser_step(loss)

            metrics["grad_norm"].append(grad_norm)
            metrics["update_norm"].append(update_norm)
            metrics["loss"].append(loss.item())
            metrics["actor_loss"].append(actor_loss.item())
            metrics["value_loss"].append(value_loss.item())
            metrics["entropy"].append(
                ((entropy * batch.filled).sum() / batch.filled.sum()).item()
            )

        # Heist change 10.13: update the target critics on the update schedule,
        # not the environment-step schedule. See self.update_target().
        # Similar to QNetwork.update_target
        self.update_target()

        return {key: sum(values) / len(values) for key, values in metrics.items()}
