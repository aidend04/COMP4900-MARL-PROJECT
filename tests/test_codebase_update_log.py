"""
Tests for the two numbers each update adds to the log (change 10.12):
grad_norm, the size of the gradient before clipping, and update_norm, the size
of the change the optimiser step made to the parameters. They are there to
show whether one update moved the networks far more than the ones before it.
Training itself must not change.

The tests need torch, hydra and the codebase (marlbase) installed. They are
skipped where those are missing, so the rest of the suite runs without them.
"""

import copy
import math

import pytest
from test_codebase_critic import build, build_ppo, random_batch

torch = pytest.importorskip("torch")
wrappers = pytest.importorskip("marlbase.utils.wrappers")


@pytest.fixture
def heist_spaces(make_env):
    """
    Fixture for the Heist observation and action spaces as the codebase's
    training loop sees them: one flat vector per agent.
    """
    env = wrappers.FlattenObservation(make_env())
    return env.observation_space, env.action_space


def trained_parameters(network):
    """
    Return the parameters the optimiser trains, as one flat tensor.
    """
    params = [p for group in network.optimizer.param_groups for p in group["params"]]
    return torch.cat([p.detach().flatten() for p in params])


def gradient_norm(network):
    """
    Return the size of the gradient the last backward pass left on the
    network: the square root of the sum of every gradient entry squared.
    """
    grads = [p.grad for p in network.parameters() if p.grad is not None]
    return math.sqrt(sum((g**2).sum().item() for g in grads))


@pytest.mark.parametrize("algorithm", ["heist_ia2c", "heist_maa2c"])
def test_an_a2c_update_reports_both_sizes(heist_spaces, algorithm):
    """
    Test that an IA2C or MAA2C update returns grad_norm and update_norm, and
    that update_norm is the distance the optimiser step moved the parameters.
    A single update never refreshes the target critics (the first refresh
    comes after update 200, change 10.13), and a refresh is a copy, not part
    of the optimiser step, so update_norm covers the optimiser step only.
    """
    network = build(heist_spaces, algorithm)
    before = trained_parameters(network)

    metrics = network.update(random_batch(), step=1)

    moved = (trained_parameters(network) - before).double().norm().item()
    assert metrics["grad_norm"] > 0.0
    assert metrics["update_norm"] == pytest.approx(moved, rel=1e-4)
    assert moved > 0.0


def test_a_ppo_update_reports_both_sizes(heist_spaces):
    """
    Test the same keys for the MAPPO backup, whose update takes several
    optimiser steps and reports their mean.
    """
    network = build_ppo(heist_spaces)

    metrics = network.update(random_batch(), step=0)

    assert metrics["grad_norm"] > 0.0
    assert metrics["update_norm"] > 0.0


def test_grad_norm_is_the_size_before_clipping(heist_spaces):
    """
    Test that with a clip far below the gradient's size, grad_norm still
    reports the full size, while the gradient left on the network is clipped.
    """
    network = build(heist_spaces, "heist_maa2c")
    network.grad_clip = 1e-3

    metrics = network.update(random_batch(), step=0)

    assert metrics["grad_norm"] > 1e-3
    assert gradient_norm(network) == pytest.approx(1e-3, rel=1e-3)


def test_no_clip_leaves_the_gradient_whole(heist_spaces):
    """
    Test that with grad_clip off (the configs' default) the gradient is not
    scaled: what is left on the network has the size grad_norm reports.
    """
    network = build(heist_spaces, "heist_maa2c")
    network.grad_clip = False

    metrics = network.update(random_batch(), step=0)

    assert gradient_norm(network) == pytest.approx(metrics["grad_norm"], rel=1e-4)


def test_logging_does_not_change_the_update(heist_spaces):
    """
    Test that an update through optimiser_step gives the same parameters as
    the codebase's original four lines (zero_grad, backward, clip, step).
    """
    network = build(heist_spaces, "heist_maa2c")
    network.grad_clip = 0.5
    original = copy.deepcopy(network)

    def original_step(loss):
        original.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(original.parameters(), original.grad_clip)
        original.optimizer.step()
        return 0.0, 0.0

    original.optimiser_step = original_step
    batch = random_batch()

    network.update(batch, step=0)
    original.update(batch, step=0)

    assert torch.equal(trained_parameters(network), trained_parameters(original))
