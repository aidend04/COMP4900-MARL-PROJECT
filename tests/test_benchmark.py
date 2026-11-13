"""
Tests for heist_env/benchmark.py and the card's "done when": 1,000
random-policy episodes run with no crash (card "Environment tests and speed
check").

The 1,000-episode runs take about 40 s together. They are marked slow, so
`python -m pytest -m "not slow"` skips them; the default run keeps them.
"""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pytest

from heist_env.actions import CommunicatorAction as C
from heist_env.actions import HackerAction as H
from heist_env.actions import ThiefAction as T
from heist_env.agents import Agent
from heist_env.benchmark import (
    POLICIES,
    BenchmarkResult,
    format_report,
    load_env_kwargs,
    main,
    random_actions,
    run_episodes,
    run_policy,
    split_episodes,
    worker_seeds,
)

# The card's episode count.
EPISODES = 1000

# Draws for the distribution tests.
DRAWS = 3000

OUTCOMES = {"win", "caught", "timeout", "early_exit"}


def masks_with(thief=(), hacker=(), communicator=()):
    """
    Return three action masks with only the given action IDs valid.

    Parameters:
        thief: The thief's valid action IDs.
        hacker: The hacker's valid action IDs.
        communicator: The communicator's valid action IDs.
    """
    masks = [np.zeros(len(T), bool), np.zeros(len(H), bool), np.zeros(len(C), bool)]
    for mask, valid in zip(masks, (thief, hacker, communicator)):
        mask[list(valid)] = True
    return masks


def all_valid():
    """
    Return three masks with every action valid.
    """
    return masks_with(range(len(T)), range(len(H)), range(len(C)))


def draw(masks, early_exit, carrying, seed=0, n=DRAWS):
    """
    Return n draws of random_actions on the same masks, one row per draw.

    Parameters:
        masks: The masks to pass.
        early_exit: Passed on to random_actions.
        carrying: Passed on to random_actions.
        seed: The generator's seed.
        n: How many draws.
    """
    rng = np.random.default_rng(seed)
    return [
        random_actions(masks, rng, early_exit=early_exit, carrying=carrying)
        for _ in range(n)
    ]


# random_actions.


def test_one_python_int_per_agent_in_agent_order():
    """
    Test that random_actions returns three Python ints, each a valid ID for
    that agent (the thief's 10, the hacker's 12, the communicator's 10).
    """
    actions = random_actions(
        all_valid(), np.random.default_rng(0), early_exit=True, carrying=False
    )

    assert len(actions) == 3
    assert all(type(action) is int for action in actions)
    assert 0 <= actions[Agent.THIEF] < len(T)
    assert 0 <= actions[Agent.HACKER] < len(H)
    assert 0 <= actions[Agent.COMMUNICATOR] < len(C)


def test_only_valid_actions_are_picked():
    """
    Test that every pick is valid under its agent's mask.
    """
    masks = masks_with(
        thief=(T.UP, T.STAY, T.STEAL),
        hacker=(H.HACK, H.RELEASE),
        communicator=(C.SILENT, C.GO_ALARM_HACKER),
    )

    for actions in draw(masks, early_exit=True, carrying=False):
        for mask, action in zip(masks, actions):
            assert mask[action]


def test_a_single_valid_action_is_always_picked():
    """
    Test that an agent with one valid action (an exited agent: STAY only)
    always gets it.
    """
    masks = masks_with(thief=(T.STAY,), hacker=(H.STAY,), communicator=(C.SILENT,))

    for actions in draw(masks, early_exit=False, carrying=True, n=50):
        assert actions == [T.STAY, H.STAY, C.SILENT]


@pytest.mark.parametrize("agent", list(Agent))
def test_every_valid_action_gets_a_fair_share(agent):
    """
    Test that the pick is uniform: over 3,000 draws with every action valid,
    each action gets at least 3/4 of its even share. A fixed seed, so it cannot
    fail by chance.

    Parameters:
        agent: The agent whose picks are counted.
    """
    counts = Counter(actions[agent] for actions in draw(all_valid(), True, False))
    n_actions = len(all_valid()[agent])

    assert set(counts) == set(range(n_actions))
    assert min(counts.values()) >= 0.75 * DRAWS / n_actions


def test_no_early_exit_drops_exit_for_both_ground_agents():
    """
    Test that with early_exit False and the painting not yet stolen, neither
    ground agent ever picks EXIT, though both masks allow it.
    """
    picks = draw(all_valid(), early_exit=False, carrying=False)

    assert all(actions[Agent.THIEF] != T.EXIT for actions in picks)
    assert all(actions[Agent.HACKER] != H.EXIT for actions in picks)


def test_no_early_exit_keeps_exit_once_the_thief_carries():
    """
    Test that with early_exit False, EXIT comes back for both ground agents
    once the thief carries the painting.
    """
    picks = draw(all_valid(), early_exit=False, carrying=True)

    assert any(actions[Agent.THIEF] == T.EXIT for actions in picks)
    assert any(actions[Agent.HACKER] == H.EXIT for actions in picks)


def test_uniform_policy_picks_exit_before_the_steal():
    """
    Test that with early_exit True, EXIT stays in play before the steal.
    """
    picks = draw(all_valid(), early_exit=True, carrying=False)

    assert any(actions[Agent.THIEF] == T.EXIT for actions in picks)
    assert any(actions[Agent.HACKER] == H.EXIT for actions in picks)


def test_no_early_exit_only_drops_exit():
    """
    Test that early_exit False drops EXIT and nothing else: every other thief
    and hacker action is still picked, and the communicator is untouched.
    """
    picks = draw(all_valid(), early_exit=False, carrying=False)

    assert {actions[Agent.THIEF] for actions in picks} == set(range(len(T))) - {T.EXIT}
    assert {actions[Agent.HACKER] for actions in picks} == set(range(len(H))) - {H.EXIT}
    assert {actions[Agent.COMMUNICATOR] for actions in picks} == set(range(len(C)))


def test_the_masks_passed_in_are_unchanged():
    """
    Test that random_actions does not write to the masks, which are the
    environment's info["action_mask"].
    """
    masks = all_valid()
    before = [mask.copy() for mask in masks]

    draw(masks, early_exit=False, carrying=False, n=10)

    for mask, old in zip(masks, before):
        np.testing.assert_array_equal(mask, old)


def test_same_seed_gives_the_same_actions():
    """
    Test that the same seed gives the same picks, and another seed does not.
    """
    assert draw(all_valid(), True, False, seed=3, n=50) == draw(
        all_valid(), True, False, seed=3, n=50
    )
    assert draw(all_valid(), True, False, seed=3, n=50) != draw(
        all_valid(), True, False, seed=4, n=50
    )


# run_episodes.


@pytest.mark.parametrize("early_exit", [True, False])
def test_run_counts_every_episode(make_env, early_exit):
    """
    Test that a short run plays every episode to its end: one outcome per
    episode, only known outcomes, at least one step per episode, and time spent
    in both step and reset.

    Parameters:
        make_env: The environment factory.
        early_exit: Which policy to run.
    """
    result = run_episodes(make_env(), 20, seed=0, early_exit=early_exit)

    assert result.episodes == 20
    assert sum(result.outcomes.values()) == 20
    assert set(result.outcomes) <= OUTCOMES
    assert result.steps >= 20
    assert result.step_seconds > 0 and result.reset_seconds > 0
    assert 0 <= result.steals <= 20


def test_run_without_early_exit_never_ends_early(make_env):
    """
    Test that the no_early_exit policy never ends an episode with an early
    exit, and the uniform one does on the same seed.

    Parameters:
        make_env: The environment factory.
    """
    no_early = run_episodes(make_env(), 50, seed=0, early_exit=False)
    uniform = run_episodes(make_env(), 50, seed=0, early_exit=True)

    assert no_early.outcomes["early_exit"] == 0
    assert uniform.outcomes["early_exit"] > 0


def test_run_steps_match_the_episode_lengths(make_env):
    """
    Test that the step count is the sum of the episodes' lengths: the same
    seed played by hand with random_actions gives the same total.

    Parameters:
        make_env: The environment factory.
    """
    result = run_episodes(make_env(), 10, seed=5, early_exit=False)

    env = make_env()
    rng = np.random.default_rng(5)
    steps = 0
    for episode in range(10):
        _, info = env.reset(seed=5) if episode == 0 else env.reset()
        terminated = False
        while not terminated:
            actions = random_actions(
                info["action_mask"],
                rng,
                early_exit=False,
                carrying=env.unwrapped.thief_carrying_painting,
            )
            _, _, terminated, _, info = env.step(actions)
            steps += 1

    assert result.steps == steps


def test_same_seed_gives_the_same_run(make_env):
    """
    Test that the same seed gives the same steps, outcomes and steals.

    Parameters:
        make_env: The environment factory.
    """
    a = run_episodes(make_env(), 20, seed=2, early_exit=False)
    b = run_episodes(make_env(), 20, seed=2, early_exit=False)

    assert (a.steps, a.outcomes, a.steals) == (b.steps, b.outcomes, b.steals)


# BenchmarkResult, the report and the config.


def test_steps_per_second():
    """
    Test the two rates: step time only, and step plus reset time.
    """
    result = BenchmarkResult(episodes=2, steps=600, step_seconds=2, reset_seconds=1)

    assert result.steps_per_second == 300
    assert result.total_steps_per_second == 200


def test_report_has_one_line_per_policy():
    """
    Test that format_report gives one line per policy, naming it and its rate.
    """
    results = {
        "uniform": BenchmarkResult(1, 10, 0.01, 0.01, Counter(early_exit=1)),
        "no_early_exit": BenchmarkResult(1, 50, 0.05, 0.01, Counter(caught=1)),
    }

    lines = format_report(results).splitlines()

    assert len(lines) == 2
    assert lines[0].startswith("uniform:") and "1,000 steps/s" in lines[0]
    assert lines[1].startswith("no_early_exit:") and "caught 1" in lines[1]


def test_policies_are_uniform_and_no_early_exit():
    """
    Test the two policies the report runs, and which one may exit early.
    """
    assert POLICIES == {"uniform": True, "no_early_exit": False}


def test_benchmark_reads_the_same_kwargs_as_the_codebase(env_kwargs):
    """
    Test that load_env_kwargs gives the same keyword arguments the tests (and
    the codebase) pass to gym.make.

    Parameters:
        env_kwargs: The config without name and time_limit.
    """
    assert load_env_kwargs() == env_kwargs


# The card's "done when": 1,000 random-policy episodes with no crash.


@pytest.mark.slow
@pytest.mark.parametrize("policy", list(POLICIES))
def test_1000_random_episodes_run_with_no_crash(make_env, policy):
    """
    Test the card's "done when": 1,000 episodes of random valid actions on
    random training maps run to their end with no crash, for each policy.
    Every step returns observations that fit the space, one equal reward per
    agent, truncated False, a true state in [0, 1], and masks with at least one
    valid action. Every episode ends by T_max with metrics in its last info.

    Parameters:
        make_env: The environment factory.
        policy: The policy's name in POLICIES.
    """
    env = make_env()
    space = env.unwrapped.observation_space
    rng = np.random.default_rng(0)
    outcomes = Counter()

    for episode in range(EPISODES):
        _, info = env.reset(seed=0) if episode == 0 else env.reset()
        t_max = env.unwrapped.T_max
        for t in range(1, t_max + 1):
            actions = random_actions(
                info["action_mask"],
                rng,
                early_exit=POLICIES[policy],
                carrying=env.unwrapped.thief_carrying_painting,
            )
            obs, rewards, terminated, truncated, info = env.step(actions)

            assert space.contains(obs)
            assert len(rewards) == 3 and len(set(rewards)) == 1
            assert truncated is False
            assert np.all((info["state"] >= 0) & (info["state"] <= 1))
            assert all(mask.any() for mask in info["action_mask"])
            if terminated:
                break
        assert terminated, f"episode {episode} ran past T_max = {t_max}"
        outcomes[info["metrics"]["outcome"]] += 1

    assert sum(outcomes.values()) == EPISODES
    assert set(outcomes) <= OUTCOMES


# Workers.


def test_split_episodes_adds_up_and_is_even():
    """
    Test that the split adds up to the total, differs by at most one between
    workers, and gives the extras to the first workers.
    """
    assert split_episodes(10, 3) == [4, 3, 3]
    assert split_episodes(182000, 12) == [15167] * 8 + [15166] * 4
    assert split_episodes(2, 4) == [1, 1, 0, 0]
    for n, workers in [(1, 1), (7, 7), (1000, 24)]:
        shares = split_episodes(n, workers)
        assert sum(shares) == n and max(shares) - min(shares) <= 1


def test_one_worker_keeps_the_seed():
    """
    Test that one worker runs on --seed itself, so a one-worker run gives the
    same steps and outcomes as before workers existed.
    """
    assert worker_seeds(7, 1) == [7]


def test_worker_seeds_are_distinct_and_repeatable():
    """
    Test that several workers get different seeds, that the same seed gives the
    same list, and that a nearby seed shares none of them.
    """
    seeds = worker_seeds(0, 12)

    assert len(set(seeds)) == 12
    assert worker_seeds(0, 12) == seeds
    assert not set(seeds) & set(worker_seeds(1, 12))


def test_merge_adds_counts_and_times():
    """
    Test that merge adds every count and time, and leaves wall_seconds at 0.
    """
    a = BenchmarkResult(2, 30, 0.5, 0.25, Counter(caught=2), 1, wall_seconds=9)
    b = BenchmarkResult(3, 40, 1.0, 0.5, Counter(caught=1, timeout=2), 0)

    merged = a.merge(b)

    assert (merged.episodes, merged.steps, merged.steals) == (5, 70, 1)
    assert (merged.step_seconds, merged.reset_seconds) == (1.5, 0.75)
    assert merged.outcomes == Counter(caught=3, timeout=2)
    assert merged.wall_seconds == 0


def test_one_worker_run_matches_run_episodes(make_env, env_kwargs):
    """
    Test that run_policy with one worker plays exactly what run_episodes plays
    on the same seed, and times the run.

    Parameters:
        make_env: The environment factory.
        env_kwargs: The keyword arguments for gym.make.
    """
    direct = run_episodes(make_env(), 15, seed=4, early_exit=False)
    policy = run_policy(env_kwargs, 15, seed=4, early_exit=False, workers=1)

    assert (policy.episodes, policy.steps, policy.outcomes, policy.steals) == (
        direct.episodes,
        direct.steps,
        direct.outcomes,
        direct.steals,
    )
    assert policy.wall_seconds > 0


def test_workers_share_out_every_episode(env_kwargs):
    """
    Test that a three-worker run (in this process, without a pool) plays every
    episode once, and repeats exactly with the same seed and workers.

    Parameters:
        env_kwargs: The keyword arguments for gym.make.
    """
    a = run_policy(env_kwargs, 10, seed=0, early_exit=False, workers=3)
    b = run_policy(env_kwargs, 10, seed=0, early_exit=False, workers=3)

    assert a.episodes == 10 and sum(a.outcomes.values()) == 10
    assert (a.steps, a.outcomes, a.steals) == (b.steps, b.outcomes, b.steals)


def test_process_pool_gives_the_same_run(env_kwargs):
    """
    Test that running the workers in real processes gives the same steps and
    outcomes as running them one after another here.

    Parameters:
        env_kwargs: The keyword arguments for gym.make.
    """
    here = run_policy(env_kwargs, 8, seed=1, early_exit=False, workers=2)
    with ProcessPoolExecutor(2) as executor:
        pooled = run_policy(
            env_kwargs, 8, seed=1, early_exit=False, workers=2, executor=executor
        )

    assert (pooled.steps, pooled.outcomes, pooled.steals) == (
        here.steps,
        here.outcomes,
        here.steals,
    )


def test_report_shows_the_wall_rate_when_timed():
    """
    Test that the report adds the wall time and overall rate when wall_seconds
    is set, and leaves them out when it is not.
    """
    timed = BenchmarkResult(1, 1000, 1, 1, Counter(caught=1), wall_seconds=0.5)

    assert "0.5 s wall, 2,000 steps/s overall" in format_report({"x": timed})
    assert "wall" not in format_report({"x": BenchmarkResult(1, 10, 1, 1)})


def test_workers_below_one_are_refused():
    """
    Test that --workers 0 stops with a usage error before running anything.
    """
    with pytest.raises(SystemExit):
        main(["--episodes", "1", "--workers", "0"])
