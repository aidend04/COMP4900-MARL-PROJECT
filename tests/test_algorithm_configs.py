"""
Tests that the IA2C and MAA2C configs match outside the critic (card "Match
the baseline config", review item 5.2), so the comparison between them is
fair: the same actors, hyperparameters, environment and training budget, with
only the critic's input changed.

Any value tuned later (card 5.4) has to go into both files, or these tests
fail.

The MAPPO config, the first backup (see Learning approach in CLAUDE.md), takes
MAA2C's place if the backup gate triggers, so it must match MAA2C outside the
algorithm itself: the same actors, critic, hyperparameters and budget, with
only the network class changed and PPO's own two settings (epochs and clip)
added. Our file sets every option the codebase's mappo.yaml sets, with our
values, so no MAPPO setting comes from the codebase by default.

The IPPO config completes the two-by-two comparison (A2C or PPO, with an
independent or a centralised critic). It must differ from MAPPO only in the
critic, as IA2C does from MAA2C, and from IA2C only in the algorithm, as MAPPO
does from MAA2C.

The tests need hydra and the codebase (marlbase) installed. They are skipped
where those are missing, so the rest of the suite runs without them.
"""

import difflib
from pathlib import Path

import pytest
from omegaconf import OmegaConf

marlbase = pytest.importorskip("marlbase")

REPO = Path(__file__).resolve().parents[1]
OUR_CONFIGS = REPO / "configs"
CODEBASE_CONFIGS = Path(marlbase.__file__).resolve().parent / "configs"
ALGORITHMS = OUR_CONFIGS / "algorithm"

# The one setting that should differ, and its value in each config.
CRITIC_KEY = "algorithm.model.critic.centralised"

# The setting MAPPO changes from MAA2C, and the PPO-only settings it adds.
NETWORK_KEY = "algorithm.model._target_"
PPO_KEYS = {"algorithm.num_epochs", "algorithm.ppo_clip"}


def compose(algorithm):
    """
    Return the config that run.py builds for `--config-dir configs +env=heist
    +algorithm=<algorithm>`, or skip if hydra is not installed.
    """
    hydra = pytest.importorskip("hydra")
    with hydra.initialize_config_dir(
        config_dir=str(CODEBASE_CONFIGS), version_base="1.3"
    ):
        return hydra.compose(
            "default",
            overrides=[
                f"hydra.searchpath=[file://{OUR_CONFIGS.as_posix()}]",
                "+env=heist",
                f"+algorithm={algorithm}",
            ],
        )


def flatten(node, prefix=""):
    """
    Return a composed config as a flat dict from dotted key to value, with
    lists kept whole, so two configs can be compared key by key.
    """
    flat = {}
    for key, value in node.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            flat.update(flatten(value, f"{name}."))
        else:
            flat[name] = value
    return flat


def flat_config(algorithm):
    """
    Return the whole composed run config for an algorithm, flattened, without
    the run's name (which only labels the output folder).
    """
    config = OmegaConf.to_container(compose(algorithm), resolve=False)
    flat = flatten(config)
    del flat["algorithm.name"]
    return flat


def changed_lines(first, second):
    """
    Return the lines of two text files that a diff marks as removed or added,
    stripped of their leading spaces.
    """
    diff = difflib.unified_diff(
        first.read_text(encoding="utf-8").splitlines(),
        second.read_text(encoding="utf-8").splitlines(),
        lineterm="",
        n=0,
    )
    return sorted(
        line[1:].strip()
        for line in diff
        if line[:1] in "+-" and not line.startswith(("+++", "---"))
    )


def test_the_composed_configs_differ_only_in_the_critic():
    """
    Test the card's done-when on the config run.py actually uses: with the
    run's name set aside, the composed IA2C and MAA2C configs (environment,
    actor, critic layers, hyperparameters, budget) differ in one key, whether
    the critic is centralised.
    """
    ia2c = flat_config("heist_ia2c")
    maa2c = flat_config("heist_maa2c")

    assert ia2c.keys() == maa2c.keys()
    differing = {key for key in ia2c if ia2c[key] != maa2c[key]}
    assert differing == {CRITIC_KEY}
    assert ia2c[CRITIC_KEY] is False
    assert maa2c[CRITIC_KEY] is True


def test_a_diff_of_the_config_files_shows_only_the_critic_line():
    """
    Test the card's done-when on the files themselves: a diff of
    heist_ia2c.yaml and heist_maa2c.yaml changes only the codebase base each
    one starts from, the run's name and the critic's centralised line.
    """
    changed = changed_lines(
        ALGORITHMS / "heist_ia2c.yaml", ALGORITHMS / "heist_maa2c.yaml"
    )

    assert changed == sorted(
        [
            "- ia2c",
            "- maa2c",
            'name: "heist_ia2c"',
            'name: "heist_maa2c"',
            "centralised: False",
            "centralised: True",
        ]
    )


def test_the_codebase_bases_differ_only_in_the_critic():
    """
    Test that the codebase's own ia2c.yaml and maa2c.yaml, which our configs
    start from, also differ only in the name and the critic, so a value only
    the base sets can't make the runs differ.
    """
    changed = changed_lines(
        CODEBASE_CONFIGS / "algorithm" / "ia2c.yaml",
        CODEBASE_CONFIGS / "algorithm" / "maa2c.yaml",
    )

    assert changed == sorted(
        [
            'name: "ia2c"',
            'name: "maa2c"',
            "centralised: False",
            "centralised: True",
        ]
    )


def test_the_composed_mappo_config_differs_from_maa2c_only_in_the_algorithm():
    """
    Test that, with the run's name set aside, the composed MAPPO config matches
    MAA2C's everywhere except the network class, and adds only PPO's epochs and
    clip, at the codebase's values, so MAPPO can take MAA2C's place in the runs
    without changing anything else.
    """
    maa2c = flat_config("heist_maa2c")
    mappo = flat_config("heist_mappo")

    assert mappo.keys() - maa2c.keys() == PPO_KEYS
    assert maa2c.keys() - mappo.keys() == set()
    differing = {key for key in maa2c if maa2c[key] != mappo[key]}
    assert differing == {NETWORK_KEY}
    assert maa2c[NETWORK_KEY] == "ac.model.A2CNetwork"
    assert mappo[NETWORK_KEY] == "ac.model.PPONetwork"
    assert mappo["algorithm.num_epochs"] == 4
    assert mappo["algorithm.ppo_clip"] == 0.2


def test_a_diff_of_the_maa2c_and_mappo_files_shows_only_the_ppo_lines():
    """
    Test that heist_mappo.yaml is heist_maa2c.yaml with three lines changed
    (the codebase base it starts from, the run's name and the network class)
    and PPO's two settings added.
    """
    changed = changed_lines(
        ALGORITHMS / "heist_maa2c.yaml", ALGORITHMS / "heist_mappo.yaml"
    )

    assert changed == sorted(
        [
            "- maa2c",
            "- mappo",
            'name: "heist_maa2c"',
            'name: "heist_mappo"',
            "_target_: ac.model.A2CNetwork",
            "_target_: ac.model.PPONetwork",
            "",
            "num_epochs: 4",
            "ppo_clip: 0.2",
        ]
    )


def test_our_mappo_file_sets_every_option_of_the_codebase_mappo():
    """
    Test that heist_mappo.yaml, read on its own, sets every option the
    codebase's mappo.yaml sets, so each MAPPO value is ours and none falls
    back to the codebase's default.
    """
    ours = flatten(
        OmegaConf.to_container(OmegaConf.load(ALGORITHMS / "heist_mappo.yaml"))
    )
    codebase = flatten(
        OmegaConf.to_container(
            OmegaConf.load(CODEBASE_CONFIGS / "algorithm" / "mappo.yaml")
        )
    )

    assert codebase.keys() - ours.keys() == set()


@pytest.mark.parametrize(
    "algorithm", ["heist_ia2c", "heist_maa2c", "heist_ippo", "heist_mappo"]
)
def test_each_config_trains_with_our_settings(algorithm):
    """
    Test that each run picks up our values and not the codebase base's (GRUs
    on, no parameter sharing, gamma 0.999, and the training-run defaults: 30M
    steps with a checkpoint and a video every 3M), so the match above isn't two
    configs that both fell back to the same codebase defaults by mistake. The
    codebase's own defaults are 100,000 steps and no checkpoints or videos.
    """
    cfg = compose(algorithm).algorithm

    assert cfg.name == algorithm
    assert cfg.gamma == 0.999
    assert cfg.total_steps == 30_000_000
    assert cfg.save_interval == 3_000_000
    assert cfg.video_interval == 3_000_000
    for part in (cfg.model.actor, cfg.model.critic):
        assert part.use_rnn is True
        assert part.parameter_sharing is False


@pytest.mark.parametrize(
    "algorithm",
    [
        "heist_ia2c",
        "heist_maa2c",
        "heist_maa2c_memoryless",
        "heist_ippo",
        "heist_mappo",
    ],
)
def test_each_config_starts_from_the_learning_rate_and_clip_that_won(algorithm):
    """
    Test that a run with no overrides trains with learning rate 1e-4 and
    gradient clipping at 0.5, the values every winning run used, and not the
    codebase's 3e-4 and no clipping. The memoryless ablation gets them from
    heist_maa2c.yaml, which it starts from.
    """
    cfg = compose(algorithm).algorithm

    assert cfg.lr == 1e-4
    assert cfg.grad_clip == 0.5
    assert isinstance(cfg.grad_clip, float)


# --- IPPO ---------------------------------------------------------------------


def test_the_composed_ippo_config_differs_from_mappo_only_in_the_critic():
    """
    Test that, with the run's name set aside, the composed IPPO and MAPPO
    configs differ in one key, whether the critic is centralised, as IA2C and
    MAA2C do. So an IPPO and MAPPO comparison changes only what the critic
    sees.
    """
    ippo = flat_config("heist_ippo")
    mappo = flat_config("heist_mappo")

    assert ippo.keys() == mappo.keys()
    differing = {key for key in ippo if ippo[key] != mappo[key]}
    assert differing == {CRITIC_KEY}
    assert ippo[CRITIC_KEY] is False
    assert mappo[CRITIC_KEY] is True


def test_a_diff_of_the_ippo_and_mappo_files_shows_only_the_critic_line():
    """
    Test that heist_ippo.yaml is heist_mappo.yaml with three lines changed:
    the codebase base it starts from, the run's name and the critic's
    centralised line.
    """
    changed = changed_lines(
        ALGORITHMS / "heist_ippo.yaml", ALGORITHMS / "heist_mappo.yaml"
    )

    assert changed == sorted(
        [
            "- ippo",
            "- mappo",
            'name: "heist_ippo"',
            'name: "heist_mappo"',
            "centralised: False",
            "centralised: True",
        ]
    )


def test_the_composed_ippo_config_differs_from_ia2c_only_in_the_algorithm():
    """
    Test that, with the run's name set aside, the composed IPPO config matches
    IA2C's everywhere except the network class, and adds only PPO's epochs and
    clip, as MAPPO does from MAA2C. So an IA2C and IPPO comparison changes
    only the update.
    """
    ia2c = flat_config("heist_ia2c")
    ippo = flat_config("heist_ippo")

    assert ippo.keys() - ia2c.keys() == PPO_KEYS
    assert ia2c.keys() - ippo.keys() == set()
    differing = {key for key in ia2c if ia2c[key] != ippo[key]}
    assert differing == {NETWORK_KEY}
    assert ia2c[NETWORK_KEY] == "ac.model.A2CNetwork"
    assert ippo[NETWORK_KEY] == "ac.model.PPONetwork"
    assert ippo["algorithm.num_epochs"] == 4
    assert ippo["algorithm.ppo_clip"] == 0.2


def test_a_diff_of_the_ia2c_and_ippo_files_shows_only_the_ppo_lines():
    """
    Test that heist_ippo.yaml is heist_ia2c.yaml with three lines changed
    (the codebase base, the run's name and the network class) and PPO's two
    settings added.
    """
    changed = changed_lines(
        ALGORITHMS / "heist_ia2c.yaml", ALGORITHMS / "heist_ippo.yaml"
    )

    assert changed == sorted(
        [
            "- ia2c",
            "- ippo",
            'name: "heist_ia2c"',
            'name: "heist_ippo"',
            "_target_: ac.model.A2CNetwork",
            "_target_: ac.model.PPONetwork",
            "",
            "num_epochs: 4",
            "ppo_clip: 0.2",
        ]
    )


def test_the_codebase_ippo_and_mappo_bases_differ_only_in_the_critic():
    """
    Test that the codebase's own ippo.yaml and mappo.yaml, which our configs
    start from, differ only in the name and the critic, so a value only the
    base sets can't make the runs differ. (They also differ in one trailing
    comment on the use_rnn lines, which changes no value.)
    """
    ippo = flatten(
        OmegaConf.to_container(
            OmegaConf.load(CODEBASE_CONFIGS / "algorithm" / "ippo.yaml")
        )
    )
    mappo = flatten(
        OmegaConf.to_container(
            OmegaConf.load(CODEBASE_CONFIGS / "algorithm" / "mappo.yaml")
        )
    )

    assert ippo.keys() == mappo.keys()
    differing = {key for key in ippo if ippo[key] != mappo[key]}
    assert differing == {"algorithm.name", CRITIC_KEY}


def test_our_ippo_file_sets_every_option_of_the_codebase_ippo():
    """
    Test that heist_ippo.yaml, read on its own, sets every option the
    codebase's ippo.yaml sets, so each IPPO value is ours and none falls back
    to the codebase's default (no GRU, 10 environments, n_steps 5, gamma 0.99,
    the CPU).
    """
    ours = flatten(
        OmegaConf.to_container(OmegaConf.load(ALGORITHMS / "heist_ippo.yaml"))
    )
    codebase = flatten(
        OmegaConf.to_container(
            OmegaConf.load(CODEBASE_CONFIGS / "algorithm" / "ippo.yaml")
        )
    )

    assert codebase.keys() - ours.keys() == set()


def test_ippo_trains_on_the_gpu_with_48_environments():
    """
    Test the two values the codebase's ippo.yaml would otherwise set for the
    whole run: IPPO uses the same 48 parallel environments and the same device
    as the other three algorithms.
    """
    ippo = compose("heist_ippo")
    mappo = compose("heist_mappo")

    assert ippo.env.parallel_envs == mappo.env.parallel_envs == 48
    assert ippo.algorithm.model.device == mappo.algorithm.model.device == "cuda"
