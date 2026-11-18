"""
Tests that the IA2C and MAA2C configs match outside the critic (card "Match
the baseline config", review item 5.2), so the comparison between them is
fair: the same actors, hyperparameters, environment and training budget, with
only the critic's input changed.

Any value tuned later (card 5.4) has to go into both files, or these tests
fail.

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


@pytest.mark.parametrize("algorithm", ["heist_ia2c", "heist_maa2c"])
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
