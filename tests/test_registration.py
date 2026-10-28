import gymnasium as gym

import heist_env  # noqa: F401


def test_heist_v0_is_registered():
    assert "Heist-v0" in gym.registry
