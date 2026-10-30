import pytest
from limits import LIMITS

from heist_env.grid_map import load_baseline_map


@pytest.fixture
def baseline():
    """
    Fixture to load the baseline map for testing.
    """
    return load_baseline_map(**LIMITS)
