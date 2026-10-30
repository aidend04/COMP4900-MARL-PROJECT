from heist_env.agents import GROUND_AGENTS, Agent


def test_agent_order():
    """
    Test that the agents are listed thief, hacker, communicator (0, 1, 2), the
    order of the observation tuple, reward list and action list.
    """
    assert {a.name: a.value for a in Agent} == {
        "THIEF": 0,
        "HACKER": 1,
        "COMMUNICATOR": 2,
    }


def test_ground_agents_are_the_thief_and_the_hacker():
    """
    Test that the ground agents are exactly the thief and the hacker, and not
    the communicator.
    """
    assert GROUND_AGENTS == {Agent.THIEF, Agent.HACKER}
    assert Agent.COMMUNICATOR not in GROUND_AGENTS
