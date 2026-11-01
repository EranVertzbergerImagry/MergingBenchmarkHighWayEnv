"""Episode outcome classification and route bookkeeping."""
import pytest

@pytest.mark.parametrize("info,expected", [
    ({"crashed": False, "rewards": {"arrived_reward": 1.0}}, "arrived"),
    ({"crashed": True, "rewards": {"arrived_reward": 0.0}}, "crashed"),
    ({"crashed": False, "rewards": {"arrived_reward": 0.0}}, "stall"),
    ({"crashed": True, "rewards": {"arrived_reward": 1.0}}, "arrived"),  # arrival wins, as in legacy
    ({}, "stall"),
])
def test_episode_outcome(info, expected):
    from src.common.outcomes import episode_outcome
    assert episode_outcome(info) == expected


def test_destination_and_entry():
    from types import SimpleNamespace
    from src.common.outcomes import destination_of, entry_of
    vehicle = SimpleNamespace(route=[("o2", "ir2", 0), ("il0", "o0", 0)], lane_index=("o2", "ir2", 0))
    env = SimpleNamespace(unwrapped=SimpleNamespace(vehicle=vehicle))
    assert destination_of(env) == "o0" and entry_of(env) == "o2"
    assert destination_of(SimpleNamespace(unwrapped=SimpleNamespace(vehicle=SimpleNamespace(route=[])))) == "?"
