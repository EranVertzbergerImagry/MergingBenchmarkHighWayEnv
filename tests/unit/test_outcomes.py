"""C1: one episode-outcome function replacing four legacy copies."""
import itertools

import pytest

pytestmark = pytest.mark.new_only


def legacy_outcome(info):
    """Verbatim logic of the legacy copies (train.py run_episodes / training_tracker.py)."""
    arrived = info.get("rewards", {}).get("arrived_reward", 0) > 0
    if not arrived:
        arrived = info.get("is_success", False)
    if arrived:
        return "arrived"
    return "crashed" if info.get("crashed", False) else "stall"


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


def test_equals_legacy_on_all_reachable_infos():
    """highway-env never sets is_success, so every info it can produce maps exactly as in legacy."""
    from src.common.outcomes import episode_outcome
    for crashed, arrived in itertools.product([False, True], [0.0, 1.0, True, False]):
        info = {"crashed": crashed, "rewards": {"arrived_reward": arrived}}
        assert episode_outcome(info) == legacy_outcome(info)


def test_destination_and_entry():
    from types import SimpleNamespace
    from src.common.outcomes import destination_of, entry_of
    vehicle = SimpleNamespace(route=[("o2", "ir2", 0), ("il0", "o0", 0)], lane_index=("o2", "ir2", 0))
    env = SimpleNamespace(unwrapped=SimpleNamespace(vehicle=vehicle))
    assert destination_of(env) == "o0" and entry_of(env) == "o2"
    assert destination_of(SimpleNamespace(unwrapped=SimpleNamespace(vehicle=SimpleNamespace(route=[])))) == "?"
