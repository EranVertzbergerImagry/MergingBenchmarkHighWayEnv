"""FT-3, FT-4, FT-5, FT-10: reference-model behaviour and evaluation results."""
import math

import numpy as np
import pytest

import helpers as H


@pytest.mark.parametrize("spawn", H.POLICY_TRACE_SEEDS)
def test_golden_policy_traces(impl, ref_config, ref_checkpoint, spawn):
    golden = H.load_npz("policy_traces.npz")
    env = impl.make_env(H.env_config_for(ref_config, spawn))
    agent = impl.build_agent(ref_config["agent"], env)
    impl.load_checkpoint(agent, ref_checkpoint)
    agent.eval()
    for seed in H.POLICY_TRACE_SEEDS[spawn]:
        qs = []
        trace = impl.run_episode(env, H.q_recording_policy(impl, agent, qs), seed, trace=True)
        trace["q"] = np.stack(qs)
        H.assert_trace_equal(golden, f"{spawn}/{seed}", trace)
    env.close()


def assert_eval_equal(golden, rows, summary):
    assert summary == golden["summary"]
    assert len(rows) == len(golden["rows"])
    for got, want in zip(rows, golden["rows"]):
        assert {k: v for k, v in got.items() if k != "reward"} == {k: v for k, v in want.items() if k != "reward"}
        assert got["reward"] == pytest.approx(want["reward"], abs=1e-9)


def test_evaluation_regression(impl, ref_agent, ref_config, tmp_path):
    agent, _ = ref_agent
    rows, summary = impl.evaluate(ref_config["env"], agent, H.EVAL_EPISODES, H.EVAL_SEED_BASE, tmp_path)
    assert_eval_equal(H.load_json("evaluation_200.json"), rows, summary)
    assert summary["crashed_pct"] <= 12 and summary["arrived_pct"] >= 55


def test_random_policy_regression(impl, ref_config, tmp_path):
    rows, summary = impl.evaluate_random(ref_config["env"], H.RANDOM_EPISODES, H.RANDOM_SEED_BASE, tmp_path)
    assert_eval_equal(H.load_json("random_100.json"), rows, summary)


def two_sample_consistent(k1, n1, k2, n2, z=1.96):
    """True when two proportions are statistically compatible at ~95 %."""
    p = (k1 + k2) / (n1 + n2)
    se = math.sqrt(p * (1 - p) * (1 / n1 + 1 / n2))
    return abs(k1 / n1 - k2 / n2) <= z * se


@pytest.mark.slow
def test_full_evaluation_matches_published_results(impl, ref_agent, ref_config, tmp_path):
    """FT-10: 1000 seeded episodes vs the published 1000-episode evaluation (7 % crash, 63 % arrive)."""
    agent, _ = ref_agent
    rows, _ = impl.evaluate(ref_config["env"], agent, 1000, 30_000, tmp_path)
    crashed = sum(r["crashed"] and not r["arrived"] for r in rows)
    arrived = sum(r["arrived"] for r in rows)
    assert two_sample_consistent(crashed, 1000, 70, 1000), f"crash {crashed / 10:.1f}% vs 7%"
    assert two_sample_consistent(arrived, 1000, 630, 1000), f"arrive {arrived / 10:.1f}% vs 63%"
