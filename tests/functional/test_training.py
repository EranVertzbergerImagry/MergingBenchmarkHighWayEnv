"""FT-6, FT-7: short seeded training run and checkpoint round-trip."""
import numpy as np
import pytest
import torch

import helpers as H


@pytest.fixture(scope="module")
def training_run(impl, tmp_path_factory):
    config = H.load_json("reference_config.json")
    config["agent"]["device"] = "cpu"
    return impl.train(config, tmp_path_factory.mktemp("train"), H.TRAIN_EPISODES, H.TRAIN_SEED)


def test_training_artifacts(training_run):
    golden = H.load_json("train_40.json")
    for name in ("checkpoint-final.tar", "episodes.csv", "training_progress.html", "config.json"):
        assert (training_run / name).is_file(), name
    assert list(training_run.glob("events.out.tfevents.*")), "no TensorBoard events"
    assert sorted(p.name for p in training_run.glob("checkpoint-*.tar")) == golden["checkpoints"]
    lines = (training_run / "episodes.csv").read_text().splitlines()
    assert lines[0] == "episode,reward,length,crashed,arrived,destination"
    assert len(lines) == 1 + H.TRAIN_EPISODES


def test_training_is_reproducible(training_run):
    golden = H.load_json("train_40.json")
    assert (training_run / "episodes.csv").read_text() == golden["episodes_csv"]
    weights = H.load_npz("train_40_weights.npz")
    state = torch.load(training_run / "checkpoint-final.tar", map_location="cpu", weights_only=False)["state_dict"]
    assert sorted(state) == sorted(weights.files)
    for name in weights.files:
        np.testing.assert_allclose(state[name].numpy(), weights[name], atol=1e-6, err_msg=name)


def test_checkpoint_round_trip(impl, ref_config, training_run, tmp_path):
    env = impl.make_env(ref_config["env"])
    observations = H.load_npz("policy_traces.npz")["south/0/obs"]
    a = impl.build_agent(ref_config["agent"], env)
    impl.load_checkpoint(a, training_run / "checkpoint-final.tar")
    impl.save_checkpoint(a, tmp_path / "copy.tar")
    b = impl.build_agent(ref_config["agent"], env)
    impl.load_checkpoint(b, tmp_path / "copy.tar")
    for obs in observations:
        np.testing.assert_array_equal(impl.q_values(a, obs), impl.q_values(b, obs))
    env.close()
