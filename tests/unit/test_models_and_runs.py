"""C6, C8, C9, C12: evaluation seeding, demo output, checkpoint checksums, warm-start."""
import shutil

import numpy as np
import pytest
import torch

pytestmark = pytest.mark.new_only


def test_random_evaluation_seeding(ref_config):
    from src.evaluate.evaluate import run_evaluation
    a = run_evaluation(ref_config["env"], None, 5, seed_base=0)
    b = run_evaluation(ref_config["env"], None, 5, seed_base=0)
    c = run_evaluation(ref_config["env"], None, 5, seed_base=100)
    assert a == b
    assert [r["seed"] for r in a] == [0, 1, 2, 3, 4]
    assert a != c


def test_checksum_verification(ref_config, ref_checkpoint, tmp_path):
    from src.models.models import ChecksumError, build_agent, load_checkpoint, write_checksum
    from src.simulation.env_factory import make_env
    env = make_env(ref_config["env"])
    agent = build_agent(ref_config["agent"], env)
    good = tmp_path / "good.tar"
    shutil.copy(ref_checkpoint, good)
    load_checkpoint(agent, good)                      # no sidecar: loads without verification
    write_checksum(good)
    load_checkpoint(agent, good)                      # sidecar matches
    data = bytearray(good.read_bytes())
    data[len(data) // 2] ^= 0xFF
    good.write_bytes(bytes(data))
    with pytest.raises(ChecksumError):
        load_checkpoint(agent, good)
    env.close()


def test_warm_start_starts_from_checkpoint(ref_config, ref_checkpoint, tmp_path):
    from src.train.train import train
    ref_config["train"] = {"episodes": 0, "seed": 0, "plot_interval": 50}
    run_dir = train(ref_config, tmp_path / "run", init_from=ref_checkpoint)
    final = torch.load(run_dir / "checkpoint-final.tar", map_location="cpu", weights_only=False)["state_dict"]
    start = torch.load(ref_checkpoint, map_location="cpu", weights_only=False)["state_dict"]
    for name in start:
        np.testing.assert_array_equal(final[name].numpy(), start[name].numpy())


def test_demo_never_deletes_existing_files(ref_agent, ref_config, tmp_path):
    from src.visualize.demo import record_demo
    agent, _ = ref_agent
    keep = tmp_path / "keep.txt"
    keep.write_text("x")
    videos = record_demo(ref_config["env"], agent, 1, tmp_path, seed_base=0)
    assert keep.exists() and len(videos) == 1 and videos[0].parent == tmp_path
