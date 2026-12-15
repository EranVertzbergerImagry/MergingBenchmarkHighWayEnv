"""Training script (train_continuous), evaluation of .zip checkpoints, and the matrix runner."""
import csv
import json

import numpy as np
import pytest
import torch

import helpers as H
from src.evaluate import evaluate as evaluate_cli
from src.models.models import infer_algo, load_policy
from src.train import run_matrix
from src.train.sb3_callbacks import EPISODE_FIELDS, EVAL_FIELDS
from src.train.train_continuous import run_name, train_continuous

ARTIFACTS = ("config.json", "manifest.json", "episodes.csv", "eval_curve.csv", "training_progress.html",
             "checkpoint-final.zip", "checkpoint-final.zip.sha256", "checkpoint-best.zip",
             f"checkpoint-{H.TINY_STEPS // 2}.zip")


def _rows(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def _without_wall_time(rows):
    return [{k: v for k, v in r.items() if k != "wall_time_s"} for r in rows]


def _weights(run_dir, config):
    agent = load_policy(config["agent"], run_dir / "checkpoint-final.zip", env=None)
    return torch.cat([p.detach().flatten() for p in agent.model.policy.parameters()])


@pytest.fixture(scope="module", params=H.CONTINUOUS_ALGOS)
def runs(request, tmp_path_factory):
    """Two identical seeded CPU runs of each algorithm."""
    config = H.tiny_training_config(request.param)
    root = tmp_path_factory.mktemp(request.param)
    return request.param, config, [train_continuous(config, root / f"run{i}") for i in range(2)]


def test_artifacts(runs):
    algo, config, (run_dir, _) = runs
    for name in ARTIFACTS:
        assert (run_dir / name).is_file(), name
    assert list((run_dir / "tb").rglob("events.out.tfevents.*")), "no TensorBoard events"
    episodes = _rows(run_dir / "episodes.csv")
    assert episodes and tuple(episodes[0]) == EPISODE_FIELDS
    assert [int(r["episode"]) for r in episodes] == list(range(1, len(episodes) + 1))
    assert all(r["outcome"] in ("arrived", "crashed", "stall") for r in episodes)
    curve = _rows(run_dir / "eval_curve.csv")
    assert tuple(curve[0]) == EVAL_FIELDS
    assert [int(r["timesteps"]) for r in curve] == [H.TINY_STEPS // 2, H.TINY_STEPS]
    assert all(int(r["episodes"]) == 3 for r in curve)
    saved = json.loads((run_dir / "config.json").read_text())
    assert saved["agent"]["algo"] == algo and saved["env"]["action"]["type"] == "ContinuousSpeedAction"
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert manifest["finished"] is True and manifest["timesteps"] >= H.TINY_STEPS
    assert manifest["profile"] == algo
    assert (run_dir / "ppo_diagnostics.csv").is_file() == (algo == "ppo")
    assert manifest["algo"] == algo and manifest["seed"] == config["train"]["seed"]
    assert manifest["packages"]["stable-baselines3"] and "commit" in manifest["git"]


def test_training_is_reproducible(runs):
    _, config, (a, b) = runs
    assert _without_wall_time(_rows(a / "episodes.csv")) == _without_wall_time(_rows(b / "episodes.csv"))
    assert _without_wall_time(_rows(a / "eval_curve.csv")) == _without_wall_time(_rows(b / "eval_curve.csv"))
    assert torch.equal(_weights(a, config), _weights(b, config))


def test_training_changed_the_weights(runs, tmp_path):
    from src.models.sb3_agents import build_sb3_agent
    from src.simulation.env_factory import make_env
    _, config, (run_dir, _) = runs
    env = make_env(config["env"])
    fresh = build_sb3_agent(config["agent"], env, seed=config["train"]["seed"])
    env.close()
    before = torch.cat([p.detach().flatten() for p in fresh.model.policy.parameters()])
    assert not torch.equal(before, _weights(run_dir, config))


def test_warm_start_continues_training(runs, tmp_path):
    _, config, (run_dir, _) = runs
    out = train_continuous(config, tmp_path / "warm", init_from=run_dir / "checkpoint-final.zip")
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["timesteps"] >= 2 * H.TINY_STEPS  # step counter continues from the checkpoint
    assert manifest["init_from"].endswith("checkpoint-final.zip")
    # periodic evaluations / checkpoints continue on the interval grid after the resumed step count (not every step)
    interval = config["train"]["eval_interval"]
    start = json.loads((run_dir / "manifest.json").read_text())["timesteps"]
    expected = list(range((start // interval + 1) * interval, manifest["timesteps"] + 1, interval))
    assert expected and [int(r["timesteps"]) for r in _rows(out / "eval_curve.csv")] == expected
    checkpoints = sorted(int(p.stem.split("-")[1]) for p in out.glob("checkpoint-[0-9]*.zip"))
    assert checkpoints == list(range((start // config["train"]["checkpoint_interval"] + 1)
                                     * config["train"]["checkpoint_interval"], manifest["timesteps"] + 1,
                                     config["train"]["checkpoint_interval"]))


def test_evaluate_cli_infers_the_algorithm(runs, tmp_path):
    algo, _, (run_dir, _) = runs
    assert infer_algo(run_dir / "checkpoint-final.zip") == algo
    evaluate_cli.main(["--checkpoint", str(run_dir / "checkpoint-final.zip"), "--episodes", "4",
                       "--seed-base", "10000", "--set", "agent.device=cpu", "--out", str(tmp_path / "ev")])
    summary = json.loads((tmp_path / "ev" / "summary.json").read_text())
    assert summary["episodes"] == 4
    assert json.loads((tmp_path / "ev" / "config.json").read_text())["agent"]["algo"] == algo


def test_continuous_and_dqn_evaluations_have_the_same_format(runs, ref_checkpoint, tmp_path):
    _, _, (run_dir, _) = runs
    common = ["--episodes", "3", "--seed-base", "10000", "--set", "agent.device=cpu"]
    evaluate_cli.main(["--checkpoint", str(run_dir / "checkpoint-final.zip"), *common, "--out", str(tmp_path / "c")])
    evaluate_cli.main(["--checkpoint", str(ref_checkpoint), *common, "--out", str(tmp_path / "d")])
    c, d = (json.loads((tmp_path / x / "summary.json").read_text()) for x in "cd")
    assert set(c) == set(d)
    assert [r["seed"] for r in _rows(tmp_path / "c" / "episodes.csv")] == \
        [r["seed"] for r in _rows(tmp_path / "d" / "episodes.csv")]


def test_ppo_v2_short_training_run(tmp_path):
    """A 5k-step ppo_v2 run (profile hyper-parameters, 4 subprocess envs): diagnostics CSV, checkpoint that reloads."""
    from src.models.ppo_policies import BoundedMeanPolicy
    from src.train.sb3_callbacks import DIAG_FIELDS
    config = H.continuous_test_config("ppo_v2")
    config["notes"] = "functional test: bounded mean"
    config["agent"]["n_envs"] = 4
    config["train"].update(total_timesteps=5000, vec_env="subproc", eval_interval=5000, eval_episodes=2,
                           checkpoint_interval=5000, demo_on_end=False)
    run_dir = train_continuous(config, tmp_path / "ppo_v2")
    rows = _rows(run_dir / "ppo_diagnostics.csv")
    rollout = config["agent"]["n_envs"] * config["agent"]["hyperparameters"]["n_steps"]
    assert tuple(rows[0]) == DIAG_FIELDS and len(rows) == -(-5000 // rollout)
    assert [int(r["timesteps"]) for r in rows] == [rollout * (i + 1) for i in range(len(rows))]
    for r in rows:
        assert 0 <= float(r["sat_high_frac"]) <= float(r["saturation_frac"]) <= 1
        assert -1 <= float(r["mean_action_mean"]) <= 1
        assert 0 < float(r["epochs_completed"]) <= 5
        for key in ("approx_kl", "clip_fraction", "explained_variance", "std", "learning_rate"):
            assert np.isfinite(float(r[key])), key
    assert float(rows[0]["policy_std"]) == pytest.approx(np.exp(-1.0), abs=1e-4)
    assert float(rows[0]["learning_rate"]) == pytest.approx(1e-4)  # constant (schedule 1e-4 -> 1e-4)
    assert json.loads((run_dir / "config.json").read_text())["profile"] == "ppo_v2"
    assert json.loads((run_dir / "config.json").read_text())["notes"] == "functional test: bounded mean"
    assert json.loads((run_dir / "manifest.json").read_text())["notes"] == "functional test: bounded mean"
    assert infer_algo(run_dir / "checkpoint-final.zip") == "ppo_v2"
    agent = load_policy(config["agent"], run_dir / "checkpoint-final.zip", env=None)
    assert isinstance(agent.model.policy, BoundedMeanPolicy)


def test_ppo_v3_short_training_run(tmp_path):
    """A 5k-step ppo_v3 run (tanh-squashed Gaussian, 4 subprocess envs): finite diagnostics, reloadable checkpoint."""
    from src.models.ppo_policies import SquashedGaussianPPOPolicy
    from src.train.sb3_callbacks import SQUASHED_DIAG_FIELDS
    config = H.continuous_test_config("ppo_v3")
    config["agent"]["n_envs"] = 4
    config["train"].update(total_timesteps=5000, vec_env="subproc", eval_interval=5000, eval_episodes=2,
                           checkpoint_interval=5000, demo_on_end=False)
    run_dir = train_continuous(config, tmp_path / "ppo_v3")
    rows = _rows(run_dir / "ppo_diagnostics.csv")
    rollout = config["agent"]["n_envs"] * config["agent"]["hyperparameters"]["n_steps"]
    assert tuple(rows[0]) == SQUASHED_DIAG_FIELDS and len(rows) == -(-5000 // rollout)
    for r in rows:
        assert 0 <= float(r["sampled_action_sat_frac"]) <= 1 and -1 <= float(r["det_action_mean"]) <= 1
        assert 0 < float(r["epochs_completed"]) <= 5
        for key in ("approx_kl", "clip_fraction", "explained_variance", "learning_rate", "value_loss",
                    "policy_gradient_loss", "entropy_estimate", "actor_grad_norm", "post_update_ratio_max_dev"):
            assert np.isfinite(float(r[key])), key
        for key in ("nonfinite_old_log_prob", "nonfinite_log_prob", "nonfinite_ratio", "nonfinite_grad_steps"):
            assert int(r[key]) == 0, key
    assert float(rows[0]["latent_sigma"]) == pytest.approx(np.exp(-1.0), abs=1e-4)
    assert float(rows[0]["learning_rate"]) == pytest.approx(1e-4)  # constant
    assert infer_algo(run_dir / "checkpoint-final.zip") == "ppo_v3"
    agent = load_policy(config["agent"], run_dir / "checkpoint-final.zip", env=None)
    assert isinstance(agent.model.policy, SquashedGaussianPPOPolicy)


def test_ppo_v4_short_training_run(tmp_path):
    """A 5k-step ppo_v4 run (state-dependent std, 4 subprocess envs): finite diagnostics incl. the per-state std
    statistics and the probe-state CSV, reloadable checkpoint."""
    from src.models.ppo_policies import StateDependentStdSquashedGaussianPPOPolicy
    from src.train.sb3_callbacks import STATE_STD_DIAG_FIELDS
    config = H.continuous_test_config("ppo_v4")
    config["agent"]["n_envs"] = 4
    config["train"].update(total_timesteps=5000, vec_env="subproc", eval_interval=5000, eval_episodes=2,
                           checkpoint_interval=5000, demo_on_end=False)
    run_dir = train_continuous(config, tmp_path / "ppo_v4")
    rows = _rows(run_dir / "ppo_diagnostics.csv")
    rollout = config["agent"]["n_envs"] * config["agent"]["hyperparameters"]["n_steps"]
    assert tuple(rows[0]) == STATE_STD_DIAG_FIELDS and len(rows) == -(-5000 // rollout)
    for r in rows:
        assert 0 < float(r["epochs_completed"]) <= 5
        for key in ("approx_kl", "clip_fraction", "explained_variance", "value_loss", "policy_gradient_loss",
                    "entropy_estimate", "actor_grad_norm", "post_update_ratio_max_dev", "std_mean", "std_p10",
                    "std_p90", "log_std_median", "mu_median", "action_median", "probe_std_min", "probe_std_ratio"):
            assert np.isfinite(float(r[key])), key
        assert 0 <= float(r["action_sat095_frac"]) <= 1 and 0 <= float(r["log_std_clamped_frac"]) <= 1
        for key in ("nonfinite_old_log_prob", "nonfinite_log_prob", "nonfinite_ratio", "nonfinite_grad_steps",
                    "nonfinite_mu", "nonfinite_log_std", "nonfinite_action"):
            assert int(r[key]) == 0, key
    assert float(rows[0]["latent_sigma"]) == pytest.approx(np.exp(-1.0), abs=1e-4)
    assert float(rows[0]["probe_std_ratio"]) == pytest.approx(1.0, abs=1e-4)  # zero-initialized head
    probe = _rows(run_dir / "state_probe_std.csv")
    assert len(probe) == len(rows) and len(probe[0]) == 2 + 28
    assert infer_algo(run_dir / "checkpoint-final.zip") == "ppo_v4"
    agent = load_policy(config["agent"], run_dir / "checkpoint-final.zip", env=None)
    assert isinstance(agent.model.policy, StateDependentStdSquashedGaussianPPOPolicy)


def test_infer_algo_needs_a_run_config(tmp_path):
    (tmp_path / "x.zip").write_bytes(b"")
    with pytest.raises(ValueError):
        infer_algo(tmp_path / "x.zip")
    assert infer_algo(tmp_path / "x.tar") is None


def test_random_continuous_policy_is_reproducible(tmp_path):
    for out in ("a", "b"):
        evaluate_cli.main(["--policy", "random", "--algo", "sac", "--episodes", "10", "--seed-base", "500",
                           "--out", str(tmp_path / out)])
    assert _rows(tmp_path / "a" / "episodes.csv") == _rows(tmp_path / "b" / "episodes.csv")


def test_run_name():
    config = H.continuous_test_config("sac")
    config["train"]["seed"] = 3
    config["description"] = "speed v1"
    assert run_name(config) == "sac_speed_v1_seed-03"
    assert run_name(config, seed=7) == "sac_speed_v1_seed-07"


# --- run_matrix ---------------------------------------------------------------------------------------------
def test_parse_seeds():
    assert run_matrix.parse_seeds(["1-3", "7", "2"]) == [1, 2, 3, 7]


def test_plan_jobs_and_commands():
    jobs = run_matrix.plan_jobs(["sac", "ppo"], [1, 2], sets=["description=speed_v1"])
    assert [j["name"] for j in jobs] == ["sac_speed_v1_seed-01", "sac_speed_v1_seed-02",
                                         "ppo_speed_v1_seed-01", "ppo_speed_v1_seed-02"]
    cmd = run_matrix.job_command(jobs[0], "out", steps=1000, sets=["agent.device=cpu"], torch_threads=2)
    assert cmd[1:] == ["-m", "src.train.train_continuous", "--algo", "sac", "--seed", "1",
                       "--out", "out/sac_speed_v1_seed-01", "--steps", "1000", "--torch-threads", "2",
                       "--set", "agent.device=cpu"]
    with pytest.raises(KeyError):
        run_matrix.plan_jobs(["sac"], [1], sets=["agent.hyperparameters.n_epochs=3"])  # PPO-only key


def test_set_aside_never_deletes(tmp_path):
    run = tmp_path / "sac_speed_v1_seed-01"
    for k in (1, 2):
        run.mkdir()
        (run / "partial.txt").write_text(str(k))
        assert run_matrix.set_aside(run).name == f"sac_speed_v1_seed-01.incomplete-{k}"
    assert run_matrix.set_aside(run) is None
    assert sorted(p.name for p in tmp_path.iterdir()) == ["sac_speed_v1_seed-01.incomplete-1",
                                                          "sac_speed_v1_seed-01.incomplete-2"]


def test_collect_summarizes_finished_and_missing_runs(tmp_path):
    jobs = run_matrix.plan_jobs(["sac"], [1, 2, 3])
    for job, (arrived, crashed) in zip(jobs[:2], [(60.0, 10.0), (70.0, 6.0)]):
        (tmp_path / job["name"] / "evaluation").mkdir(parents=True)
        (tmp_path / job["name"] / "evaluation" / "summary.json").write_text(json.dumps(
            {"arrived_pct": arrived, "crashed_pct": crashed, "stall_pct": 100 - arrived - crashed,
             "avg_reward": 5.0}))
    rows, per_algo = run_matrix.collect(jobs, tmp_path)
    assert [r["status"] for r in rows] == ["ok", "ok", "missing"]
    assert per_algo["sac"]["runs"] == 2
    assert per_algo["sac"]["arrived_pct"]["mean"] == pytest.approx(65.0)
    assert per_algo["sac"]["crashed_pct"]["std"] == pytest.approx(np.std([10.0, 6.0], ddof=1))
    run_matrix.write_summary(tmp_path, rows, per_algo)
    assert len(_rows(tmp_path / "matrix_summary.csv")) == 3
    assert "SAC  (2 seeds)" in run_matrix.format_summary(rows, per_algo)


def test_matrix_end_to_end_and_resume(tmp_path, capsys):
    """One real (tiny) job through subprocesses; a resume then skips it."""
    tiny = H.tiny_training_config("sac")
    sets = ["description=speed_v1", "agent.device=cpu", "agent.hyperparameters.learning_starts=32", "agent.hyperparameters.batch_size=32",
            f"train.eval_interval={H.TINY_STEPS}", "train.eval_episodes=2", "evaluate.episodes=2",
            f"train.checkpoint_interval={H.TINY_STEPS}", "train.demo_on_end=false"]
    out = tmp_path / "matrix"
    run_matrix.main(["--algos", "sac", "--seeds", "4", "--steps", str(H.TINY_STEPS), "--max-parallel", "1",
                     "--out", str(out), *sum((["--set", s] for s in sets), [])])
    assert json.loads((out / "matrix.json").read_text())["names"] == {"sac/4": "sac_speed_v1_seed-04"}
    run = out / "sac_speed_v1_seed-04"
    assert run_matrix.is_done(run), (out / "sac_speed_v1_seed-04.log").read_text()[-2000:]
    assert json.loads((run / "config.json").read_text())["train"]["seed"] == 4
    assert _rows(out / "matrix_summary.csv")[0]["status"] == "ok"
    assert tiny["train"]["total_timesteps"] == H.TINY_STEPS
    capsys.readouterr()
    run_matrix.main(["--resume", str(out)])
    assert "1 already done, 0 to run" in capsys.readouterr().out
    saved = json.loads((out / "matrix.json").read_text())  # the label changed since: resume keeps the run names
    saved["set"] = [s for s in saved["set"] if not s.startswith("description=")] + ["description=renamed"]
    (out / "matrix.json").write_text(json.dumps(saved))
    run_matrix.main(["--resume", str(out)])
    assert "1 already done, 0 to run" in capsys.readouterr().out


def test_default_runs_one_job_at_a_time(capsys):
    assert run_matrix.DEFAULT_MAX_PARALLEL == 1
    run_matrix.main(["--algos", "sac", "--seeds", "1", "--dry-run"])
    assert f"--torch-threads {run_matrix.default_threads(1)}" in capsys.readouterr().out


def test_default_threads_are_capped():
    assert run_matrix.default_threads(1) <= run_matrix.MAX_DEFAULT_THREADS
    assert run_matrix.default_threads(10_000) == 1
