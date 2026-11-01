# Testing

All commands run from the repository root with the venv active:

```bash
./setup.sh                    # once (add --clean to rebuild venv/ from scratch)
source venv/bin/activate
```

## Prerequisite: the reference checkpoint

Many tests need the experiment-7 reference model at `src/models/checkpoints/exp7_reference.tar`. It is **not in git**;
only its sha256 (`src/models/checkpoints/exp7_reference.tar.sha256`) is. If it's missing, copy it there (or point to
it with `EXP7_CHECKPOINT=/path/to/file.tar`). Tests that need it **skip** when it's absent and **fail** when its sha256
doesn't match.

## 1. Fast suite (about 2 minutes)

```bash
pytest
```

Expected: `50 passed, 1 skipped` (the skipped one is the slow test below).

| File | What it checks |
|---|---|
| `tests/functional/test_simulation_golden.py` | Env contract (shapes, ego-centric ego row, ≤ 13 steps); 20 scripted-action episodes reproduce the recorded observations, rewards and outcomes exactly |
| `tests/functional/test_policy_golden.py` | Reference model: 30 episodes reproduce recorded Q-values and actions; 200-episode evaluation and 100-episode random baseline reproduce recorded per-episode results and summary tables |
| `tests/functional/test_training.py` | 40-episode seeded CPU training produces every artifact and **bit-identical** `episodes.csv` and weights; checkpoint save/load round-trip |
| `tests/functional/test_visualization.py` | Demo MP4 (1200×600, scene + Q-value panel); live viewer runs (headless) |
| `tests/unit/test_wrapper.py` | Ego-centric transform: recorded input/output pairs, heading invariance, distances preserved, absent rows untouched |
| `tests/unit/test_simulation.py` | Spawn entry / destination rules, env config, reward = parent `IntersectionEnv` reward, env id works from any directory |
| `tests/unit/test_config.py` | Config files reproduce the reference config, deep merge, `--set`, unknown keys rejected, run dirs, CLI flags |
| `tests/unit/test_outcomes.py`, `test_report.py` | Outcome classification; evaluation statistics and output files |
| `tests/unit/test_models_and_runs.py` | Seeded random evaluation, checksum verification, warm start, demo never deletes files |
| `tests/unit/test_tracker_plotting.py` | Training CSV logging and plot generation |

"Recorded" means the golden files in `tests/golden/data/`, captured from the **pre-migration** experiment-7 code.
Passing these tests means the migrated code behaves exactly like the original.

Useful variants:

```bash
pytest tests/unit                      # unit tests only (~10 s)
pytest -k golden -v                    # just the golden regressions
pytest -x                              # stop at the first failure
```

## 2. Slow suite (about 7 minutes in total)

```bash
pytest --run-slow
```

Adds FT-10: 1000 seeded episodes of the reference model, statistically compared (two-sample test, 95 %) with the
published 7 % crash / 63 % arrive. Expected: `51 passed`.

## 3. Full re-training acceptance (FT-11, about 2 hours on GPU)

This checks that training from scratch with the migrated code still produces a model as good as the reference one.
It can't be compared exactly, because the original run was unseeded.

```bash
nohup python -m src.train.train --set description=ft11_retrain > runs/ft11.log 2>&1 &
tail -f runs/ft11.log                  # Ctrl+C stops following, not training
```

Watch progress live: open `runs/training/<timestamp>_ft11_retrain/training_progress.html` (auto-refreshes) or run
`tensorboard --logdir runs/training`.

When it finishes, the run directory contains `checkpoint-final.tar`, `evaluation/summary.json` (1000 seeded episodes,
seeds 0–999) and `videos/` (10 demo episodes). For an apples-to-apples comparison, evaluate the reference model on the
same seeds:

```bash
python -m src.evaluate.evaluate --reference              # seeds 0..999, same as the end-of-training evaluation
```

**Pass criteria**: retrained model crash ≤ 10 % and arrive ≥ 58 %, i.e. within the statistical spread of the reference
(7 % / 63 %). The training curve should look like the table in `performance_documentation/RESULTS.MD` (return about 6
after 5000 episodes).

## 4. Manual CLI smoke checks (about 1 minute)

```bash
export SDL_VIDEODRIVER=dummy           # omit to see the viewer window
python -m src.evaluate.evaluate --reference --episodes 20
python -m src.evaluate.evaluate --policy random --episodes 20 --random-spawn
python -m src.visualize.demo --episodes 2 --seed-base 5
python -m src.visualize.viewer --episodes 1
python -m src.debug.trace --seed 12
python -m src.train.train --episodes 5 --set evaluate.episodes=10 --set evaluate.demo_episodes=1 --set description=smoke
```

Everything writes under `runs/` (git-ignored).

## When a golden test fails

- **You didn't mean to change behaviour.** It's a regression: the failing assertion names the episode
  (e.g. `south/7`) and field (obs, rewards, actions, q, …). `python -m src.debug.trace --seed 7` shows that episode
  step by step.
- **You changed behaviour on purpose** (env, reward, observation, network, training procedure). Re-record, review,
  and commit the new goldens with the change:

  ```bash
  python tests/golden/record_golden.py            # all, ~2 min; or --only env_traces policy_traces ...
  pytest
  git add tests/golden/data && git commit
  ```

## Determinism notes

- Tests force `device: cpu`. CPU and GPU give different (each reproducible) training results, so goldens are CPU-only.
- Evaluation episode *i* uses env seed `seed_base + i`; training seeds `random`, `numpy`, `torch` and the env from
  `train.seed`.
- highway-env replaces `env.action_space` with a new, unseeded object on every reset. To sample random actions
  reproducibly, seed and keep one space object (see `src/evaluate/evaluate.py: run_evaluation`).
