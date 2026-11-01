# Project: Intersection RL (experiment 7 codebase)

DQN with rl-agents' `EgoAttentionNetwork` controls the longitudinal motion (SLOWER / IDLE / FASTER) of an ego vehicle
crossing an unsignalized 4-way intersection (highway-env) to a random exit. Reference model: 7 % crash / 63 % arrive
vs. 29.9 % / 26.8 % for a random policy (`documentation/performance_documentation/RESULTS.MD`).

The repo was narrowed to experiment 7 and restructured in Oct–Nov 2026 (branch `cleanup_12_10_26`). Experiments 1–10
live only in git history; their story is in `documentation/archive/HighLevelDepiction.md`.

## Layout and rules

- `src/` is the package (imported as `src`, installed editable by `setup.sh`). Subpackages: `simulation`, `models`,
  `train`, `evaluate`, `visualize`, `debug`, `common`. See `documentation/CODE_STRUCTURE.MD`.
- Dependency direction: `common ← simulation ← models ← train/evaluate/visualize/debug`. `simulation` knows nothing
  about agents. `train` may use `visualize.plotting`; otherwise the leaf packages don't import each other.
- Config = 4 JSON files merged by `src/common/config.py` (`env.json`, `model_conf.json`, `train.json`,
  `evaluate.json`). Overrides may only change existing keys; add new keys to the JSON file.
- All outputs go to `runs/` (git-ignored). Checkpoints (`*.tar`) are never committed; only `.sha256` sidecars.
- The reference checkpoint is `src/models/checkpoints/exp7_reference.tar` (local only, sha256 in the sidecar).
- Environment: Python 3.10, `./setup.sh` installs pinned deps incl. rl-agents @ `84df15e` and applies 4 compatibility
  patches to it inside `venv/` (gymnasium 1.x, NumPy 2, wrapper-aware attention graphics).

## Testing

`pytest` (~2 min), `pytest --run-slow` (+ 1000-episode check). Golden files in `tests/golden/data/` were recorded from
the pre-migration code; tests assert exact reproduction. After an **intended** behaviour change, re-record with
`python tests/golden/record_golden.py` and commit the goldens with the change. Details: `documentation/TESTING.MD`.

## Critical technical details

- `action.target_speeds` must be `[0, 4.5, 9]` (explicit in `env.json`). Without it MDPVehicle falls back to
  `[20, 25, 30]` m/s.
- Trained at `policy_frequency: 1`, `gamma 0.95`, rewards collision −5 / high speed +1 / arrived +1.
- rl-agents `Evaluation.reset()` never seeds the env; `src/train/train.py` seeds it once up front, which makes training
  reproducible on a given device (CPU and GPU differ).
- highway-env replaces `env.action_space` (unseeded) on every reset: seed and hold one space object when sampling.
- Epsilon decay: `ε(t) = ε_final + (ε_init − ε_final)·exp(−t/τ)`, `t` counts `act()` calls (steps), τ = 15 000.
- The ego-centric wrapper runs after highway-env normalisation and doesn't re-clip (values can leave [-1, 1]).

## Next steps (from the experiment history)

Reduce stalling on left/straight turns (~43 %), which is the main headroom. Multi-agent training (exp 8) was unstable.
Learned environment drivers (exp 9) helped once (M1: 82 % arrive) but degraded when iterated.
