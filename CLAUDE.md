# Project: Intersection RL

Reinforcement learning for the **longitudinal control** of an autonomous vehicle crossing an **unsignalized 4-way
intersection** in dense IDM traffic. The ego drives along a fixed route to a randomly drawn exit (left, straight,
right) and chooses SLOWER / IDLE / FASTER once per step. Simulator: [highway-env](https://github.com/Farama-Foundation/HighwayEnv).
RL framework: [rl-agents](https://github.com/eleurent/rl-agents).

The model is a DQN with an **ego-attention network** (Leurent & Mercat, *Social Attention for Autonomous
Decision-Making in Dense Traffic*, 2019). It observes up to 15 vehicles × 9 features
`[presence, x, y, vx, vy, cos_h, sin_h, cos_d, sin_d]`, rotated into the ego's heading frame, plus the ego's
destination direction.

Current best (reference) model: **7 % crash / 63 % arrive** vs. 29.9 % / 26.8 % for a random policy. Its main weakness is
stalling (~43 %) on left and straight turns, which is the obvious headroom for further development.

## Where to look

| Need | Document |
|---|---|
| Overview, setup, quick usage | `README.md` |
| What is implemented where, dependency rules | `documentation/CODE_STRUCTURE.MD` |
| Every command, option, config key; recipes (5 Hz evaluation, fine-tuning, …) | `documentation/USAGE.MD` |
| How to run and interpret the tests; re-recording goldens | `documentation/TESTING.MD` |
| Reward formulas (legacy, proximity penalty, frequency scaling), figures, config | `documentation/REWARDS.MD` |
| Reference model results, per-destination breakdown, clips | `documentation/performance_documentation/RESULTS.MD` |
| Step 1 continuous agents (SAC / TD3 / PPO) against the DQN | `documentation/performance_documentation/STEP1_CONTINUOUS_RESULTS.MD` |
| Machine limits (RAM / CPU / GPU per job) — check before scheduling runs or matrices | `documentation/MACHINE_COMPUTE_LIMITS.md` |
| What was tried before (experiments 1–10) and why it did or didn't work | `documentation/archive/HighLevelDepiction.md` (also in git history) |

## Working in this repo

- Setup: `./setup.sh`, then `source venv/bin/activate` (Python 3.10, pinned dependencies, editable install of `src`).
- Code: the `src/` package with subpackages `simulation`, `models`, `train`, `evaluate`, `visualize`, `debug`, `common`.
  Run commands as modules, e.g. `python -m src.evaluate.evaluate --reference`.
- Configuration: four JSON files merged by `src/common/config.py` (`src/simulation/env.json`,
  `src/models/model_conf.json`, `src/train/train.json`, `src/evaluate/evaluate.json`). Override per run with
  `--set key.path=value`. Overrides may only change existing keys; add new keys to the JSON file.
- Outputs: everything goes to `runs/` (git-ignored). Each run folder holds its resolved `config.json`.
- Checkpoints (`*.tar`) are never committed; only `.sha256` sidecars are. The reference model lives locally at
  `src/models/checkpoints/exp7_reference.tar`.
- Tests: `pytest` (~4–5 min) after every change; `pytest --run-slow` adds a 1000-episode check. Golden files in
  `tests/golden/data/` pin the exact behaviour of env, policy, evaluation and training. If you change behaviour on
  purpose, re-record with `python tests/golden/record_golden.py` and commit the goldens with the change.

## Things that are easy to get wrong

- `env.action.target_speeds` must be `[0, 4.5, 9]`; without it the ego's speed targets become 20–30 m/s.
- Continuous agents (SAC / TD3 / PPO, `--algo`) use profiles in `src/train/algos/` that *replace* `env.action`,
  `agent` and `train`; don't add their keys to `env.json` (a test pins the DQN env). The continuous ego must stay an
  `MDPVehicle` subclass: highway-env's `RegulatedRoad` auto-yields every other `ControlledVehicle`.
- The reference model was trained at `policy_frequency: 1`, `gamma 0.95`, rewards collision −5 / high speed +1 /
  arrived +1. At 5 Hz an episode has 5× more steps, so returns aren't comparable across frequencies, and training at
  5 Hz needs a larger gamma and a rescaled speed reward.
- rl-agents' `Evaluation` never seeds the env; `src/train/train.py` seeds it once up front. Runs are reproducible on a
  given device, but CPU and GPU differ.
- highway-env replaces `env.action_space` with a new, unseeded object on every reset. Seed and keep one space object
  when sampling random actions.
- Single training runs vary: the same training curve can end in a more cautious or more aggressive final policy.
  Compare training curves, and use more than one seed before drawing conclusions.
- rl-agents is pinned to commit `84df15e`, and `setup.sh` patches it inside `venv/` (gymnasium 1.x, NumPy 2,
  wrapper-aware attention graphics). Don't upgrade it casually.
