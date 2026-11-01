# Code Mapping — Experiment 7 (legacy layout)

> **Historical snapshot** of the pre-migration code (branch `cleanup_12_10_26` @ `4bf770c`, 2026-10-12). The files it
> refers to under `experiments/` were removed from the repo during the migration; see `CODE_STRUCTURE.MD` for the current layout.

This maps **every piece of functionality experiment 7 needs**, says **where it lives** (our source or the
virtual env), and lists **what can be erased safely**.

Legacy code root: `experiments/7_Social_attention_generalization/` (written `exp7/` below).

---

## 1. Runtime dependency stack

| Layer | Package / version | Where | Modified locally? |
|-------|-------------------|-------|-------------------|
| Simulator | `highway-env` 1.10.2 | `venv/` (pip) | **No** (verified against the wheel's RECORD hashes) |
| RL framework | `rl-agents` 1.0.dev0 @ git `84df15e` | `venv/` (pip from GitHub) | **Yes**: 7 files patched by `exp7/setup.sh` (see §3) |
| Env API | `gymnasium` 1.2.3 | `venv/` | No |
| NN | `torch` 2.10.0 (CUDA, `device: cuda:best`) | `venv/` | No |
| Logging | `tensorboard` 2.20 / `tensorboardX` 2.6.4 (rl-agents writer) | `venv/` | No |
| Plots | `plotly` 6.5.2 | `venv/` | No |
| Rendering / video | `pygame` 2.6.1, `moviepy` 2.2.1 | `venv/` | No |
| Python | 3.10.12 | system | — |

`requirements.txt` currently lists `highway-env, pygame, moviepy, debugpy, stable-baselines3, plotly`. It has **no
version pins**, **does not include `rl-agents` / `tensorboard`** (those are installed by `exp7/setup.sh`), and
includes `stable-baselines3`, which exp7 doesn't use.

---

## 2. Functionality implemented in OUR source code (`exp7/`)

### 2.1 Simulation

| Functionality | File : symbol | Notes |
|---|---|---|
| Custom env registered as `intersection-random-spawn-v0` | `src/random_spawn_intersection.py` : `gym.register(...)` (L128) | Entry point is the string `"src.random_spawn_intersection:..."`, so it only works when CWD/sys.path makes `src` importable |
| Config keys `spawn_entry` (0–3 or `null`) and `wrong_destination_reward` | `RandomSpawnIntersectionEnv.default_config` (L21) | |
| Vehicle population: IDM traffic, a "challenger" vehicle, ego spawn on the chosen entry, random destination from the 3 other exits, removing vehicles within 20 m of the ego | `RandomSpawnIntersectionEnv._make_vehicles` (L30) | Copy of the parent method plus spawn/destination logic. **Side effect:** mutates the IDM class attributes (`DISTANCE_WANTED=7`, `COMFORT_ACC_MAX=6`, `COMFORT_ACC_MIN=-3`) globally, same as upstream |
| Wrong-exit penalty | `RandomSpawnIntersectionEnv._agent_reward` (L109) | **Unreachable**, see §4 |
| Ego-centric observation transform (translate + rotate x, y, vx, vy, heading, destination into the ego frame; inject ego `cos_d/sin_d`) | `src/ego_centric_wrapper.py` : `EgoCentricWrapper.observation` | Python loop over 15 rows. Assumes the ego is row 0 (true: highway-env only shuffles `obs[1:]`). Runs **after** highway-env normalisation; rotated values are not re-clipped, so they can fall outside [-1, 1] |
| Env factory (rl-agents path, `rgb_array`) | `train.py` : `make_env` (L97) | Writes the config to a **temp JSON file inside the source dir** and calls `load_environment(path)`. That's unnecessary because `load_environment` accepts a dict |
| Env factory (render path, `human`/`rgb_array`) | `train.py` : `make_env_for_rendering` (L113) | Second, different construction path (`gym.make(..., config=)`) |

### 2.2 Model / agent

| Functionality | File : symbol | Notes |
|---|---|---|
| Architecture + DQN hyper-parameters (config only) | `default_config.json` → `"agent"` | **Warning:** the current `default_config.json` is *not* the reference config. It has `gamma 0.99`, `memory_capacity 500000` and description `M0_VS_IDM_5Hz…` (left over from a later 5 Hz attempt). The reference run used `gamma 0.95`, `memory_capacity 15000`, `eval_episodes 1000` |
| Build agent | `train.py` : `load_agent(load_agent_config(cfg), env)` | `load_agent_config` resolves `base_config` file chains, but the agent config is always an inline dict, so that branch is dead |
| Load checkpoint | `train.py` : `agent.load(path)` (L503) | rl-agents `DQNAgent.load` (state_dict + optimizer) |
| Reference checkpoint | `exp7/data/runs/2026-03-10_11-18-09_…_reference/checkpoint-final.tar` (437 KB) | **Not in git.** `**/data` is git-ignored, so the only copy is on this machine |

### 2.3 Training

| Functionality | File : symbol | Notes |
|---|---|---|
| Config loading (default + optional override file, 2-level shallow merge) | `train.py` : `load_config` (L76) | A nested override (e.g. `env.observation`) **replaces** the whole sub-dict instead of merging into it |
| CLI (`--config --episodes --test-only --recover-from --demo-only --evaluation-only --visualize --random-spawn`) | `train.py` : `main` (L434) | |
| Timestamped run directory + saved config | `train.py` : `make_run_dir` (L124) | Under `exp7/data/runs/` |
| Training loop | `train.py` : `train` (L142) → rl-agents `Evaluation.train()` | `sim_seed` isn't passed, so every run gets a random seed |
| Per-episode CSV log (`episodes.csv`: reward, length, crashed, arrived, destination) | `src/training_tracker.py` : `TrainingTracker.step_callback` | Uses rl-agents' `step_callback_fn` hook (upstream feature, not a patch) |
| Live training plot every 50 episodes (auto-refresh HTML) | `TrainingTracker._maybe_update_plot` → `src/plotting.py` | Swallows all exceptions |
| `--recover-from` during training | — | **Not implemented.** Help text says "or to resume training", but the training path ignores it |

### 2.4 Evaluation

| Functionality | File : symbol | Notes |
|---|---|---|
| Greedy roll-outs, per-episode results | `train.py` : `run_episodes` (L197) | `env.reset()` **without seed**, so results aren't reproducible |
| Report: `evaluation*.csv` + SUMMARY rows + per-destination table + console print | `train.py` : `evaluate_agent` (L238) | One CSV file mixes per-episode rows, a blank row and summary tables |
| Random-spawn evaluation | `--random-spawn` → `env.spawn_entry = None` | |
| Random-policy baseline | **Not in exp7.** Exists in `experiments/1_no_policy/eval_random_policy.py`, but with a *different* env (fixed destination `o1`, 100 s, 5 Hz, modified IDM), so it isn't comparable | |
| Run-dir inference from checkpoint path (`saved_models` walk) | `main` (L490–497) | Legacy exp6 layout (`data/runs/saved_models/latest.tar`); for exp7 checkpoints it always falls back to the checkpoint's directory |

### 2.5 Visualization

| Functionality | File : symbol | Notes |
|---|---|---|
| Training-progress plot (reward + length, rolling mean 50) | `src/plotting.py` : `generate_training_plot` | Plotly HTML. Doesn't plot crash/arrive rates |
| Demo videos with attention overlay | `train.py` : `demo` (L317) | **`shutil.rmtree(exp7/data/videos)`** on every call, which wipes earlier demos. Monkey-patches `EnvViewer.agent_display` |
| Live pygame viewer with attention overlay | `train.py` : `visualize_agent` (L388) | Outcome detection lacks the `is_success` fallback used elsewhere |
| Attention / Q-value drawing | rl-agents `AgentGraphics` / `DQNGraphics` (**venv, patched**) | |

### 2.6 Debug

No dedicated debug tooling. Debugging so far has used `--visualize` and the attention overlay.
`intersection_debug.html` (5 MB, repo root) is a one-off artifact with no generator script in the repo.

### 2.7 Duplicated logic (refactor candidates)

| Logic | Copies |
|---|---|
| Episode outcome (`arrived` = `info["rewards"]["arrived_reward"] > 0`, fallback `info["is_success"]`; `crashed` = `info["crashed"]`) | `training_tracker.py`, `run_episodes`, `demo`, `visualize_agent` (4 copies, one inconsistent) |
| Destination extraction (`env.unwrapped.vehicle.route[-1][1]`) | `training_tracker.py`, `run_episodes` |
| Act/step episode loop | `run_episodes`, `demo`, `visualize_agent` |
| Env construction | `make_env`, `make_env_for_rendering` |

---

## 3. Functionality implemented in the VIRTUAL ENV (`venv/`)

### 3.1 highway-env 1.10.2 (unmodified)

| Functionality used | Module |
|---|---|
| `IntersectionEnv`: road network (4 arms, nodes `o{i}`/`ir{i}`/`il{i}`), IDM traffic spawning (`_spawn_vehicle`), vehicle clearing, rewards (`_rewards`, `_agent_reward`: collision −5 / high-speed 1 / arrived 1), termination (crash or arrival), truncation (`duration` 13 s), `has_arrived` | `highway_env/envs/intersection_env.py` |
| **Implicit** defaults exp7 relies on (not in our config): `policy_frequency 1`, `simulation_frequency 15`, action `DiscreteMetaAction(longitudinal, target_speeds [0, 4.5, 9])`, `controlled_vehicles 1` | `IntersectionEnv.default_config` / `AbstractEnv.default_config` |
| Kinematics observation (normalisation by `features_range`, `order: shuffled` of rows 1..N, `cos_d/sin_d` features) | `highway_env/envs/common/observation.py` |
| `MDPVehicle` (ego: speed index / target speeds, `plan_route_to`), `IDMVehicle` (traffic), `destination_direction` | `highway_env/vehicle/{controller,behavior,kinematics}.py` |
| Rendering: `EnvViewer`, `agent_display` hook | `highway_env/envs/common/graphics.py` |

### 3.2 rl-agents @ `84df15e` (patched)

| Functionality used | Module |
|---|---|
| `DQNAgent` (double DQN, l2 loss, ADAM lr 5e-4, target update 512, replay memory) | `agents/deep_q_network/{pytorch,abstract}.py`, `agents/common/memory.py` |
| `EgoAttentionNetwork`, `EgoAttention`, `MultiLayerPerceptron` | `agents/common/models.py` |
| `EpsilonGreedy` exploration (`tau`, temperatures) | `agents/common/exploration/epsilon_greedy.py` |
| `Evaluation` trainer: episode loop, `step_callback_fn`, checkpoint schedule (`checkpoint-{0,1,8,27,…,1000s}`, `-best`, `-final`), TensorBoard events, `metadata.*.json`, `logging.*.log`, `sim_seed` | `trainer/evaluation.py` |
| `load_environment`, `load_agent`, `agent_factory` | `agents/common/factory.py` |
| `AgentGraphics` / `DQNGraphics` attention + Q-value overlay | `agents/common/graphics.py`, `agents/deep_q_network/graphics.py` |

**Local patches** (applied by `exp7/setup.sh`; verified by diffing against upstream `84df15e`, and these are the only differences):

1. `trainer/evaluation.py`: fallback for `capped_cubic_video_schedule` (removed in gymnasium 1.x)
2. `trainer/logger.py`: `gym.logger.INFO` / `set_level` compatibility
3. `np.infty → np.inf` (NumPy 2): `evaluation.py`, `utils.py`, `control/interval_feedback.py`, `tree_search/{olop,mdp_gape}.py`
4. `deep_q_network/graphics.py`: `agent.env.X → agent.env.unwrapped.X` (reach through gymnasium wrappers)

Patches 1, 2 and 4 are required by exp7. Patch 3 is only *required* in `evaluation.py`; the other files are modules exp7 never imports.

---

## 4. Unused functionality — candidates for safe removal

### 4.1 Inside the exp7 code

| Item | Why it's safe to remove | Verification |
|---|---|---|
| `RandomSpawnIntersectionEnv._agent_reward` override + `wrong_destination_reward` key | The action space is longitudinal only and the ego follows its planned route, so `lane_index[1] != route[-1][1]` can't happen at arrival. The override always returns the parent's value | Golden env traces (rewards unchanged) + unit test |
| `train.py : load_agent_config` (`base_config` chain) + `Configurable` import | Agent config is always an inline dict | Unit test: built agent config identical |
| `make_env` temp-file round-trip | `load_environment` accepts a dict | Unit test: `env.unwrapped.config` identical |
| `saved_models` run-dir walk in `main` | exp6 layout, never hit for exp7 checkpoints | — |
| `--test-only` mode | Equivalent to `--evaluation-only` followed by `--demo-only` | — |
| `info["is_success"]` fallback | `IntersectionEnv._info` never sets it | Unit test on outcome function |
| `exp7/data/runs/saved_models/latest.tar` | exp6-era artifact | — |
| Non-reference runs in `exp7/data/runs/` (`2026-03-10_10-49-30`, `…_11-08-22`, 5 Hz and `M0_VS_IDM_*` runs) | Superseded or abandoned trials; documented in `HighLevelDepiction.md` | Keep the reference run only (archive the rest outside the repo if wanted) |
| `exp7/data/videos/*` | Overwritten by the last demo (not necessarily the reference model) | Regenerate from the reference checkpoint |

### 4.2 Repository level (outside exp7)

| Item | Status |
|---|---|
| `experiments/1_no_policy` … `6_*`, `8_multi_agent`, `9_*`, `10_*` | Not needed for exp7. The history stays in git (`main` and earlier commits). The random-policy *idea* from exp1 moves into the new `evaluate` (as `--policy random` on the exp7 env) |
| `experiments/compare_results.py`, `experiments/comparison_*.csv` | Exp2–5 grid-search comparison |
| `example.py` | `highway-v0` demo, unrelated |
| `intersection_debug.html` (5 MB), `temperature_decay.png` | One-off exp8 artifacts |
| `.vscode/launch.json` | Points to `example_intersection.py`, which doesn't exist (and `.vscode` is git-ignored anyway) |
| `setup.sh` steps 4–5 | Smoke-test `highway-v0`, not our env; final message mentions non-existent scripts |
| `requirements.txt`: `stable-baselines3`, `debugpy` | Not used by exp7 (`debugpy` is dev-only) |
| `ExperimentDocumentation/*.mp4` other than exp7 + random | Belong to the experiment history |
| `ExperimentDocumentation/HighLevelDepiction.md` | Keep as **archive** (history of exp1–10), not as current docs |
| `CLAUDE.md` | Describes exp8 as current work; must be rewritten |
| rl-agents patch 3 on non-imported modules | Harmless; keep it for simplicity |
