# Usage: all commands and options

Run from the repository root with `source venv/bin/activate`. Every command prints its options with `--help`.
All outputs go to `runs/` (git-ignored).

## How configuration works

The defaults live in four JSON files:

| File | Section | Contents |
|---|---|---|
| `src/simulation/env.json` | `env.*` | traffic, rewards, `duration` (s), `policy_frequency` (Hz), observation, action, `spawn_entry` |
| `src/models/model_conf.json` | `agent.model.*` | network architecture |
| `src/train/train.json` | `description`, `notes`, `agent.*`, `train.*` | DQN hyper-parameters, exploration, device, episodes, seed |
| `src/evaluate/evaluate.json` | `evaluate.*` | `episodes`, `seed_base`, `demo_episodes` |
| `src/train/algos/<profile>.json` | see below | continuous-action profiles: `sac`, `td3`, `ppo_v3`, `ppo_v4` |

**Algorithm profiles (continuous target-speed agents).** `--algo <profile>` loads `src/train/algos/<profile>.json`,
which *replaces* `env.action` (with the continuous target-speed action), `agent.*` (SB3 algorithm, `device`, `n_envs`,
`policy`, `hyperparameters`, TD3 `action_noise`; `agent.model` stays `model_conf.json`) and `train.*`, and records the
profile name as `profile` in the resolved config. `description` and `notes` are not in profiles (see below). The rest of the env is unchanged, so only the action
interface differs from the DQN. `--set` is applied after the profile, e.g.
`--set agent.hyperparameters.learning_rate=1e-4`.

The profile name and the algorithm are separate: the SB3 algorithm is the profile's `agent.algo`. `ppo_v3` and `ppo_v4` are PPO profiles that use two optional `agent` keys:

| Key | Meaning |
|---|---|
| `agent.policy_class` | `MlpPolicy` (default), `SquashedGaussianPPOPolicy` (PPO only: `u = tanh(z)`, `z ~ N(μ, σ)` with an unbounded μ, exact squashed log-probabilities) or `StateDependentStdSquashedGaussianPPOPolicy` (PPO only: the same with `σ(s) = exp(clamp(log_std_net(latent), low, high))`, bounds from `agent.policy.log_std_bounds`); all in `src/models/ppo_policies.py` |
| `agent.learning_rate_schedule` | `{"type": "linear", "initial": a, "final": b}`: the learning rate goes linearly from `a` to `b` over the run; replaces `hyperparameters.learning_rate` (which the PPO profiles don't have) |

`ppo_v3` settings: `SquashedGaussianPPOPolicy`, `log_std_init` −1 (std ≈ 0.37), constant learning rate 1e-4 (schedule
1e-4 → 1e-4), `n_steps` 512, `batch_size` 512, `n_epochs` 5, `clip_range` 0.05, `target_kl` 0.005, 1M steps; gamma 0.95,
GAE λ 0.95. (The earlier plain-Gaussian profiles `ppo` and `ppo_v2` were removed; see
`documentation/ppo_optimization_dec_2026/`.) Inside SB3 its action is the latent `z`: the rollout buffer stores `z` and
`log π(tanh z)` (tanh Jacobian included), the env and `predict` get `tanh(z)` (deterministic: `tanh(μ)`), and nothing
is clipped. `train/entropy_loss` is minus a one-sample estimate of the squashed-action entropy.

`ppo_v4` is `ppo_v3` with `StateDependentStdSquashedGaussianPPOPolicy`
and the new policy kwarg `log_std_bounds` `[-5, 2]`; nothing else differs (a test pins this). The std comes from a
second linear head on the actor latent (zero weights, bias `log_std_init` = −1, so it starts at σ ≈ 0.37 for every
state, like `ppo_v3`); with the same seed a v4 run starts from exactly the v3 policy. SB3 logs no `train/std` for it
(that column is `nan`); see the extra `ppo_diagnostics.csv` columns below.

**Experiment label: `description` and `notes`, set only in `src/train/train.json`.** They apply to every run, DQN and
every profile; a profile that contains either key is an error. Change them per run with `--set description=...` /
`--set notes="..."`.

- `description`: short label naming the output folders. Characters other than letters, digits and `._-` become `_`
  (`"Improving PPO"` → `Improving_PPO`).
  - DQN run: `runs/training/<timestamp>_<description>/`
  - continuous run: `runs/training/<timestamp>_<profile>_<description>_seed-<NN>/`
  - matrix: `runs/matrix/<timestamp>_<description>/` (unless `--name`), with runs `<profile>_<description>_seed-<NN>/`
- `notes`: free text saying what the experiment tests, e.g. `"constant LR 1e-4, clip_range 0.05, target_kl 0.0005"`.
  Saved in every run's `config.json` (and `manifest.json` of continuous runs) and printed at the start of training and
  of a matrix.

Every command accepts `--set KEY.PATH=VALUE` (repeatable), which changes any existing key for that run only. Values are
JSON (`5`, `0.99`, `null`, `true`, `[0, 4.5, 9]`); anything else is taken as a string. `train` and `evaluate` also accept
`--config FILE.json` with a partial config to merge. A misspelled key is an error, not silently ignored.
The resolved config is saved as `config.json` in every run's output folder.

Frequently changed keys:

| Key | Default | Meaning |
|---|---|---|
| `env.policy_frequency` | `1` | decisions per second. Keep `env.simulation_frequency` (15) divisible by it: 1, 3, 5, 15 |
| `env.duration` | `13` | episode length in **seconds** (13 s = 13 steps at 1 Hz, 65 steps at 5 Hz) |
| `env.spawn_entry` | `0` | ego entry arm 0–3 (0 = south), `null` = random each episode (same as `--random-spawn`) |
| `env.id` | `intersection-random-spawn-v0` | environment class. `intersection-random-spawn-modular-reward-v0` computes the identical reward through `src/common/rewards` and adds `info["reward_terms"]` (weighted terms and formula stages; `info["rewards"]` is unchanged). Select with `--set env.id=intersection-random-spawn-modular-reward-v0` |
| `env.initial_vehicle_count`, `env.spawn_probability` | `10`, `0.6` | traffic density |
| `env.collision_reward`, `env.high_speed_reward`, `env.arrived_reward` | `-5`, `1`, `1` | reward weights |
| `env.reward_speed_range`, `env.normalize_reward` | `[7, 9]`, `false` | speed range mapped to [0, 1] for the speed reward; map the total from `[collision, arrived]` to `[0, 1]` |
| `env.proximity_reward.{enabled,weight,reference_speed_mps,decay_distance_m}` | `false`, `0.1`, `5.0`, `5.0` | optional closing-speed proximity penalty (modular-reward env only, off by default); see [REWARDS.MD](REWARDS.MD) |
| `env.reward_time_scaling` | `false` | multiply the per-step reward terms (speed, proximity) by `1/policy_frequency` (modular-reward env only); see [REWARDS.MD](REWARDS.MD) |
| `agent.gamma` | `0.95` | discount factor |
| `agent.optimizer.lr` | `5e-4` | learning rate |
| `agent.exploration.tau` | `15000` | ε-greedy decay time constant (in steps) |
| `agent.device` | `cuda:best` | `cpu` to force CPU |
| `evaluate.episodes`, `evaluate.seed_base` | `1000`, `0` | evaluation size and first seed (episode *i* uses seed `seed_base + i`) |
| `evaluate.demo_episodes` | `10` | number of demo videos |

## Commands

### Train: `python -m src.train.train`

Trains, then (by default) evaluates `checkpoint-final.tar` with `evaluate.json` settings and records demo videos, all
under `runs/training/<timestamp>_<description>/`.

| Option | Meaning |
|---|---|
| `--episodes N` | training episodes (default 10000) |
| `--seed S` | seed for env, `random`, `numpy`, `torch` (default 0) |
| `--init-from CKPT` | warm-start from a checkpoint (weights + optimizer state) |
| `--display` | show the simulation while training (slow) |
| `--no-evaluate`, `--no-demo` | skip the end-of-training evaluation / videos |
| `--config FILE`, `--set K=V` | config overrides (see above) |

Run folder: `config.json`, `episodes.csv`, `training_progress.html` (auto-refreshes), `checkpoint-*.tar`, TensorBoard
`events.*` (`tensorboard --logdir runs/training`), `evaluation/`, `videos/`.

### Train a continuous agent: `python -m src.train.train_continuous --algo sac|td3|ppo_v3|ppo_v4`

SAC / TD3 / PPO (Stable-Baselines3) on the same ego-attention encoder. The action `u ∈ [−1, 1]` sets the ego's target
speed `(u + 1) · 4.5` m/s (−1 → 0, 0 → 4.5, +1 → 9), tracked by the same controller as the DQN's ego. Afterwards
(by default) `checkpoint-final.zip` is evaluated with `evaluate.json` settings, like the DQN.

| Option | Meaning |
|---|---|
| `--algo A` | required: a profile, `sac`, `td3`, `ppo_v3` or `ppo_v4` |
| `--steps N` | environment steps (default `train.total_timesteps` = 300 000) |
| `--seed S` | seed for `random`, `numpy`, `torch`, SB3 and the envs (env *i* gets `S + i`) (default 0) |
| `--n-envs N` | parallel envs (profile: 1 for SAC/TD3, 16 subprocess envs for PPO) |
| `--device D` | `auto` (GPU if available; SAC/TD3 default), `cpu` (PPO default), `cuda` |
| `--torch-threads N` | limit torch CPU threads (for several runs at once) |
| `--init-from CKPT` | warm-start from a `.zip` of the same algorithm (step counter continues; `--steps` is added to it; hyperparameters come from the checkpoint, see the recipe below) |
| `--out DIR` | run folder (default `runs/training/<timestamp>_<profile>_<description>_seed-<NN>/`) |
| `--no-evaluate` | skip the end-of-training evaluation |
| `--config FILE`, `--set K=V` | config overrides (after the profile) |

`train.*` keys: `total_timesteps`, `seed`, `vec_env` (`dummy` / `subproc`), `eval_interval` (10 000 steps),
`eval_episodes` (100), `eval_seed_base` (10 000: development seeds, disjoint from the final evaluation's 0..999),
`checkpoint_interval` (50 000), `plot_interval`, `evaluate_on_end`.

Run folder: `config.json`, `manifest.json` (git commit + dirty flag, package versions, device, seed, steps, wall time),
`episodes.csv` (per training episode: outcome, reward and each reward component, mean speed and target speed,
`mean_abs_du` = action chatter, `saturation` = share of |u| ≥ 0.99), `eval_curve.csv` (deterministic evaluation every
`eval_interval` steps), `training_progress.html`, `tb/` (TensorBoard: SB3 losses / entropy, `episode/*`, `eval/*`),
`checkpoint-<steps>.zip`, `checkpoint-best.zip` (best `eval_curve` return), `checkpoint-final.zip` (each with `.sha256`),
`evaluation/`, `videos/` (demo episodes on seeds `evaluate.seed_base + i`; skip with `--no-demo`). The debug trace
doesn't support continuous agents yet.

PPO runs (`agent.algo` = `ppo`, so `ppo_v3`, `ppo_v4`) also write `ppo_diagnostics.csv`, one row per rollout, and the
same values to TensorBoard as `diag/*`:

| Column | Meaning |
|---|---|
| `saturation_frac`, `sat_high_frac` | share of the rollout's actions with \|clip(u)\| ≥ 0.99, and with clip(u) ≥ 0.99 (v_ref ≥ 8.96 m/s) |
| `mean_action_mean`, `mean_action_std` | mean / std of the policy *mean* over the rollout's observations |
| `pre_tanh_abs_mean` | mean \|`action_net` output\| (before the tanh; for `MlpPolicy` it is the mean itself) |
| `policy_std` | exp(log_std) |
| `epochs_completed` | optimizer steps of the update on this rollout / minibatches per epoch; below `n_epochs` means `target_kl` stopped it |
| `approx_kl`, `clip_fraction`, `explained_variance`, `std`, `learning_rate`, `*_loss` | SB3's `train/*` of the update on this rollout |

For `ppo_v3` the columns above are computed on the executed action `tanh(z)` (`mean_action_*` on `tanh(μ)`,
`pre_tanh_abs_mean` = mean \|μ\|), and these are added:

| Column | Meaning |
|---|---|
| `latent_mu_mean`, `_std`, `_min`, `_max`, `latent_mu_gt3_frac` | latent mean μ over the rollout's states; share with \|μ\| > 3 (pre-squash saturation, tanh(3) = 0.995) |
| `det_action_mean`, `_std`, `det_action_sat_frac` | deterministic action tanh(μ); share with \|a\| > 0.99 |
| `sampled_action_mean`, `_std`, `sampled_action_sat_frac` | executed (sampled) actions tanh(z); share with \|a\| > 0.99 |
| `sampled_action_gt0999_count`, `sampled_action_at_bound_count` | executed actions with \|a\| > 0.999, and exactly ±1 in float32 (\|z\| > ~9) |
| `latent_sigma` | exp(log_std) of the latent Gaussian |
| `entropy_estimate` | −`entropy_loss`: mean one-sample estimate of the squashed-action entropy H(z) + E[log(1 − tanh²z)] |
| `actor_grad_norm`, `actor_grad_norm_max` | mean / max over the update's optimizer steps of the actor's gradient norm (after SB3's global `max_grad_norm` clip) |
| `nonfinite_old_log_prob`, `nonfinite_log_prob`, `nonfinite_ratio`, `nonfinite_grad_steps` | numerical health: non-finite values in the buffer, in every minibatch of the update, in the updated policy's ratio on the rollout, and optimizer steps with a non-finite gradient (should all be 0) |
| `post_update_ratio_max_dev` | max \|ratio − 1\| of the updated policy on the whole rollout |

There is no inverse-tanh clamp counter: the latent is stored, so `atanh` is never taken.

`ppo_v4` has all `ppo_v3` columns (`latent_sigma` and `policy_std` = mean σ(s) over the rollout's states; `std` is
`nan`) plus, for the policy that collected the rollout:

| Column | Meaning |
|---|---|
| `mu_*`, `log_std_*`, `std_*`, `action_*` (`mean`, `median`, `p10`, `p90`) | per-observation latent mean μ(s), clamped log σ(s), σ(s) and executed action tanh(z) over the rollout's states |
| `log_std_min`, `log_std_max` | range of log σ(s) over the rollout's states |
| `action_sat095_frac` | share of executed actions with \|a\| > 0.95 |
| `log_std_clamped_frac` | share of states whose raw log-std head output is outside `log_std_bounds` (the clamp is active, zero gradient) |
| `nonfinite_mu`, `nonfinite_log_std`, `nonfinite_action` | non-finite counts (should be 0) |
| `probe_std_min`, `probe_std_max`, `probe_std_ratio` | σ(s) on 28 fixed probe states (seeds 0–3; constant u = 0 at steps 0/3/6/9, u = +1 at steps 2/4, u = −1 at step 5): min, max, max/min |

`state_probe_std.csv` holds σ(s) of every probe state (one column per probe label) for every rollout. The probe
episodes are generated once at the start of training, with the global RNG states restored afterwards.

In TensorBoard, SB3 logs `train/*` (and `diag/epochs_completed`) one rollout later than the rollout they belong to.

### Training matrix: `python -m src.train.run_matrix`

Runs `train_continuous` for every (profile, seed) as parallel processes, each with its own log. Run folders are named
`<profile>_<description>_seed-<NN>`, e.g. `ppo_v3_Improving_PPO_seed-01` (`description` from `train.json`). The run
names are saved in `matrix.json`, so `--resume` finds the runs even if `train.json` changed since.

| Option | Meaning |
|---|---|
| `--algos A [A ...]`, `--seeds 1-5` (or `1 2 5`) | the matrix (`--algos` takes profile names, e.g. `ppo_v3`) |
| `--steps N` | steps per run (default: the profile's) |
| `--max-parallel K` | runs at the same time (default 1). PPO already uses 16 env processes per run; SAC / TD3 (1 env each) can run several in parallel, e.g. `--max-parallel 3` |
| `--torch-threads N` | torch / OpenMP threads per run (default CPU count / K, at most 4). When running several matrices at once, set it explicitly: the default only knows about its own matrix |
| `--set K=V` | passed to every run; the key must exist in every chosen profile |
| `--out DIR`, `--name NAME` | matrix folder (default `runs/matrix/<timestamp>_<NAME>/`, NAME = `description` from `train.json`) |
| `--resume DIR` | rerun what didn't finish, with the saved arguments; finished runs are skipped, unfinished ones renamed `<run>.incomplete-<k>` (never deleted) |
| `--dry-run` | print the commands only |

Matrix folder: one run folder and one `.log` per job, `matrix.json` (arguments), `matrix_summary.csv` (status and final
evaluation per run), `matrix_summary.json` (mean ± std over seeds per profile).

### Evaluate: `python -m src.evaluate.evaluate`

One of `--reference`, `--checkpoint CKPT` or `--policy random` is required. Seeded, so the same command always gives the
same numbers.

| Option | Meaning |
|---|---|
| `--reference` | the reference model `src/models/checkpoints/exp7_reference.tar` |
| `--checkpoint CKPT` | any checkpoint: `.tar` (DQN) or `.zip` (SAC / TD3 / PPO; the profile is read from the run's `config.json`) |
| `--policy random` | uniform-random baseline (with `--algo sac`: uniform-random continuous action) |
| `--algo A` | algorithm profile, if it can't be read from the checkpoint's run folder |
| `--episodes N`, `--seed-base S` | number of episodes (default 1000), first seed (default 0) |
| `--random-spawn` | random entry arm instead of south |
| `--policy-frequency HZ` | shortcut for `--set env.policy_frequency=HZ` |
| `--verbose` | print every episode |
| `--out DIR` | output folder (default `runs/evaluations/<timestamp>_<checkpoint name>/`) |
| `--config FILE`, `--set K=V` | config overrides |

Output: `episodes.csv` (one row per episode), `summary.json` (overall, per destination, per entry), `config.json`.

### Demo videos: `python -m src.visualize.demo`

MP4s, 1200×600: the scene with the attention lines (one colour per head, width = weight) on the left; on the right the
Q-value strips (DQN) or, for SAC / TD3 / PPO, a time plot of the policy's reference speed and the ego's actual speed
over the episode (with the DQN's three levels 0 / 4.5 / 9 m/s as faint guides, and a live readout of t, v_ref, v, u).
Videos recorded with `SDL_VIDEODRIVER=dummy` (as in the tests) are black; record with a display (`xvfb-run -a` works).

**Reward timeline (SAC / TD3 / PPO).** The right-hand panel is split: the speed plot on top, below it on the **same time
axis** (same pixels, same cursor) the reward plot: each continuous weighted term (speed term, proximity penalty if the
env has it), the total reward the env returned (grey), and the **realized discounted return-to-go** `G_t` (thick
purple; `G_k = r_k + γ·G_{k+1}`, `G_T = 0`); collision / arrival are markers on the last step. Samples sit at the *end*
of each policy step. Curves are faded where they are still in the future of the cursor. The y axis is symmetric-log
(linear within ±0.1; tick labels are real values) so a −5 collision does not flatten the ~0.1 terms. `G_t` is the
observed finite-episode return, with no critic bootstrap and no entropy term: after a timeout it is not a SAC Q-value.

Because `G_t` needs the future, each continuous episode is run twice: a trace pass (no video) records actions and
rewards, then the same seed is replayed with those actions while recording. A replay that differs from the trace is
discarded with a warning. Unseeded episodes get an explicit random seed (printed). `γ` is the trained run's
`agent.hyperparameters.gamma` (its `config.json` next to the `.zip`), else the profile's / the loaded model's, or `--gamma`. To see the
components use the modular reward env:

```
python -m src.visualize.demo --checkpoint runs/training/<sac run>/checkpoint-final.zip --episodes 3 --seed-base 0 \
    --set env.id=intersection-random-spawn-modular-reward-v0 --set env.proximity_reward.enabled=true
```

With the default env id only the total and `G_t` are drawn. DQN videos and the live viewer are unchanged (the viewer
shows speed only: future rewards are unknown while driving).

| Option | Meaning |
|---|---|
| `--checkpoint CKPT` | `.tar` or `.zip` (default: the reference model) |
| `--algo A` | only if the algorithm can't be read from the checkpoint's run folder |
| `--episodes N` | default 10 |
| `--seed-base S` | seed the episodes (default unseeded: different every time) |
| `--random-spawn` | random entry arm |
| `--gamma G` | discount of the return-to-go plot (continuous agents; default: the trained run's) |
| `--out DIR` | default `runs/demos/<timestamp>_<checkpoint name>/`; existing files are never deleted |
| `--set K=V` | config overrides |

### Live viewer: `python -m src.visualize.viewer`

Pygame window with the attention overlay. Same options as the demo, without `--out` (default 3 episodes).

### Behaviour metrics: `python -m src.evaluate.behaviour`

`--reference` or `--checkpoint CKPT` (`.tar` / `.zip`), `--episodes N` (300), `--seed-base S` (0), `--out DIR`.
Runs seeded episodes and records the reference speed at every decision and the ego speed at 15 Hz. Reports the
reference-speed histogram, % of decisions at the DQN's three levels, reference changes per episode, saturation,
|acceleration| and |jerk| RMS / P95 / P99, hard-braking share, mean speed, time to arrive → `behaviour.json`,
`behaviour.npz`.

### Step-1 report data: `python -m src.evaluate.step1_report`

`--matrix DIR` (a `run_matrix` folder), `--dqn-eval DIR`, `--dqn-dev-eval DIR`, `--dqn-behaviour DIR`, `--out DIR`.
Computes the behaviour metrics of every run's final checkpoint (cached in `<run>/behaviour/`) and writes
`results.json` and the figures `learning_curves.png`, `final_outcomes.png`, `ref_speed_hist.png`,
`speed_traces.png`.

### Architecture audit: `python -m src.debug.architecture_audit`

Builds `ppo_v3`, `ppo_v4` and `sac` (or `--algos ...`) from their profiles on CPU, exactly as training does, and
prints the model / policy / distribution classes, every encoder object (`id()`, roles), actor and critic parameter
counts by component, and the unique online trainable total (de-duplicated by tensor identity, checked against the
optimizers). For SAC the twin Q heads, the target critic (not optimized) and `log_ent_coef` are listed separately.
`--json FILE` also writes the results. Nothing is trained or saved.

### State-dependent std probe: `python -m src.debug.std_probe --algo ppo_v4 --checkpoint CKPT.zip`

μ(s), σ(s) and tanh(μ) of a `ppo_v3` / `ppo_v4` checkpoint on the 28 fixed probe states (the ones the `ppo_v4`
training callback tracks), then mean / median / p10 / p90 of μ, log σ, σ and the action over every observation of
`--episodes N` (default 10) deterministic episodes on seeds `--seed-base + i` (default 10 000). Read-only.

### Debug trace: `python -m src.debug.trace --seed S`

Step-by-step table of one episode: action, Q-values, reward, three most-attended vehicles.
Options: `--checkpoint CKPT`, `--random-spawn`, `--out FILE.npz` (save all arrays), `--set K=V`.

## Recipes

**Try a variant of a continuous-agent configuration** (e.g. PPO). Either edit the profile and set `description` /
`notes` in `src/train/train.json`, then simply run
`nohup python -m src.train.run_matrix --algos ppo_v3 --seeds 1-3 > runs/matrix.log 2>&1 &`,
or leave the JSON files alone and pass every change as `--set`, including the label:

```bash
# 1. smoke check: one seed, 25k steps, no demo videos
OMP_NUM_THREADS=5 MKL_NUM_THREADS=5 python -m src.train.train_continuous --algo ppo_v3 --seed 1 --steps 25000 \
    --torch-threads 5 --no-demo \
    --set agent.learning_rate_schedule.final=1e-4 \
    --set description=constlr --set notes="constant LR 1e-4" \
    --out runs/training/smoke_ppo_v3_constlr_seed-01

# 2. full comparison: 3 seeds, 300k steps each, one run at a time (PPO uses 16 env workers per run)
nohup python -m src.train.run_matrix --algos ppo_v3 --seeds 1-3 --max-parallel 1 --torch-threads 5 \
    --set agent.learning_rate_schedule.final=1e-4 \
    --set description=constlr --set notes="constant LR 1e-4" > runs/ppo_v3_constlr_matrix.log 2>&1 &

# 3. follow it
tensorboard --logdir runs/matrix --port 6006       # http://localhost:6006
```

- Any existing key can be changed this way, e.g. `--set agent.hyperparameters.target_kl=null`,
  `--set agent.hyperparameters.batch_size=2048`, `--set agent.n_envs=16`, `--set agent.policy.log_std_init=-0.5`.
  A key that isn't in the profile is an error (to add one, add it to the JSON).
- Change `description` for every new variant; otherwise its folders get the same names as the previous experiment's.
- The resolved settings, including `notes`, are saved in each run's `config.json`, so a variant can be reproduced from
  its run folder.
- A variant you keep using should become its own profile: copy `src/train/algos/<profile>.json` to a new name.
- Before raising `agent.n_envs` or `--max-parallel`, check `documentation/MACHINE_COMPUTE_LIMITS.md` (at most about 30
  busy threads in total; each PPO run uses `n_envs` env workers plus its torch threads).

**Evaluate and record videos at 5 Hz with a model trained at 1 Hz** (the zero-shot test from experiment 8):

```bash
CKPT=runs/training/<your run>/checkpoint-final.tar      # or use --reference instead of --checkpoint
python -m src.evaluate.evaluate --checkpoint $CKPT --policy-frequency 5
python -m src.visualize.demo    --checkpoint $CKPT --set env.policy_frequency=5 --episodes 10 --seed-base 0
python -m src.visualize.viewer  --checkpoint $CKPT --set env.policy_frequency=5
```

`env.duration` stays 13 s, so a 5 Hz episode has 65 decisions. Compare against the same command without the frequency
option (1 Hz) on the same seeds. Compare arrive / crash / stall, **not** average reward: at 5 Hz the per-step
speed reward is collected 5× as often, so returns are about 5× larger. Note: experiment 8's 5 Hz numbers came from a **4-agent** multi-agent setup, which
this codebase doesn't include. These commands are the single-agent equivalent.

**Train at 5 Hz** (earlier attempts: `documentation/archive/HighLevelDepiction.md`):

```bash
python -m src.train.train --set env.policy_frequency=5 --set agent.gamma=0.99 --set env.high_speed_reward=0.5 \
                          --set description=train_5hz
```

γ 0.99 at 5 Hz discounts over the same horizon in seconds as γ 0.95 at 1 Hz. The high-speed reward is collected 5×
as often, so it usually needs scaling down.

**Fine-tune from an existing model**:

```bash
python -m src.train.train --init-from src/models/checkpoints/exp7_reference.tar --episodes 2000 \
                          --set agent.optimizer.lr=5e-5 --set agent.exploration.temperature=0.05
```

**Warm-start a continuous agent (SAC / TD3 / PPO) from an earlier run**. `run_matrix` has no warm-start option, so
start one run per seed with `train_continuous --init-from`:

```bash
nohup python -m src.train.train_continuous --algo ppo_v3 --seed 1 --torch-threads 4 \
    --init-from runs/matrix/<matrix>/<run>_seed-01/checkpoint-final.zip \
    --steps 500000 \
    --set description=ppo_v3_warmstart --set notes="warm start from <matrix> seed 1" \
    > runs/ppo_v3_warmstart_seed-01.log 2>&1 &
```

- `--steps N` counts *additional* steps: the step counter continues from the checkpoint (1M + 500k = 1.5M). Without
  it, the profile's `train.total_timesteps` is added.
- The hyperparameters (learning rate, `target_kl`, `clip_range`, …), the policy class and the optimizer state come
  from the checkpoint. The profile's values and `--set agent.hyperparameters...` only end up in `config.json`; they
  don't change the training.
- `--seed` reseeds the envs and RNGs; it doesn't pick the checkpoint (change the `seed-NN` in the path for that).
- `checkpoint-<steps>.zip` or `checkpoint-best.zip` of a run work as well as `checkpoint-final.zip`.

**Check what's running** (before starting a new run, see `documentation/MACHINE_COMPUTE_LIMITS.md`):

```bash
ps -eo pid,etime,cmd | grep -E "train_continuous|run_matrix" | grep -v grep   # training jobs; no output = none
tail -3 runs/training/<run>/eval_curve.csv       # progress: last evaluations (every train.eval_interval steps)
tail -f runs/<name>.log                          # live log (Ctrl+C stops watching, not the run)
ps -eo pcpu,cmd --sort=-pcpu | head              # busiest processes
free -h                                          # a PPO run needs about 6.5 GiB available
```

`etime` is the elapsed time; the `--out` path in each command is the run folder. `eval_curve.csv` columns: timesteps,
wall time, episodes, arrived %, crashed %, stalled %, average reward. To stop a run: `kill <pid>`. For a matrix, kill
its `run_matrix` process too, or it starts the next seed.

**Random-spawn evaluation (all four entries)**: `python -m src.evaluate.evaluate --reference --random-spawn`.
`summary.json` then also breaks results down per entry.
