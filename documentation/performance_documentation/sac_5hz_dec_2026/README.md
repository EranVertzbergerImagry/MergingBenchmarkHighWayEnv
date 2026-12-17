# SAC at 5 Hz: Stages 1–3 (December 2026)

Branch `optimizing-SAC`, code revision `a2df02d` (the user's docs-move commit, made while the runs were in progress; the runs started from `f64cecc`'s tree plus my changes) **plus uncommitted changes** (nothing committed, per the plan's guardrails; see "Code changes"). Every run's `manifest.json` records the commit and `dirty: true`.
Plan: `Download SAC Experiment Plan.md`. Figures and CSVs: `figures/`. Raw runs: `runs/training/sac_5hz_gamma095_300k`, `…_600k`, `sac_5hz_gamma09898` (git-ignored).

## TL;DR

| | 1 Hz, γ=0.95 (2 seeds, 300k) | **A**: 5 Hz, γ=0.95 (3 seeds, 600k) | **B**: 5 Hz, γ=0.9898 (3 seeds, 600k) |
|---|---|---|---|
| Collision, 100-ep dev eval, last window (mean of 3 seeds) | 12.5 % (200–300k) | 21.5 % (500–600k) | 19.4 % (500–600k) |
| Arrival, same | 81.1 % | 78.1 % | 80.0 % |
| Stall, same | 6.4 % | 0.4 % | 0.6 % |
| Collision, final 1000-ep eval (seeds 0–999) | 10.6 % | 29.1 % | 26.5 % |
| Arrival, final 1000-ep eval | 80.2 % | 70.7 % | 73.2 % |
| Mean speed, eval episodes [m/s] | – (≈7.3 in training) | 8.6 | 8.5 |

* **Raising the policy frequency to 5 Hz did not improve driving outcomes.** It removes stalling almost entirely but roughly doubles collisions versus 1 Hz, at equal environment steps and at equal simulated time (5 Hz has seen 5× less simulated time per step; the time-matched budget is ≈1.5M steps, which I did *not* run).
* 5 Hz converges (plateau) after ≈250–300k steps; 300→600k adds only ≈ +1 pt arrival / −1 pt collisions.
* **B (time-consistent γ=0.9898) is slightly better than A**: ≈ +1.9 pt arrival, −2.1 pt collisions at 500–600k, +2.5 / −2.6 on the 1000-ep eval, with all three seeds improving on the 300–600k slope. The size is comparable to the noise (see caveats); B is also somewhat less smooth (|accel| 0.34 vs 0.28 m/s²).
* I did **not** run the 1M extension (Stage 2's optional second step): improvement at 600k is marginal (see decision below).

## Code changes (all uncommitted, for review)

* `src/train/sb3_callbacks.py`, `src/evaluate/evaluate.py`: `run_evaluation(..., detail=True)` adds per-episode `duration_s`, `mean_speed`, `mean_abs_acc`, `max_decel`, `max_acc`, `mean_abs_du_target`; `PeriodicEvalCallback` writes them to `eval_episodes.csv` (additional file; `eval_curve.csv` and the rollout are unchanged). Default `detail=False`.
* `src/train/train_continuous.py`: saves `replay_buffer-final.pkl` for off-policy runs and restores it on `--init-from` when it sits beside the checkpoint. (Checkpoints did not contain the buffer before.) Not done for the intermediate 50k-step checkpoints.
* New: `experiments_config/sac_5hz_gamma095_300k.json`, `experiments_config/sac_5hz_gamma09898.json` (partial configs; baseline JSON untouched), `src/evaluate/sac_5hz_report.py`, `src/evaluate/sac_5hz_stages_report.py`.
* `pytest`: 237 passed, 1 skipped. Goldens unchanged.
* I restarted the first launch of Stage 1 ~15 min in to add buffer saving (same seeds/config; the discarded partial runs were deleted).

## Verification of 5 Hz timing (plan §"Configuration")

* `policy_frequency=5`, `simulation_frequency=15` → `frames = 15 // 5 = 3` simulation steps per decision (checked: 49 decisions ↔ 147 simulation steps ↔ 9.8 s).
* `action_type.act` is called on the first frame of each decision; the ego controller (`MDPVehicle` subclass) tracks the target between decisions, so the target speed is held for 0.2 s.
* `env.time += 1/policy_frequency` per step; truncation at `time >= duration (13 s)`. A pure stall episode lasts **66 decisions = 13.2 s**, not 65, because 13 × 0.2 accumulates to 12.999…; at 1 Hz it is exactly 13. Minor, not changed.
* Time-step-dependent semantics (not modified): `high_speed_reward` (≤1) is paid **every decision step** ⇒ 5× more per simulated second; `collision_reward −5` and `arrived_reward +1` are one-off. So at 5 Hz the speed reward dominates relative to the collision penalty (a full episode ≈ 8 s × 5 × ≈0.8 ≈ 32 vs. ≈ 6 at 1 Hz); this changes the effective trade-off between speed and safety, **not only the discounting**. This is likely the main reason 5 Hz collides more (the agent drives faster: 8.6 vs ≈7.3 m/s). No change in observations or other dynamics.
* Episode-level chatter metrics are per decision, so `mean_abs_du` is not comparable across frequencies in absolute terms.

## Stage 1: 5 Hz, γ=0.95, 300k steps, seeds 1–3

Config = 1 Hz `sac` profile with `env.policy_frequency=5` only (`config.json` in each run). Eval every 10k steps, 100 episodes, seeds 10000–10099 (same as baseline), deterministic policy; checkpoints every 50k.

Last five evals (260–300k), mean per seed:

| seed | return | arrival | collision | stall |
|---|---|---|---|---|
| 1 | 32.2 | 78.0 | 21.0 | 1.0 |
| 2 | 32.0 | 77.0 | 23.0 | 0.0 |
| 3 | 31.8 | 75.6 | 24.4 | 0.0 |
| 1 Hz seed 1 / 2 (baseline) | 6.3 / 6.1 | 81.0 / 80.4 | 11.8 / 14.0 | 7.2 / 5.6 |

* Learning: eval return jumps within the first 20k steps (≈32, driven by the per-step speed reward), then is flat; collisions fall from ≈31 % (10–60k) to ≈23 % (200–300k); arrival rises from ≈68 % to ≈77 %.
* 100–200k vs 200–300k (mean of 10 evals; `figures/interval_comparison.csv`): arrival 74.7 → 76.9 (+2.2), collision 25.1 → 22.8 (−2.3), stall ≈0. Seed 3's slope in the second window is negative, so the trend is not uniform. Single-window differences of 2 pt are of the order of the evaluation noise (100 eps: SE ≈ 4 pt for one eval; the same 100 seeds are re-used each time, so successive evals are correlated).
* Final 1000-episode evaluation (seeds 0–999): arrival 72.4 / 71.8 / 69.3 %, collision 27.3 / 27.9 / 30.4 %. These seeds are harder than the dev seeds for 5 Hz (1 Hz: 10.6 % collision on the same 1000 seeds vs 12.5 % on dev, so it's not a generic seed effect).
* Between-seed spread is small (≈±1.5 pt), so the 5 Hz–1 Hz gap (≈10 pt collisions) is not a seed artifact (but the baseline has only 2 seeds).
* Smoothness (training, last 100k): mean |Δu| per decision 0.167 (5 Hz) vs 0.310 (1 Hz); saturation (|u|≥0.99) 3.6 % vs 8 %. Evaluation: mean |accel| 0.27–0.32 m/s², worst decel ≈2.3–2.6 m/s², mean |Δtarget speed| ≈0.05–0.07 m/s per decision. No abrupt-braking or oscillation patterns (`figures/stage1_eval_detail_5hz.png`). Baseline acceleration was not logged (no such data for 1 Hz runs), so the smoothness comparison across frequencies is limited to the per-decision chatter numbers above.
* Learning diagnostics (`figures/sac_diagnostics.png`): actor loss, critic loss and entropy coefficient are all stationary after ≈100k steps (ent_coef ≈0.21); no sign of divergence.

## Stage 2: continue A to 600k steps (γ=0.95)

Resumed from each seed's 300k `checkpoint-final.zip` with weights, optimizer states, entropy coefficient **and the replay buffer (300 000 transitions, confirmed in the logs)** restored. Not restored: environment/RNG state; the continuation re-seeds with the same seed, so the first training episodes of the second half reuse traffic seeds from the first. It is a continuation of the learner, not a bit-exact continuation of the run. The 300k point is seen in the learning curves as a tiny step in ent_coef.

| window | arrival | collision | stall |
|---|---|---|---|
| 100–200k | 74.7 | 25.1 | 0.2 |
| 200–300k | 76.9 | 22.8 | 0.3 |
| 300–400k | 77.2 | 22.5 | 0.3 |
| 400–500k | 77.0 | 22.7 | 0.3 |
| 500–600k | 78.1 | 21.5 | 0.4 |

Per-seed slopes over 300–600k (pts per 100k, arrival / collision): seed 1 0.0/0.0, seed 2 +0.3/−0.4, seed 3 +1.1/−1.1. Final 1000-ep: arrival 70.7 %, collision 29.1 % (mean of seeds; vs 71.2/28.5 % at 300k, i.e. unchanged).

**Convergence assessment:** the curve has plateaued; the 200–600k gain is ≈1 pt (within noise), and the 1000-episode evaluation did not move. **Decision: stop at 600k; 1M not run** (a 1M extension would take ≈6 more hours for an expected ≈ ≤1 pt). It can be run on request: the 600k runs saved the replay buffer for the resume.

## Stage 3: γ = 0.9898 (= 0.95^(1/5)), from scratch to 600k, seeds 1–3

Only γ and the (separate) config file differ from A; everything else identical. Run in parallel with Stage 2 and evaluated at the same budget (600k) as A.

| window | A arr / crash | B arr / crash |
|---|---|---|
| 200–300k | 76.9 / 22.8 | 78.1 / 21.0 |
| 300–400k | 77.2 / 22.5 | 78.9 / 20.7 |
| 400–500k | 77.0 / 22.7 | 79.0 / 20.3 |
| 500–600k | 78.1 / 21.5 | 80.0 / 19.4 |

* B is ahead of A in every window ≥200k (+1.2 to +2.0 pt arrival), but in 100–200k they are equal (74.2 vs 74.7). Convergence speed is therefore not faster. Per-seed 300–600k slope: B improves on all three seeds (+0.9, +0.0, +0.65 arrival pts per 100k).
* Final 1000-ep: B arrival 72.9 / 72.2 / 74.5 %, collision 27.1 / 27.1 / 25.2 % (A: 70.9 / 71.6 / 69.7 %, 28.9 / 28.3 / 30.2 %). Mean difference +2.5 arrival / −2.6 collision pts; every B seed beats the A mean.
* Reward: 31.4 vs 30.9 on the 1000-ep eval (same per-step reward, so comparable between A and B).
* Smoothness: B is less smooth: mean |accel| 0.34 vs 0.28 m/s², max decel 2.7 vs 2.3 m/s², mean |Δtarget| 0.07 vs 0.05; mean speed 8.5 vs 8.6 m/s. Training chatter equal (0.170 vs 0.167).
* Critic loss is ≈2–3× larger and actor loss lower (Q-values larger at higher γ), as expected.
* As the plan notes, a time-consistent γ does not fix the 5× per-step speed reward; B still collides ≈2× more than 1 Hz.

## Caveats

* Statistical power is low: 3 seeds (1 Hz: 2), 100 dev episodes per eval on a **fixed** seed set; the A–B difference (≈2 pt) is about 1–2 standard errors on a pooled basis. Treat B > A as suggestive, not established.
* The 1 Hz baseline has only 300k steps and 2 seeds, and no acceleration logging. Its evaluation protocol is the same (seeds 10000+, 100 episodes, deterministic) so outcome rates are comparable; returns are not.
* Time-matched comparison (1.5M 5 Hz steps) not run.
* A 5 Hz-trained policy is also different in what a "step" means for the observation→action loop; no other time-dependent logic found.

## Recommendation

Do not adopt 5 Hz with the current reward: it removes stalling but doubles collisions at any budget tested. The most informative next experiment is **5 Hz with the per-step speed reward rescaled by 1/5 (high_speed_reward 0.2) and γ=0.9898**, which keeps the speed-vs-collision trade-off physically equivalent to 1 Hz (3 seeds, 300k–600k steps, same evaluation). This changes the reward function, so it needs your approval; the γ-only change (B) is a small gain and keeps the extra 5 Hz benefit (no stalls) only at a collision cost.
