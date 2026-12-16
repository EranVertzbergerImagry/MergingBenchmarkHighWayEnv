# PPO optimization episode (Nov 30 – Dec 15, 2026)

Branch `Towards_a_Continuous_model`. Goal: make a PPO agent that controls the ego's **target speed** (continuous
`ContinuousSpeedAction`, 0–9 m/s) cross the unsignalized intersection, and compare it with the DQN reference
(7 % crash / 63 % arrive) and SAC (Stage B: ~80 % arrive / 9–12 % crash).
This document lists every modification made to PPO, in the order they were tried, with the measured result of each.

Source runs: `runs/matrix/*` (3-seed matrices, 300k–1M steps) and `runs/training/*` (single-run continuations to 2M / 3M).

> **Profiles removed.** After this episode only `ppo_v3` and `ppo_v4` were kept. The earlier profiles `ppo` (plain Gaussian,
> stages S0) and `ppo_v2` (`BoundedMeanPolicy`, stages S1–S3), and the `BoundedMeanPolicy` class, were deleted from `src/`.
> Stages S0–S3 are therefore kept as history only; to rerun them, check out commit `7913c35` (the last commit that has them).
> Checkpoints trained with `BoundedMeanPolicy` can no longer be loaded on this branch.

## TL;DR

- **No stage beat the baseline's arrival rate with a lower crash rate.** The baseline PPO "arrives 63.5 %" only because it
  collapsed to *always drive at 9 m/s*: 36.5 % crash, 0 % stall, and 3 seeds give the *same* numbers. Every change that made PPO
  actually react to traffic traded crashes for **stalls** (the ego brakes and never goes), mostly on the left turn.
- Removing the hard clip alone (S4) changed little. Raising `target_kl` to 0.005 (S5) is what cut crashes roughly in half (36 % → 18–20 %), with the squashed policy;
  arrivals dropped to 38–47 % because stalls rose to 36–42 %. Longer training (S7, S8) helped only slightly.
- Predicted (state-dependent) std plus 2M steps was the best result in this episode on arrivals (**59.1 % arrive / 33.1 % crash / 7.8 % stall**), but
  it is a single continuation run and the crash rate is back at the baseline's level.
- Reward is **not** a good ranking signal here: the always-9-m/s collapse has the highest mean reward (5.53) although it crashes 36.5 % of the time.

## How the numbers were measured

- Final evaluation: 1000 episodes per run from `evaluation/summary.json` (`matrix_summary.csv` for Stage B), ego enters at `o0`, destination drawn at random.
- **Stall** = episode ended by timeout (neither arrived nor crashed). **Mean reward** = `avg_reward` of those 1000 episodes (undiscounted return).
- Multi-seed rows are the mean over seeds; the per-seed `arrive/crash/stall` triples are in the last column.
- All PPO runs: ego-attention encoder (`EgoAttentionExtractor`, separate actor/critic encoders), `net_arch [64, 64]`, 16 envs, `gamma 0.95`, `gae_lambda 0.95`,
  `lr 1e-4`, 5 epochs, `ent_coef 0`, `vf_coef 0.5`, `max_grad_norm 0.5`, `log_std_init -1`, env action `ContinuousSpeedAction` target range [0, 9].
  Only the settings named in each stage changed.

## Results at a glance

| Stage | Seeds | Arrive % | Crash % | Stall % | Mean reward | per-seed arrive/crash/stall |
|---|---|---|---|---|---|---|
| **S0** Baseline: unbounded Gaussian + hard clip (300k) | 2 | 63.5 | 36.5 | 0.0 | 5.53 | 64/36/0; 64/36/0 |
| **S1** Bounded mean, clip 0.2, KL 0.015 (300k) | 3 | 55.7 | 27.1 | 17.2 | 4.75 | 54/24/22; 63/37/0; 50/20/30 |
| **S2** clip 0.05, KL 0.0005 (300k) | 3 | 60.0 | 37.6 | 2.3 | 2.92 | 60/38/3; 61/36/3; 59/39/2 |
| **S3** S2 settings, 1M steps | 3 | 63.5 | 36.5 | 0.0 | 5.53 | 64/36/0; 64/36/0; 64/36/0 |
| **S4** Squashed Gaussian (no clip), KL 0.0005, 1M | 3 | 58.9 | 36.0 | 5.1 | 4.44 | 61/37/3; 62/38/0; 54/33/12 |
| **S5** S4 + target_kl 0.005, 1M | 3 | 42.4 | 17.7 | 39.9 | 2.84 | 45/20/34; 41/16/43; 41/16/43 |
| **S6** S5 + n_steps 512 / batch 1024, 1M | 3 | 38.3 | 19.8 | 41.9 | 1.15 | 35/17/48; 45/24/30; 35/19/47 |
| **S7** S6 continued to 2M (from S6 seed 3) | 1 | 44.3 | 18.8 | 36.9 | 2.89 | – |
| **S8** S7 continued to 3M | 1 | 47.0 | 17.0 | 36.0 | 3.65 | – |
| **S9** v4: predicted std, batch 512, 1M | 3 | 40.4 | 17.5 | 42.1 | 2.14 | 44/20/36; 37/15/48; 40/18/42 |
| **S10** v4 continued to 2M (from S9 seed 3) | 1 | 59.1 | 33.1 | 7.8 | 4.52 | – |

![Outcomes by stage](figures/outcomes_by_stage.png)

![Evaluation during training, continued runs](figures/eval_curves_chains.png)

The curves are the 100-episode evaluations every 10k steps (so they are noisier than the 1000-episode table). The v3 chain is
S6 seed 3 → S7 → S8; the v4 chain is S9 seed 3 → S10.

## Stages

### S0 – Baseline (Stage B, 300k steps) — `runs/matrix/2026-11-30_18-52-51_stageB`
Plain SB3 PPO: unbounded Gaussian, samples hard-clipped to the action space, `clip_range 0.2`, no `target_kl`.
**63.5 % arrive / 36.5 % crash / 0 % stall, reward 5.53.** Both seeds are identical (and identical to TD3): the policy output saturates and
the ego always commands 9 m/s. This is the failure the rest of the episode tries to fix.

### S1 – Bounded mean, bigger steps limited (`ppo_v2`, Experiment 1) — `runs/matrix/2026-12-02_17-30-26_exp1_ppo_v2`
`BoundedMeanPolicy`: `tanh` on the Gaussian mean (so the mean cannot drift outside [-1, 1]), `target_kl 0.015`, `clip_range 0.2`, linear LR decay to 0, 300k steps.
**55.7 % arrive / 27.1 % crash / 17.2 % stall, reward 4.75** — very seed-dependent (seed 2 still collapsed to the 63/37/0 pattern; seed 3 stalled 30 %).
This is the first time PPO left "always 9 m/s".

### S2 – Smaller clipping range and tighter KL — `runs/matrix/2026-12-06_15-52-43_step1`
`clip_range 0.2 → 0.05`, `target_kl 0.015 → 0.0005`, constant LR 1e-4 (the recorded config of this matrix already has `final = initial = 1e-4`), 300k steps.
**60.0 / 37.6 / 2.3, reward 2.92.** Seeds agree with each other, but the policy is nearly the collapsed one again, with a low reward: the updates are so small the policy
barely moves (this is my reading; the S3 run's note says the intent was to regulate the step size with the PPO clip alone).

### S3 – Same settings, 1M steps — `runs/matrix/2026-12-07_12-54-40_Improving_PPO`
Same as S2, `total_timesteps 1,000,000`. **63.5 / 36.5 / 0, reward 5.53 for all three seeds** – full collapse to always 9 m/s again. More steps with a very small step size did not help.

### S4 – Remove the hard clipping: squashed Gaussian (`ppo_v3`, Experiment 2) — `runs/matrix/2026-12-07_19-57-12_exp2_ppo_v3`
`SquashedGaussianPPOPolicy`: `a = tanh(z)` with an unbounded latent mean and exact log-probs, so no sample is clipped on the way to `env.step`. Other settings as S3 (`clip 0.05`, `target_kl 0.0005`, `n_steps 256`, `batch 512`), 1M steps.
**58.9 / 36.0 / 5.1, reward 4.44.** Seeds 1–2 are still close to the collapsed behaviour; seed 3 has 12 % stall. Removing the clip alone does not unstick PPO; the `target_kl` is the limit.

### S5 – `target_kl` 0.0005 → 0.005 — `runs/matrix/2026-12-08_10-57-37_exp2_ppo_v3`
Everything else as S4. **42.4 / 17.7 / 39.9, reward 2.84.** The policy now actually learns to slow down: crashes drop by half in all three seeds, but stalls jump to 30–43 %.
Per destination (inferred as o1 = left turn, o2 = straight, o3 = right) seeds stall 79–90 % of left turns and 29–49 % of straight; right turns are fine (87–89 % arrive).

### S6 – Larger rollouts: `n_steps 256 → 512`, `batch 512 → 1024` — `runs/matrix/2026-12-08_18-25-24_exp2_ppo_v3`
**38.3 / 19.8 / 41.9, reward 1.15.** Slightly worse than S5 on average (seed 2 is the exception: 45 % arrive), and the mean reward is the lowest of the episode.
The profile `ppo_v3.json` was left at these values (commit `9c1ba32`), which is why two pinned tests about `n_steps 256 / target_kl 0.0005` now fail (see `PPO_V4_STATE_DEPENDENT_STD.md`).

### S7, S8 – Longer training: 2M and 3M steps — `runs/training/2026-12-09_11-31-50_…`, `runs/training/2026-12-10_14-37-52_…`
Continuation of S6 **seed 3** (`init_from` its `checkpoint-final.zip`), +1M each time.
- 2M: **44.3 / 18.8 / 36.9, reward 2.89.**
- 3M: **47.0 / 17.0 / 36.0, reward 3.65.** (This run also reduced batch size back to 512.)

The curves flatten after about 1.3M steps; the last 1.7M steps gain ~3 points of arrival. Per destination at 3M: left 10 % arrive / 81 % stall, straight 38 % / 33 % stall, right 87 % / 0 % stall.
*Caveat:* `runs/training/2026-12-10_10-11-32_…` (config batch 1024) and `…_14-37-52_…` (batch 512) produced bit-identical eval curves and summaries, so the batch-size change had no
observable effect here; I could not tell from the run folders why. Only the later run is used in the table.

### S9 – Predicted (state-dependent) std (`ppo_v4`, Experiment 3) — `runs/matrix/2026-12-14_17-11-20_ppo_v4_first_try`
`StateDependentStdSquashedGaussianPPOPolicy`: the std is a network output (like SAC) with `log_std_bounds [-5, 2]`, instead of a single learned state-independent `log_std`.
Settings: `n_steps 512`, `batch 512`, `target_kl 0.005`, `clip 0.05`, 1M steps. **40.4 / 17.5 / 42.1, reward 2.14.** At 1M this matches S5/S6 (40 vs 38–42 % arrive), i.e. the predicted std did not help by itself within the same budget.
It does log the std at probe states (`state_probe_std.csv`) for follow-up analysis.

### S10 – v4 continued to 2M — `runs/training/2026-12-15_09-46-17_ppo_v4_ppo_v4_first_try_seed-01`
Continuation of S9 **seed 3**. **59.1 / 33.1 / 7.8, reward 4.52.** Between ~1.4M and 1.6M steps the stall rate fell sharply (≈30 % → ≈10 %) and crashes rose (≈20 % → ≈33 %): the policy
learned to go, but also to take the gaps it cannot clear. Per destination: left 34 % arrive / 41 % crash / 24 % stall, straight 52 % / 47 % / 1 %, right 87 % / 13 % / 0 %.
This is the best arrival rate of the PPO variants that do react to traffic, with the same crash level as the collapsed baseline. A single seed, so treat it as a lead, not a conclusion.

## Demo videos

Demo clips written by each run's `demo_on_end` (seed-01 of each matrix, or the continuation run). They are the first two demo episodes of the run and were **not** hand-picked
by outcome, so a given clip may show an arrival, a crash or a stall.

| Stage | Change | Clip 1 | Clip 2 |
|---|---|---|---|
| S0 | Baseline | [episode 0](videos/S0_demo-episode-0.mp4) | [episode 1](videos/S0_demo-episode-1.mp4) |
| S1 | Bounded mean | [episode 0](videos/S1_demo-episode-0.mp4) | [episode 1](videos/S1_demo-episode-1.mp4) |
| S2 | clip 0.05 / KL 0.0005 | [episode 0](videos/S2_demo-episode-0.mp4) | [episode 1](videos/S2_demo-episode-1.mp4) |
| S3 | 1M steps | [episode 0](videos/S3_demo-episode-0.mp4) | [episode 1](videos/S3_demo-episode-1.mp4) |
| S4 | Squashed Gaussian | [episode 0](videos/S4_demo-episode-0.mp4) | [episode 1](videos/S4_demo-episode-1.mp4) |
| S5 | target_kl 0.005 | [episode 0](videos/S5_demo-episode-0.mp4) | [episode 1](videos/S5_demo-episode-1.mp4) |
| S6 | n_steps 512 / batch 1024 | [episode 0](videos/S6_demo-episode-0.mp4) | [episode 1](videos/S6_demo-episode-1.mp4) |
| S7 | 2M | [episode 0](videos/S7_demo-episode-0.mp4) | [episode 1](videos/S7_demo-episode-1.mp4) |
| S8 | 3M | [episode 0](videos/S8_demo-episode-0.mp4) | [episode 1](videos/S8_demo-episode-1.mp4) |
| S9 | v4 predicted std | [episode 0](videos/S9_demo-episode-0.mp4) | [episode 1](videos/S9_demo-episode-1.mp4) |
| S10 | v4 2M | [episode 0](videos/S10_demo-episode-0.mp4) | [episode 1](videos/S10_demo-episode-1.mp4) |

## Conclusions and open points

1. The largest single effect in the data was `target_kl`: at 0.0005 the policy stays near "always 9 m/s", at 0.005 it learns to slow down (S4 → S5). Clip range, the squash and rollout size showed smaller or inconsistent effects; I did not run ablations that isolate them.
2. The remaining gap is the same as the DQN's: left turns (and straights) stall or crash. DQN: 7 % crash / 63 % arrive; best PPO here: 33 % crash / 59 % arrive (S10) or 17 % crash / 47 % arrive (S8).
3. Only S10 and S8 are single seeds, and `S9 seed 3` was the start for S10; the comparison S8 vs S10 mixes algorithm (v3 vs v4) and which seed was continued. A fair test needs 3 seeds of v4 at 2M.
4. Ideas not yet tried: continue S10 with a lower `target_kl`/LR to bring crashes back down; entropy bonus; reward rescaling so stalling is penalised more than the high-speed bonus rewards crashing-prone speed.
