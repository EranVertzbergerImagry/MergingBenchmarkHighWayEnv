# Results — Experiment 7 (Ego-centric Social-Attention DQN) vs. Random Policy

## Task

The ego vehicle approaches an **unsignalized 4-way intersection** in dense IDM traffic and must reach a
**randomly drawn exit** (left, straight or right). The policy controls **only longitudinal motion**, at 1 decision
per second:

| Action | Meaning |
|---|---|
| 0 `SLOWER` | step the target speed down: 9 → 4.5 → 0 m/s |
| 1 `IDLE` | keep the current target speed |
| 2 `FASTER` | step the target speed up: 0 → 4.5 → 9 m/s |

The episode ends on **arrival** (≥ 25 m into the exit lane), on **crash**, or after **13 s** (counted as **stall**).

## Compared policies

| | Random policy | Experiment 7 model |
|---|---|---|
| Policy | uniform random action each step | DQN + EgoAttentionNetwork (2 heads, 64-d), greedy |
| Observation | — | 15 vehicles × 9 features `[presence, x, y, vx, vy, cos_h, sin_h, cos_d, sin_d]`, rotated into the ego frame |
| Training | — | 10 000 episodes, south entry, random destination, ε-greedy τ = 15 000, γ = 0.95 |
| Checkpoint | — | `src/models/checkpoints/exp7_reference.tar` (local only, sha256 `df294118…5742`; originally run `2026-03-10_11-18-09_…_reference/checkpoint-final.tar`) |

**Same environment for both**: `intersection-random-spawn-v0`, `spawn_entry = 0` (south), random destination,
`initial_vehicle_count = 10`, `spawn_probability = 0.6`, `duration = 13 s`, `policy_frequency = 1 Hz`,
rewards: collision −5 / high speed +1 / arrived +1.

> The random-policy baseline in `documentation/archive/HighLevelDepiction.md` (≈ 55 % crash / 45 % arrive) came
> from experiment 1's environment (fixed left turn, 100 s, 5 Hz, modified IDM), so it **isn't comparable**. The
> random baseline below was re-measured on 2026-10-12 in exactly the experiment-7 environment.

## Headline results (1000 episodes each)

| Metric | Random policy | Exp 7 model | Change |
|---|---:|---:|---|
| **Crash rate** | 29.9 % | **7.0 %** | **−22.9 pp (4.3× fewer crashes)** |
| **Arrival rate** | 26.8 % | **63.0 %** | **+36.2 pp (2.35× more arrivals)** |
| Stall rate (timeout) | 43.3 % | 30.0 % | −13.3 pp |
| Arrivals per crash | 0.9 | 9.0 | 10× |
| Average episode return | 2.27 | 6.47 | +4.20 |

At 1000 episodes the 95 % confidence interval of each rate is about ±1.6 pp at 7 % and ±3 pp near 30–60 %.

## Per-destination breakdown (south entry)

| Destination | Turn | Random: arrive / crash / stall | Exp 7: arrive / crash / stall |
|---|---|---|---|
| `o1` | left (crosses 2 traffic streams) | 14 % / 46 % / 41 % | **49 % / 8 % / 43 %** |
| `o2` | straight | 20 % / 38 % / 42 % | **51 % / 7 % / 43 %** |
| `o3` | right | 45 % / 8 % / 47 % | **90 % / 6 % / 4 %** |

Episode counts: random 311 / 331 / 358, model 348 / 317 / 335.

**Reading the numbers**

- The model's crash rate is nearly **flat across turn types (6–8 %)**. For the random policy it grows with conflict
  exposure (8 % → 38 % → 46 %). The policy has learned to yield where conflicts happen.
- On right turns (`o3`), which have almost no conflicts, the model doubles the arrival rate (45 % → 90 %) and almost
  never stalls. It learned to drive assertively when that's safe.
- The remaining weakness is **stalling on left/straight (≈ 43 %)**: under dense traffic the policy prefers waiting
  over risking a gap and runs out of the 13 s budget. This is the main headroom for further development.

## Training progression (reference run, 10 000 episodes, ε-greedy so not greedy performance)

| Episodes | Mean return | Crash | Arrive |
|---|---:|---:|---:|
| 1–1000 | 3.27 | 33.1 % | 44.0 % |
| 1001–2000 | 4.81 | 24.0 % | 56.0 % |
| 2001–3000 | 5.56 | 17.9 % | 60.0 % |
| 4001–5000 | 6.00 | 16.3 % | 65.9 % |
| 6001–7000 | 6.17 | 15.8 % | 65.1 % |
| 8001–9000 | 6.22 | 14.4 % | 66.5 % |
| 9001–10000 | 6.38 | 15.1 % | 69.8 % |

Learning plateaus after about 5000 episodes. The training-time crash rate (~15 %) is higher than the greedy evaluation
(7 %) because of the residual ε = 0.05 exploration.

## Clips

All clips are in this folder (`documentation/performance_documentation/`).

**Experiment 7 model** (left: scene, green = ego, lines = attention to other vehicles; right: one panel per
action `SLOWER / IDLE / FASTER` with `v` = Q-value and `p` = greedy selection probability)

[exp7_model_example_1.mp4](exp7_model_example_1.mp4)
<video src="exp7_model_example_1.mp4" controls width="600"></video>

[exp7_model_example_2.mp4](exp7_model_example_2.mp4)
<video src="exp7_model_example_2.mp4" controls width="600"></video>

**Random policy, same environment** (seeds 2, 1, 0)

[random_policy_crash.mp4](random_policy_crash.mp4): crash on a straight crossing
<video src="random_policy_crash.mp4" controls width="600"></video>

[random_policy_stall.mp4](random_policy_stall.mp4): timeout without arriving
<video src="random_policy_stall.mp4" controls width="600"></video>

[random_policy_arrive.mp4](random_policy_arrive.mp4): lucky arrival on a right turn
<video src="random_policy_arrive.mp4" controls width="600"></video>

## Raw data

| File | Content |
|---|---|
| `exp7_reference_evaluation_1000ep.csv` | Per-episode results of the model (evaluation of 2026-03-10, unseeded) |
| `random_policy_evaluation_1000ep.csv` | Per-episode results of the random policy (2026-10-12, env seeds 0–999, action-space seed 0) |

Reproduce with `python -m src.evaluate.evaluate --reference` and `python -m src.evaluate.evaluate --policy random`
Both commands are seeded and repeatable. Expect small differences from the tables above, which were measured before
seeding was fixed: the model run was unseeded, and the random run's action sampling was not fully seeded (highway-env
replaces the action space on every reset). See `documentation/TESTING.MD`.
