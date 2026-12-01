# Step 1 — Continuous target speed with SAC, TD3 and PPO: results (2026-11-30)

**Question.** Can a continuous-action agent replace the DQN's three discrete target speeds {0, 4.5, 9} m/s without
losing safety or task performance? The comparison keeps everything else the same: environment, observation,
ego-attention encoder, P-controller and reward.

**Short answer.**

- **SAC works, and on task performance it clearly beats the DQN**: 80 % arrived against 65 %, and the stall rate
  falls from 26 % to 9 %. It is slightly less safe (10.7 % crashed against 8.6 %) and its ride is rougher, because
  it sometimes drops the reference speed by up to 8.7 m/s in one decision.
- **TD3 and PPO failed.** Every run, including one diagnostic variant of each, collapsed to the constant policy
  "always 9 m/s" (63.5 % arrived, 36.5 % crashed). The cause is the action parameterization (tanh saturation in
  TD3, an unbounded Gaussian mean in PPO), not the environment or the encoder.

> **Preliminary:** 2 training seeds per algorithm, 300 k steps each. The plan's acceptance protocol (§7 of the work
> plan) asks for ≥ 5 seeds. The numbers below show the direction of the results; they are not a final verdict.

---

## 1. Setup

| | |
|---|---|
| Environment | `intersection-random-spawn-v0`: 1 Hz decisions, 15 Hz simulation, duration 13 s, reward: collision −5, high speed +1, arrived +1 |
| Action | u ∈ [−1, 1] → v_ref = lmap(u, [−1, 1], [0, 9]) m/s, followed by the DQN's P-controller (`ContinuousSpeedAction`). Replaying the DQN's actions through it reproduces the DQN exactly. |
| Encoder | the DQN's ego-attention trunk without its Q head (64-d), trained from scratch; separate encoders for actor and critic; heads [64, 64]; γ = 0.95 |
| Budget | 300 k environment steps per run, training seeds 1 and 2 |
| Evaluation during training | deterministic, every 10 k steps, 100 fixed *dev* seeds (10000–10099) |
| Final evaluation | deterministic, 1000 episodes, seeds 0–999 (the same scenarios for every policy) |
| Behaviour / comfort | 300 episodes (seeds 0–299); speed recorded at 15 Hz until a crash (`src/evaluate/behaviour.py`) |
| Runs | `runs/matrix/2026-11-30_18-52-51_stageB/` (main), `..._stageB_td3_noise05/` and `..._stageB_ppo_ent001/` (diagnostics) |
| Report generator | `python -m src.evaluate.step1_report --matrix <matrix> ...` → `step1/` (figures + `results.json`) |

Hyper-parameters are in `src/train/algos/{sac,td3,ppo}.json`. All three use SB3 defaults except γ = 0.95 and the
network sizes. TD3 uses lr 1e-3 and Gaussian action noise σ = 0.2. PPO uses 16 envs × 128 steps, 10 epochs and
log_std_init 0.

**Note on the DQN numbers.** On seeds 0–999 the reference DQN scores **65.0 / 8.6 / 26.4 %**
(arrived / crashed / stalled), on both CPU and GPU. `RESULTS.MD` reports 63 / 7 / 30. The destination mix differs
(311 / 331 / 358 here against 348 / 317 / 335), so the scenario assigned to each seed has changed since that
evaluation. The golden tests still pass, so the DQN itself is unchanged. All comparisons below use the 65.0 / 8.6 /
26.4 numbers measured on the same scenarios as the new agents.

---

## 2. Results

### 2.1 Final evaluation (1000 episodes, seeds 0–999)

![final outcomes](step1/final_outcomes.png)

| Policy | Arrived | Crashed | Stalled | Avg return | Wall time / run |
|---|---|---|---|---|---|
| DQN (reference) | 65.0 % | 8.6 % | 26.4 % | 6.49 | — |
| **SAC** (seeds 1, 2) | **80.2 ± 1.1 %** (79.4, 81.0) | 10.7 ± 1.9 % (9.3, 12.0) | 9.2 ± 3.0 % (11.3, 7.0) | 6.46 | 4.0 h |
| TD3 (seeds 1, 2) | 63.5 % (both) | 36.5 % | 0.0 % | 5.53 | 3.6 h |
| PPO (seeds 1, 2) | 63.5 % (both) | 36.5 % | 0.0 % | 5.53 | 1.3 h |
| TD3, σ = 0.5 (diagnostic) | 63.5 % | 36.5 % | 0.0 % | 5.53 | 3.3 h |
| PPO, ent_coef 0.01 (diagnostic) | 63.5 % | 36.5 % | 0.0 % | 5.53 | 1.0 h |

All five TD3 and PPO runs give exactly the same numbers. They are the same policy: v_ref = 9 m/s in every state.
63.5 / 36.5 is therefore the score of the **"always full speed" baseline**.

**By destination** (arrived / crashed / stalled %):

| Destination | DQN | SAC seed 1 | SAC seed 2 |
|---|---|---|---|
| o1 (left, 311 eps) | 46 / 13 / 41 | 66 / 13 / 21 | 70 / 16 / 14 |
| o2 (straight, 331 eps) | 54 / 9 / 36 | 74 / 13 / 13 | 76 / 18 / 6 |
| o3 (right, 358 eps) | 91 / 4 / 4 | 96 / 3 / 1 | 95 / 3 / 2 |

SAC removes most of the DQN's known weakness, stalling on left and straight routes: it arrives 20–24 points more
often on those routes. The extra crashes are mainly on the **straight** route (13–18 % against 9 %).

### 2.2 Learning curves (dev seeds)

![learning curves](step1/learning_curves.png)

- SAC beats the DQN's arrival rate after about 30 k steps. It reaches about 80 % arrived by 100 k steps and is flat
  after that. The two seeds are very close (thin lines). The crash rate improves slowly, from about 15 % to about
  12 %, and is still above the DQN's 6 % on these seeds at 300 k steps. **Safety is not converged.**
- TD3 and PPO lock in after about 20 k steps and never change again. Their lines overlap exactly; the "TD3 / PPO"
  labels overlap in the figure for the same reason.

### 2.3 Speed choices and continuity

![reference speed histogram](step1/ref_speed_hist.png)

![speed traces](step1/speed_traces.png)

| Metric (300 episodes) | DQN | SAC (mean of 2) | TD3 / PPO |
|---|---|---|---|
| mean v_ref [m/s] | 6.65 | 7.35 | 9.00 |
| decisions within ±0.25 m/s of {0, 4.5, 9} | 100 % | 60 % | 100 % |
| sub-steps with speed > 0.5 m/s away from {0, 4.5, 9} (G3) | 18.8 % | 35.4 % | 5.2 % |
| v_ref changes > 0.25 m/s per episode | 1.45 | 3.09 | 0 |
| decisions with a v_ref drop > 4.5 m/s | 0 % (impossible) | 4.9 % | 0 % |
| largest single-decision v_ref drop [m/s] | 4.5 | 8.7 | 0 |
| saturated decisions (\|u\| ≥ 0.99) | — | 0.02 % | 100 % |
| mean speed [m/s] | 6.80 | 7.56 | 9.08 |
| time to arrive P50 / P90 [s] | 9 / 11 | 10 / 12 | 9 / 10 |

SAC does use the continuum. About two thirds of its decisions sit at 8.5–9 m/s (u ≈ 0.95, just short of
saturation). The rest are spread over the whole range, with a second, small mode at 0.5–1.5 m/s, a *creep* speed
instead of a full stop. The traces show the qualitative difference. In seed 2 the DQN stops completely for 6 s and
times out. SAC slows to about 1.5 m/s, then moves forward at 5 m/s, then at 9 m/s, and arrives.

### 2.4 Comfort (15 Hz, until a crash)

| Metric | DQN | SAC | TD3 / PPO |
|---|---|---|---|
| \|a\| RMS / P95 / P99 / max [m/s²] | 1.70 / 4.37 / 7.51 / 9.2 | 1.93 / 4.18 / 9.28 / 14.5 | 0.34 / 0.92 / 1.48 / 1.7 |
| \|jerk\| RMS / P95 / P99 [m/s³] | 11.4 / 8.5 / 14.6 | 13.8 / 9.6 / 41.7 | 0.6 / 1.5 / 2.5 |
| hard braking (a < −3 m/s²) | 5.2 % | 4.6 % | 0 % |
| acceleration sign changes per episode | 0.43 | 1.18 | 0 |

The TD3 and PPO comfort numbers look excellent only because those policies never brake. **Comfort metrics mean
nothing without the safety numbers next to them.**

SAC is rougher than the DQN at the tail. This follows directly from the action space: the P-controller produces
a = (v_ref − v) / 0.6 s. The DQN can lower its target by at most one level (4.5 m/s) per decision, so its
discrete action set acts as an **implicit rate limit**. SAC can go from 8.8 to 0.5 m/s in a single decision
(≈ −14 m/s²), and it does so in about 5 % of its decisions. Nothing in the reward discourages this.

### 2.5 Against the Step-1 acceptance gates (work plan §7; preliminary, 2 seeds instead of ≥ 5)

| Gate | SAC | Verdict |
|---|---|---|
| Competent run (crash ≤ 10.5 %, arrived ≥ 53.5 %) | seed 1 yes (9.3 %), seed 2 no (12.0 %) | 1 / 2 |
| G1 safety (pooled crash, non-inferiority +2 pp) | 10.65 % against 8.6 % (+2.05 pp); hard braking 4.6 % against 5.2 % ✓ | **fail (borderline)** |
| G2 task (arrived −5 pp, time-to-arrive P50 ≤ DQN + 1 s) | +15.2 pp; P50 10 s against 9 s | **pass** |
| G3 continuity (> 50 % of speeds off the levels) | 35 % (DQN 19 %) | **fail** (better than the DQN, below the target) |
| G4 comfort (each ≤ DQN) | P95 \|a\| and hard braking pass; RMS \|a\|, P99 \|a\| and jerk fail | **fail** |
| G5 robustness | arrived std 1.1 pp; competent 1 / 2 | not enough seeds |

TD3 and PPO fail G1 by a wide margin (+28 pp crashes).

---

## 3. What went well

1. **SAC learned a useful continuous speed policy on the first attempt** with default hyper-parameters. It reached
   80 % arrived with a seed spread of only 1.1 points, and it beat the DQN on arrival after about 30 k steps.
2. **It fixes the DQN's main weakness, stalling.** Stalls fall from 26 % to 9 %, and arrivals on left and straight
   routes improve by 20–24 points. A continuous action lets the agent *creep* (0.5–1.5 m/s) and then move into the
   gap, where the DQN only has the choice between 0 and 4.5 m/s.
3. **The setup worked as intended.**
   - The continuous action reproduces the DQN exactly, so the only difference between the agents is the action
     choice.
   - The shared ego-attention encoder trains from scratch inside SB3.
   - Runs are bit-reproducible on CPU.
   - Every run carries its config, manifest, checkpoints with checksums, an evaluation on 1000 episodes,
     behaviour metrics and demo videos.
4. **The new visualization works**: BEV plus attention lines, and the reference speed against the actual speed
   over time (`runs/matrix/.../sac_speed_v1_seed-0*/videos/`). While building it we found and fixed a bug in the
   DQN attention drawing: rl-agents drew 190 of 208 attention lines to the wrong vehicle, because it read the
   ego-centric coordinates as world coordinates.
5. **The failures were diagnosed, not just observed.** We know why TD3 and PPO failed (§4), so the fixes are
   concrete.

## 4. What went badly

1. **TD3 collapsed to "always 9 m/s" in 3 of 3 runs, including with exploration noise σ = 0.5.**
   - The critic learned that braking is sometimes better. At 300 k steps it prefers u = −1 over u = +1 in 21–28 %
     of visited states (argmax over {−1, 0, +1}: u = −1 in 20–27 % of states).
   - The actor can't follow. Its pre-tanh output is 10–16 in every state (minimum 9.8), so the tanh gradient is
     below 1e-8 and the deterministic policy gradient vanishes.
   - The actor saturated within the first about 20 k steps, while the critic still preferred full speed (the high
     speed reward pays immediately; crashes come later). It never recovered. Exploration noise doesn't help,
     because it only changes what the critic sees, not the actor's dead gradient.
2. **PPO collapsed the same way in 3 of 3 runs, including with an entropy bonus of 0.01.**
   - SB3's PPO uses an *unsquashed* Gaussian and clips it to [−1, 1] afterwards. The mean drifted to 3.6–4.0
     (minimum 2.4) with std about 0.7, so practically every sample is clipped to +1.
   - Once that happens, every action gives the same result, the advantage of moving the mean is zero, and the
     policy can't escape.
   - The entropy bonus raises the std of an action that is clipped anyway, so it had no effect.
3. **SAC is slightly less safe than the DQN.** It crashes 10.7 % against 8.6 % (+2 pp, mostly on the straight route).
   This is just outside the +2 pp non-inferiority margin, and on the dev seeds the crash rate is still about twice
   the DQN's. It converts most of the DQN's stalls into arrivals, but also some into crashes.
4. **SAC's ride is rougher at the tail**: P99 jerk 42 against 15 m/s³, maximum deceleration 14.5 against 9.2 m/s²,
   about 3× more acceleration sign changes. As explained in §2.4, the continuous action removed the implicit rate
   limit of the discrete action set.
5. **The reward rewards speed, not passing the intersection.** The +1 high-speed reward is what pulled TD3 and PPO
   into "always full speed", which is already a local optimum worth 5.5 return against SAC's 6.5. SAC's average
   return (6.46) equals the DQN's (6.49) despite 15 points more arrivals. The return is a poor measure of what we
   care about.
6. **Compute and statistics.** 300 k steps of SAC take 4 h per run (about 17 steps/s, dominated by gradient
   updates on the attention encoder). With 2 seeds per algorithm, the gates in §2.5 are indicative only.

## 5. Recommendations

In priority order:

1. **Continue with SAC.** Run ≥ 5 seeds (the plan's G5) to settle G1 and G5. Also evaluate `checkpoint-best.zip`
   and longer training (the dev-seed crash rate is still decreasing at 300 k steps).
2. **Restore a rate limit on the reference speed.** Either limit |Δv_ref| per decision to about 4.5 m/s inside
   `ContinuousSpeedAction`, which matches the DQN's authority, or add a small penalty on |Δu|. Both directly target
   the G4 failures (jerk, maximum deceleration) and probably reduce the extra crashes caused by late, abrupt
   reactions.
3. **If TD3 / PPO are still of interest**, fix the parameterization:
   - PPO: a tanh-squashed Gaussian (SB3's `squash_output=True` with gSDE) or a Beta distribution, or at least a
     bounded mean.
   - TD3: an L2 penalty on the actor's pre-activation, a lower actor lr (1e-4), and a warm-up period with random
     actions (`learning_starts`) long enough for the critic to learn the crash costs first.

   SAC avoids both problems because its entropy term keeps the squashed Gaussian away from saturation (0.02 %
   saturated decisions).
4. **Reward:** replace the per-step high-speed reward with progress / arrival terms (planned for a later step,
   per decision 4). The current reward makes "always full speed" a strong local optimum.
5. **Re-baseline the DQN** in `RESULTS.MD` on the current seed→scenario mapping (65.0 / 8.6 / 26.4), so that
   future comparisons start from the same numbers.

## 6. Reproduce

```bash
source venv/bin/activate
python -m src.train.run_matrix --algos sac,td3,ppo --seeds 1-2 --steps 300000 --max-parallel 6 --name stageB
python -m src.evaluate.evaluate --reference --out runs/step1_analysis/dqn_eval                 # seeds 0..999
python -m src.evaluate.evaluate --reference --seed-base 10000 --episodes 100 \
       --out runs/step1_analysis/dqn_dev_eval
python -m src.evaluate.behaviour --reference --episodes 300 --out runs/step1_analysis/dqn_reference
python -m src.evaluate.step1_report --matrix runs/matrix/<timestamp>_stageB \
       --dqn-eval runs/step1_analysis/dqn_eval --dqn-dev-eval runs/step1_analysis/dqn_dev_eval \
       --dqn-behaviour runs/step1_analysis/dqn_reference --out documentation/performance_documentation/step1
```
