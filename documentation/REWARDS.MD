# Rewards

What the ego is rewarded for, with every formula, and how to switch the optional terms on. Code:
[`src/common/rewards/intersection_reward.py`](../src/common/rewards/intersection_reward.py) (legacy reward, combination),
[`src/common/rewards/proximity_reward.py`](../src/common/rewards/proximity_reward.py) (proximity penalty),
[`src/simulation/modular_reward_intersection.py`](../src/simulation/modular_reward_intersection.py) (reads the simulator,
calls the calculator). Select the env with `--set env.id=intersection-random-spawn-modular-reward-v0`
(the default env id computes the legacy reward inside highway-env, identical values, no optional terms).

## 1. Overview

One reward per **policy step** (`env.policy_frequency`, 1 Hz for the reference model, 5 Hz for the SAC runs):

| Term | Kind | Default weight | Meaning |
|---|---|---|---|
| collision | event | −5 | the ego crashed |
| arrived | event | +1 | the ego reached its exit |
| high speed | per step | +1 | speed inside the target range |
| proximity | per step, **optional** | −0.1 (off) | closing in fast on another vehicle |

## 2. Legacy reward

```
speed_term = clip( (v − 7) / (9 − 7), 0, 1 )                      v = ego speed [m/s], range = env.reward_speed_range

reward = −5·[crashed] + 1·speed_term + 1·[arrived]
if arrived:   reward = +1                                          arrival replaces the sum (also over a collision)
if off road:  reward = 0                                           gating
if normalize_reward:  reward = (reward − (−5)) / (1 − (−5))        maps [collision, arrived] to [0, 1]
```

So the terms are not purely additive: arrival overrides, off-road zeroes. Examples at 1 Hz: cruising at 8 m/s gives
+0.5 per step; a crash at 9 m/s gives −5 + 1 = −4; arriving gives +1.

## 3. Frequency normalisation of the per-step terms

A per-step reward is collected `policy_frequency` times per second, so at 5 Hz the same drive gives about 5× the speed
return of 1 Hz. `env.reward_time_scaling` (default `false`) multiplies the **per-step terms** by `1 / policy_frequency`:

```
speed term      ->  speed_term / f
proximity       ->  P / f
collision, arrived: unchanged (they happen once per episode, not per second)
```

With it on, cruising for one second yields the same summed speed and proximity reward at 1 Hz and 5 Hz (tested), and
at 1 Hz nothing changes. The discount must still be made time-consistent: `gamma_5Hz = gamma_1Hz^(1/5)`
(0.95 → 0.9898). Off by default so existing runs and goldens stay identical. With `normalize_reward` the legacy
normalisation range is not rescaled (the normalised step reward is then simply smaller).

## 4. Proximity penalty (optional)

Idea: punish being close **and** closing in fast, not just being close. A vehicle at 2 m that moves along with the ego is
harmless; a vehicle at 10 m approaching at 10 m/s is not.

![geometry](figures/proximity_geometry.png)

For the ego `e` and every other vehicle `i` on the road (world frame; centres `p` in m, velocities `v` in m/s):

```
r_i       = p_i − p_e                         vector between the centres
u_i       = r_i / |r_i|                       unit vector from ego to vehicle i
closing_i = max( 0,  (v_e − v_i) · u_i )      m/s, > 0 when the centres get closer (the green arrow above)
d_i       = surface clearance                 m, gap between the two oriented rectangles, 0 if touching/overlapping
P_i       = − w · (closing_i / v_ref)² · exp(−d_i / d0)
P         = min_i P_i                         the single worst vehicle, not the sum (so crowds do not multiply it)
```

| Symbol | Config key (`env.proximity_reward.*`) | Default | Unit |
|---|---|---|---|
| `w` | `weight` | 0.1 | reward per step at `closing = v_ref`, `d = 0` |
| `v_ref` | `reference_speed_mps` | 5.0 | m/s |
| `d0` | `decay_distance_m` | 5.0 | m (the penalty falls to 1/e at this clearance) |
| | `enabled` | `false` | |

Plain reading: **(speed ratio)² × (distance fade) × w**. Doubling the closing speed quadruples the penalty; every
`d0` metres of clearance cuts it by a factor e ≈ 2.72. The values are experimental, not tuned.

Worked example: closing 5 m/s, clearance 5 m, `w = 0.1`, `v_ref = 5`, `d0 = 5`:
`P = −0.1 · 1² · e⁻¹ = −0.0368` per step.

### Shape

![penalty vs clearance](figures/proximity_vs_clearance.png)
![penalty vs closing speed](figures/proximity_vs_closing_speed.png)
![penalty map](figures/proximity_heatmap.png)

(Regenerate with `python -m src.visualize.reward_figures`; the figures call the real code with the defaults, per
policy step, without frequency scaling.)

### Details

- **Direction, not heading.** The projection is onto the centre-to-centre line. Relative motion tangent to that line
  (passing by) gives 0; separating gives 0.
- **Clearance, not centre distance.** `d_i` is exact for rectangles (`vehicle.LENGTH/WIDTH/heading`): 0 on overlap,
  otherwise the shortest vertex-to-edge distance. Centre distance is used only for the direction.
- **Coincident centres** (`|r| ≤ 1e-9`): no direction, `closing = 0`; the collision term handles overlap.
- **Which vehicles:** all vehicles on the road, not only the 15 observed ones, and independent of attention. Vehicles
  with non-finite state are skipped. Never NaN/inf.
- **Terminal steps:** the penalty is added only on non-terminal on-road steps (not crashed, not arrived, on road);
  a timeout step keeps it.
- **Order:** the legacy reward (incl. normalisation) is computed first, then `P` (× `1/f` if time scaling) is added
  unscaled by the normalisation and unclipped.

### Enable it

```
python -m src.train.train_continuous --algo sac --config src/train/experiments_config/sac_5hz_proximity.json
```

or by hand: `--set env.id=intersection-random-spawn-modular-reward-v0 --set env.proximity_reward.enabled=true`
(add `--set env.reward_time_scaling=true` when `policy_frequency` ≠ 1). `sac_5hz_proximity.json` = 5 Hz, γ 0.9898,
time scaling on, proximity on with the defaults above. (`src/train/experiments_config/` is git-ignored.)

### Diagnostics

| Where | Key | Meaning |
|---|---|---|
| step `info["reward_terms"]` | `proximity` | penalty included in the reward (0 on terminal steps; incl. time scaling) |
| | `proximity_ungated` | what the formula gave before terminal gating |
| | `weighted`, `stages` | legacy terms, unchanged (not scaled by proximity; `weighted.high_speed_reward` includes `1/f`) |
| step `info["rewards"]` | | legacy raw components, unchanged |
| `episodes.csv` / `episode_stats` | `r_proximity` | episode sum of the included penalty |

### Limits

Closing speed is an instantaneous rate, not a collision probability or time-to-collision. It penalises converging
vehicles whose paths never meet (e.g. a car on the cross arm) and can mischaracterise near-crossing trajectories. It can
also teach the ego to slow down or stall: watch arrival, collision, timeout and stationary time when comparing with the
baseline. The penalty is per policy step; without `reward_time_scaling` its total grows with `policy_frequency`.

## 5. Seeing the rewards in demo videos

Continuous-agent demo videos show the continuous terms, the total reward and the realized discounted return-to-go `G_t`
under the speed plot; see "Demo videos" in [USAGE.MD](USAGE.MD).

## 6. Tests

`tests/unit/test_modular_reward.py` (legacy parity), `tests/unit/test_proximity_reward.py` (formula, geometry, gating,
time scaling, env integration). See [TESTING.MD](TESTING.MD).
