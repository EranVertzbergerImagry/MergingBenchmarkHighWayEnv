# Experiment 10: Configurable Intersection Geometry

## Objectives

Modify the intersection environment to support configurable geometry parameters,
enabling training and evaluation on non-standard intersection layouts.

### Phase 1 — Configurable approach angles (current)
- Each of the 4 approaches has an independent angle (degrees, world frame)
- Default `[0, 90, 180, 270]` reproduces the original 4-way intersection
- Skewed intersections (e.g., `[0, 80, 180, 260]`) test policy robustness
- Turn lane arcs are recomputed from the actual angle between adjacent approaches

### Phase 2 — T-intersections (planned)
- Support 3 approaches by setting `intersection_angles` to a 3-element list
- Adjust node graph connectivity (3 approaches instead of 4)
- No "straight through" for the approach opposite the missing arm

### Phase 3 — Additional lanes (planned)
- Multiple lanes per approach (e.g., dedicated turn lanes)
- Lane selection as part of the action space or observation

### Phase 4 — Generalization evaluation (planned)
- Train on standard 4-way, evaluate on skewed / T-intersections
- Train on randomized angles per episode, evaluate zero-shot transfer
- Compare with experiment 7/9 baselines

## Configuration

In `default_config.json`, the `intersection_angles` field controls the geometry:

```json
{
  "env": {
    "id": "intersection-configurable-v0",
    "intersection_angles": [0, 90, 180, 270]
  }
}
```

Angles are in degrees, measured counter-clockwise from the +x axis in highway-env's
Y-down screen coordinate system. Each angle defines the direction of one approach
road *toward* the intersection center.

### Examples

| Layout | Angles | Description |
|--------|--------|-------------|
| Standard 4-way | `[0, 90, 180, 270]` | Original highway-env intersection |
| Skewed crossroads | `[0, 80, 180, 260]` | Approaches at 80° instead of 90° |
| Offset intersection | `[0, 100, 180, 280]` | Approaches at 100° |

## Inherited from Experiment 9

- IDM or frozen-model traffic (`enviromental_driver_model`: `"IDM"` or checkpoint path)
- Single or multi-agent (`controlled_vehicles`: 1 or N)
- Ego-centric observation wrapper
- Social attention DQN (EgoAttentionNetwork)

## Usage

```bash
source venv/bin/activate

# Train with default 4-way intersection
python experiments/10_configurable_intersection/train.py

# Train with skewed angles (via config override)
python experiments/10_configurable_intersection/train.py --config skewed.json

# Evaluate existing checkpoint on new geometry
python experiments/10_configurable_intersection/train.py --evaluation-only --recover-from <ckpt.tar>

# Demo with visualization
python experiments/10_configurable_intersection/train.py --demo-only --recover-from <ckpt.tar>
```
