# Migration Plan: Experiment 7 → Clean Structure

> **Status: APPROVED 2026-10-20, in progress.** See [§0 Progress](#0-progress) for where to pick up.
> Companion documents: [`code_mapping.MD`](code_mapping.MD) (current state), [`CODE_STRUCTURE.MD`](CODE_STRUCTURE.MD) (target state),
> [`performance_documentation/RESULTS.MD`](performance_documentation/RESULTS.MD) (baseline numbers).

---

## 0. Progress (last updated 2026-10-20)

All decisions approved: C1–C13 including the optional C12/C13; delete the old experiments at the end (d.4); `src/` is
the package (no `intersection_rl` level); all installs in `setup.sh`; checkpoints are not committed (only `.sha256`).

| Task | Status | Commit / notes |
|---|---|---|
| 0 Preparation | ✅ done | `4eef27c`: docs, RESULTS, exp7 `default_config.json` restored to the reference config. Reference checkpoint sha256 `df294118…5742`. **Back up the `.tar` outside the repo (still open, on you).** |
| a Functional tests on legacy | ✅ done | `cb6ae0b`: `tests/adapters/legacy.py`, `tests/golden/record_golden.py`, goldens in `tests/golden/data/`, FT-1…FT-10 pass on legacy twice (FT-10 with `--run-slow`) |
| b Unit tests | ✅ done | `db95fa5`: shared unit tests (pass on legacy) + new-only tests C1, C3–C12 |
| c Migration | 🟡 code written, **not finished** | Task c commit (WIP): all of `src/` (common, simulation, models, train, evaluate, visualize, debug), `pyproject.toml`, pinned `requirements.txt`, root `setup.sh`, `.gitignore`, `tests/adapters/new.py`. Local checkpoint copied to `src/models/checkpoints/exp7_reference.tar` (git-ignored) |
| d Verification | 🟡 partly | `pytest --impl new`: **51 passed** (all goldens exact). `pytest --impl legacy` still green (28 passed). Not yet: FT-10 slow on new, FT-11 retrain, d.4–d.6 |

### Pick up here

1. **c, remaining**
   - Run `./setup.sh` once (without `--clean`) to check the new script end to end. It's written but **not executed yet**.
   - Try each CLI once by hand: `python -m src.evaluate.evaluate --reference --episodes 20`, `--policy random`,
     `python -m src.visualize.demo --episodes 1`, `python -m src.debug.trace --seed 3`,
     `python -m src.train.train --episodes 5 --no-demo`. The tests cover the functions behind them, not the CLI wiring.
   - Update `CODE_STRUCTURE.MD` for two things that changed during implementation: `train` imports `visualize.plotting`
     (for the live training plot), and `evaluate.json` holds `demo_episodes`.
2. **d.2** `pytest --impl new --run-slow` (FT-10, about 5 min).
3. **d.3** FT-11: `python -m src.train.train` (10 000 episodes, about 2 h on GPU), then
   `python -m src.evaluate.evaluate --checkpoint runs/training/<run>/checkpoint-final.tar`. Target: crash ≤ 10 %,
   arrive ≥ 58 %.
4. **d.4** Delete `experiments/`, `ExperimentDocumentation/` (move `HighLevelDepiction.md` + its clips to
   `documentation/archive/`), `example.py`, `intersection_debug.html`, `temperature_decay.png`. Remove the legacy entries from
   `.gitignore` and the legacy path from `tests/conftest.py: CHECKPOINT_CANDIDATES`. Then `pytest`.
5. **d.5** Docs: `CODE_STRUCTURE.MD` status → current, `README.md`, rewrite `CLAUDE.md`, change the default of `--impl` in
   `tests/conftest.py` to `new`.
6. **d.6** Test retention (§5): delete `tests/adapters/legacy.py` and `tests/golden/record_golden.py`'s legacy dependency,
   keep unit and smoke tests.

### Things learned during implementation (keep in mind)

- highway-env **replaces `env.action_space` with a new unseeded object on every reset**. Seed and keep a reference to
  the space object, as `evaluate.run_evaluation` does, or random-policy runs aren't reproducible.
- rl-agents `Evaluation.reset()` never seeds the env; `train.train()` seeds it once up front (C6).
- The setuptools editable install uses a meta-path finder that ranks *below* `sys.path`, so `--impl legacy` still
  imports the legacy `src` (the adapter asserts this). Keep it that way until d.4.
- Goldens are recorded with `device: cpu`; CPU and GPU give different (each reproducible) training results.
- Run the suite with: `source venv/bin/activate && pytest --impl new` (about 2 min), `--run-slow` for FT-10.

---

## 1. Proposed structure: changes relative to your reference sketch

The full target tree is in `CODE_STRUCTURE.MD`. These are the deviations from your sketch, with reasons:

| # | Your sketch | Proposal | Why |
|---|---|---|---|
| S1 | `src/models/…`, `src/train/…` directly under `src` | **As in your sketch.** `src/` itself is the package (`from src.simulation import …`), installed with `pip install -e .` via a minimal `pyproject.toml` | Today `import src` and the gym entry point `"src.…"` only work when the CWD is the experiment folder. The editable install makes `src` importable from any directory (scripts, tests, notebooks) without an extra directory level |
| S2 | `models/checksums` | `models/checkpoints/`, **git-ignored**. `exp7_reference.tar` stays local; only the 64-character `exp7_reference.tar.sha256` text file is committed | You don't want checkpoints in git. The sha256 lets code and tests confirm the local file is the real reference model. Tests that need the checkpoint **skip with a clear message** when it's missing (a fresh clone) |
| S3 | — | `simulation/env.json` | Your sketch has config files for model / train / evaluate but not for the environment. Env parameters (traffic, rewards, duration, observation) are shared by train and evaluate, so they get their own file |
| S4 | — | `common/` | Config loading, run dirs, episode-outcome classification and the episode loop are needed by train, evaluate and visualize. Today they are duplicated 2–4×. `common/` removes that without making train/evaluate import each other |
| S5 | `visualize` + "debug" (from your text) | `visualize/` (plots, demo videos, live viewer) and `debug/trace.py` (per-step dump of obs, Q-values, attention, actions) | The trace tool also produces the golden files for the regression tests, so it serves both purposes |
| S6 | — | `tests/` (unit, functional, golden) at the root | Required by tasks a–d |
| S7 | — | `runs/` at the root, git-ignored | All outputs (training runs, evaluations, demo videos) go to one place outside the source tree. The legacy demo `rmtree`s its video folder; the new one never deletes |
| S8 | `setup.h` | one root `setup.sh` that does **all** installs: venv, pinned `requirements.txt`, rl-agents at `84df15e`, its 4 patches (inline, as exp7's `setup.sh` does today), `pip install -e .`, and a smoke test | Typo fix. One script instead of root `setup.sh` + exp7 `setup.sh`. No separate patch file |
| S9 | `documentation/…` | adds `documentation/archive/HighLevelDepiction.md` | The history of experiments 1–10 is kept as an archive rather than deleted |
| S10 | `requirements.txt` | pinned versions, adds `rl-agents @ git+…@84df15e`, `tensorboard`, `pytest`; drops `stable-baselines3`, `debugpy` | Reproducible installs |

Removed from this branch (still available in git history and on `main`): `experiments/1…6, 8, 9, 10`,
`experiments/compare_results.py` and `comparison_*.csv`, `example.py`, `intersection_debug.html`, `temperature_decay.png`,
and the non-exp7 clips. Full list with reasons: `code_mapping.MD` §4.

---

## 2. Findings that shape the tests

Measured on 2026-10-12 with the legacy code:

1. **Seeded evaluation is bit-exact reproducible** (`env.reset(seed=k)` with the reference checkpoint, CUDA). The same
   30 seeded episodes run twice gave identical results. *So evaluation can be regression-tested exactly, not just
   statistically.*
2. **Training is not reproducible as written.** rl-agents' `Evaluation.reset()` computes a seed but calls
   `env.reset()` without it, so traffic is always unseeded. When the env is seeded once before training
   (`env.reset(seed=0)` + seeding `random`/`numpy`/`torch`), **40 training episodes produce identical weights twice in a
   row** (CPU and GPU each reproducible; CPU and GPU differ from each other). *So a short CPU training run can be an exact
   regression test.*
3. Speed: about 0.3 s per evaluation episode with the model, about 0.27 s per random-policy episode. 200 test episodes take about 1 minute.

---

## 3. Tests

### 3.1 How one test suite covers both code bases

```
tests/adapters/legacy.py   ──┐   same small API:
tests/adapters/new.py      ──┼─► make_env(cfg) · build_agent(cfg, env) · load(agent, ckpt) · run_episode(policy, env, seed)
                             │   train(cfg, out_dir, episodes, seed) · evaluate(...) · demo(...) · q_values(agent, obs)
pytest --impl legacy|new   ──┘
```

- The **legacy adapter** imports `experiments/7_…/train.py` and `src/` and calls their functions unchanged. Where
  legacy code can't be seeded (its `run_episodes`, `train`), the adapter re-creates the same loop and adds only the
  seed calls.
- **Golden files** are recorded once from the legacy adapter (task a) and committed to `tests/golden/` (< 2 MB).
- The same tests run with `--impl new` in task d. Passing them means the migration preserved behaviour.

### 3.2 Functional tests (written and passing on the legacy code in task a)

| ID | Test | Pass criterion | Runtime |
|---|---|---|---|
| FT-1 | **Env contract**: reset/step, spaces, termination | obs shape `(15, 9)`; ego row `x=y=0, cos_h=1, sin_h=0`; `Discrete(3)`; episode ≤ 13 steps; outcome ∈ {arrived, crashed, stall} | s |
| FT-2 | **Golden env trace**: scripted action sequences, seeds 0–9 × (south entry, random entry) | every step's observation (`atol 1e-6`), reward, terminated/truncated, destination and outcome equal golden | s |
| FT-3 | **Golden policy trace**: reference checkpoint, seeds 0–19 south + 0–9 random spawn | actions and outcomes exact; Q-values `atol 1e-5` | ~10 s |
| FT-4 | **Evaluation regression**: 200 seeded episodes of the reference checkpoint through the evaluate path | per-episode results equal golden; summary/per-destination table equal golden; sanity: crash ≤ 12 %, arrive ≥ 55 % | ~1 min |
| FT-5 | **Random-policy baseline**: 100 seeded episodes | per-episode results equal golden | ~30 s |
| FT-6 | **Training run**: 40 episodes, seed 0, CPU | completes; produces `checkpoint-final.tar`, `episodes.csv` (40 rows, expected columns), `training_progress.html`, `config.json`, TensorBoard events; `episodes.csv` and final weights (`atol 1e-6`) equal golden | ~1 min |
| FT-7 | **Checkpoint round-trip**: train → save → load into a fresh agent | identical Q-values on golden observations | s |
| FT-8 | **Demo recording**: 1 episode | MP4 exists, 1200×600 frames (scene + Q-value panel), > 10 KB | ~10 s |
| FT-9 | **Live viewer** (`SDL_VIDEODRIVER=dummy`, marker `display`) | 1 episode runs without exception | ~10 s |
| FT-10 | `slow` **Full evaluation**: 1000 seeded episodes | within the 95 % CI of RESULTS.MD (crash 7 ± 2 %, arrive 63 ± 3 %) | ~5 min |
| FT-11 | `slow`, manual **Full re-training**: 10 000 episodes, new code, GPU | greedy eval over 1000 episodes: crash ≤ 10 %, arrive ≥ 58 %. Statistical only, because the original run was unseeded | ~2 h |

Default `pytest` runs FT-1…FT-9 in about 4 minutes. `pytest -m slow` adds FT-10; FT-11 is run by hand once in task d.

### 3.3 Planned functionality changes, each with a unit test (needs your approval)

| ID | Change | Unit test(s) |
|---|---|---|
| C1 | One `episode_outcome(info)` replaces 4 copies; drops the never-set `is_success` fallback | table-driven: arrived / crashed / stall / arrived+crashed (arrived wins, as in legacy); identical to the legacy expression on all golden `info` dicts |
| C2 | One `make_env(cfg, render_mode)` replaces 2 factories; no temp file in the source dir | `env.unwrapped.config` identical to both legacy factories; same first observation for the same seed |
| C3 | Config split into `env.json` / `model_conf.json` / `train.json` / `evaluate.json`, **deep** merge (legacy merge is shallow), CLI `--set a.b=c` | merged result equals the reference `config.json` exactly; nested override changes only the target key (legacy replaced the whole sub-dict); unknown key raises an error |
| C4 | Make implicit highway-env defaults explicit in `env.json` (action type + `target_speeds [0, 4.5, 9]`, `policy_frequency 1`, `simulation_frequency 15`) | resolved env config identical to the legacy one |
| C5 | Remove the unreachable `_agent_reward` wrong-destination override | unit: on golden traces the reward equals parent `IntersectionEnv._agent_reward`; route-following ego always arrives at `route[-1][1]` |
| C6 | Training seeds the env (`--seed`), working around the rl-agents seeding bug; evaluation seeds episode *i* with `seed_base + i` | same seed gives identical `episodes.csv` (trimmed to 5 episodes); different seeds give different results |
| C7 | Evaluation output: `episodes.csv` (clean) + `summary.json`, instead of one CSV with appended summary rows | `report.summarize()` on a hand-built list gives known percentages; per-destination counts sum to the total; stall = neither arrived nor crashed; values equal the legacy console numbers on golden FT-4 data |
| C8 | Demo writes into a new run dir and never deletes | output dir created; pre-existing files untouched |
| C9 | Checkpoint sha256 check on load | correct hash loads; corrupted byte raises `ChecksumError` |
| C10 | Gym id stays `intersection-random-spawn-v0`, entry point becomes `src.simulation…` | `gym.make` works from any CWD |
| C11 | Remove `--test-only`, the `saved_models` walk and `load_agent_config` | covered by C3 and the CLI parsing tests |
| C12 | *(optional)* `--init-from CKPT` warm-start for training. The legacy `--recover-from` silently ignores this case | starting weights equal the checkpoint; training proceeds |
| C13 | *(optional)* Vectorise `EgoCentricWrapper` (NumPy instead of a Python loop) | equal to the legacy loop on 10 000 random observations incl. absent rows (`atol 1e-6`); rotation invariance: rotating the whole scene by θ gives the same output |

Unit tests for code that moves **unchanged** (`EgoCentricWrapper`, `TrainingTracker`, `plotting.rolling_mean`/HTML
generation, `RandomSpawnIntersectionEnv` spawn/destination rules) are also written in task b, run against legacy first,
then against new.

---

## 4. Work plan

### Task 0: preparation (small, on this branch)
- 0.1 Record the reference checkpoint's sha256 (commit the hash only). **Back up the `.tar` outside the repo** (e.g. another disk or cloud drive): it is the only copy, and you've decided not to put it in git.
- 0.2 Restore `experiments/7_…/default_config.json` to the reference config (gamma 0.95, memory 15000, eval 1000). Today it holds a later 5 Hz trial.
- 0.3 Add `pytest` to the venv; create `tests/` skeleton, `conftest.py` with `--impl` option and markers (`slow`, `display`).

### Task a: functional tests on the legacy structure
- a.1 Write `tests/adapters/legacy.py` (adapter over the legacy code, seeding added only in the adapter).
- a.2 Write the golden recorder (`tests/golden/record.py`, later reused as `debug/trace.py`) and record golden files for FT-2…FT-6.
- a.3 Implement FT-1…FT-9 (+ FT-10 marked slow).
- a.4 Run twice on legacy; both runs must pass identically (proves determinism of the goldens). Commit.

### Task b: unit tests
- b.1 Unit tests for code that moves unchanged, run on legacy.
- b.2 Unit tests for the approved changes C1–C13. They state the new behaviour and use the legacy function as the oracle where behaviour must be equal. On legacy these are `xfail` until the new code exists.
- b.3 Commit.

### Task c: migrate to the new architecture
- c.1 Scaffold: `src/` package, minimal `pyproject.toml`, pinned `requirements.txt`, root `setup.sh` with all installs + inline patches, `.gitignore` (`runs/`, `src/models/checkpoints/*.tar`; exception for the documentation CSVs).
- c.2 `common/` (config, run_dir, outcomes, rollout).
- c.3 `simulation/` (env, wrapper, factory, `env.json`).
- c.4 `models/` (build/load agent, checksum, `model_conf.json`; copy the local checkpoint into `src/models/checkpoints/`).
- c.5 `train/` (`train.py`, `train.json`, tracker, seeding).
- c.6 `evaluate/` (`evaluate.py` incl. `--policy random`, `report.py`, `evaluate.json`).
- c.7 `visualize/` (plotting, demo, viewer) and `debug/trace.py`.
- c.8 `tests/adapters/new.py`.
- The legacy `experiments/7_…` folder stays untouched during task c, so tests can always compare.

### Task d: verify the migration
- d.1 `pytest --impl new` (unit + FT-1…FT-9): everything green, goldens exact.
- d.2 `pytest --impl new -m slow` (FT-10, 1000 episodes).
- d.3 FT-11 full re-training with the new code (~2 h, GPU), compared against RESULTS.MD.
- d.4 Delete `experiments/` and the other legacy files; re-run `pytest --impl new` to confirm nothing depended on them.
- d.5 Final docs: `CODE_STRUCTURE.MD` (status → current), `README.md` (setup + usage), `CLAUDE.md` (rewritten for the new layout), archive `HighLevelDepiction.md`.

- d.6 Apply the test-retention decision (§5).

Commits at the end of each task (0, a, b, c, d) on branch `cleanup_12_10_26`; nothing pushed without your OK.

---

## 5. What happens to `tests/` after the migration

Yes, it can be deleted once task d passes. Recommendation: **delete only the migration scaffolding and keep the rest**.

| Part | Purpose after migration | Recommendation |
|---|---|---|
| `tests/adapters/legacy.py`, `--impl` switch | Only compares old vs new code | **Delete** (the legacy code is gone after d.4) |
| Unit tests using a legacy function as the oracle | Only prove equivalence during migration | **Delete** those assertions; keep the behavioural ones |
| `tests/unit/` (outcome, config merge, wrapper invariants, report math, checksum) | Catch bugs while you develop the algorithm further | **Keep** (seconds to run) |
| FT-1, FT-6, FT-7, FT-8 (env contract, short training, checkpoint round-trip, demo) | Smoke test that the pipeline still runs end to end | **Keep** (~2 min) |
| Golden traces FT-2…FT-5 | Detect *any* change in env or policy behaviour | Keep, but **re-record on purpose** whenever you intentionally change the env/reward/observation; that will happen often as you develop the algorithm |

Deleting everything is also fine if you prefer a minimal repo. The only cost is losing the quick "did I break something?"
check during further development.
