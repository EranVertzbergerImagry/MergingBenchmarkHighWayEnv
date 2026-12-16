"""Run the training matrix {algorithm profile} x {seed} as parallel ``train_continuous`` processes.

    python -m src.train.run_matrix --algos sac td3 ppo_v3 --seeds 1-3 --steps 300000 --max-parallel 6
    python -m src.train.run_matrix --algos sac --seeds 1 2 5 --set agent.hyperparameters.learning_rate=1e-4
    python -m src.train.run_matrix --algos ppo_v4 --seeds 1-3 --name ppo_v4_try
    python -m src.train.run_matrix --resume runs/matrix/<timestamp>_step1     # rerun only what didn't finish
    python -m src.train.run_matrix --algos sac td3 ppo_v3 --seeds 1-5 --dry-run  # print the commands

Layout of a matrix directory (default ``runs/matrix/<timestamp>_<description>/``, description from ``train.json``
or ``--set description=...``; ``--name`` overrides it)::

    matrix.json                       the arguments and run names, so --resume can repeat them
    <profile>_<description>_seed-<NN>/      one train_continuous run directory per job (e.g. ppo_v4_Improving_PPO_seed-01)
    <profile>_<description>_seed-<NN>.log   its stdout / stderr
    matrix_summary.csv                one row per job: status, wall time, final evaluation
    matrix_summary.json               per-profile mean / std over seeds of the final evaluation

``--algos`` takes profile names (``train/algos/<profile>.json``); the ``algo`` column / key of the summaries is the
profile name.

A job counts as done when its ``evaluation/summary.json`` exists; done jobs are skipped. An unfinished job's
directory is renamed to ``<name>.incomplete-<k>`` (never deleted) before the job is run again.
"""
import argparse
import csv
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from src.common.config import continuous_profiles, load_config
from src.common.run_dir import make_run_dir
from src.train.train_continuous import run_name

SUMMARY_FIELDS = ("algo", "seed", "run", "status", "returncode", "wall_time_s",
                  "arrived_pct", "crashed_pct", "stall_pct", "avg_reward")
METRICS = ("arrived_pct", "crashed_pct", "stall_pct", "avg_reward")


def parse_seeds(tokens):
    """``["1-3", "7"]`` -> ``[1, 2, 3, 7]``."""
    seeds = []
    for token in tokens:
        first, sep, last = str(token).partition("-")
        seeds.extend(range(int(first), int(last) + 1) if sep else [int(first)])
    return sorted(dict.fromkeys(seeds))


MAX_DEFAULT_THREADS = 4
DEFAULT_MAX_PARALLEL = 1  # one run at a time: a PPO run alone uses 16 env workers (see MACHINE_COMPUTE_LIMITS.md)


def default_threads(max_parallel):
    """Torch / OpenMP threads per run: CPU count / runs, capped at 4. The tiny networks gain nothing from more
    threads, and uncapped values oversubscribe the machine when several matrices (or PPO's 16 env workers) run."""
    return max(1, min(MAX_DEFAULT_THREADS, (os.cpu_count() or 1) // max_parallel))


def plan_jobs(algos, seeds, sets=()):
    """One job per (algo, seed), named ``<profile>_<description>_seed-<NN>`` (``run_name``)."""
    jobs = []
    for algo in algos:
        config = load_config(sets=sets, algo=algo)
        for seed in seeds:
            jobs.append({"algo": algo, "seed": seed, "name": run_name(config, seed), "notes": config["notes"]})
    return jobs


def job_command(job, out_dir, steps=None, sets=(), torch_threads=None, extra=()):
    cmd = [sys.executable, "-m", "src.train.train_continuous", "--algo", job["algo"], "--seed", str(job["seed"]),
           "--out", str(Path(out_dir) / job["name"])]
    if steps is not None:
        cmd += ["--steps", str(steps)]
    if torch_threads:
        cmd += ["--torch-threads", str(torch_threads)]
    for expr in sets:
        cmd += ["--set", expr]
    return cmd + list(extra)


def is_done(run_dir):
    return (Path(run_dir) / "evaluation" / "summary.json").exists()


def set_aside(run_dir):
    """Rename an unfinished run directory to ``<name>.incomplete-<k>``; returns the new path (or None)."""
    run_dir = Path(run_dir)
    if not run_dir.exists():
        return None
    k = 1
    while run_dir.with_name(f"{run_dir.name}.incomplete-{k}").exists():
        k += 1
    target = run_dir.with_name(f"{run_dir.name}.incomplete-{k}")
    run_dir.rename(target)
    return target


def run_job(job, out_dir, cmd, threads_env):
    log = Path(out_dir) / f"{job['name']}.log"
    start = time.time()
    with open(log, "w") as f:
        proc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=threads_env)
    return {**job, "returncode": proc.returncode, "wall_time_s": round(time.time() - start, 1)}


def collect(jobs, out_dir, results=None):
    """Summary rows for every job (from its run directory), plus per-algorithm mean / std of finished jobs."""
    results = {(r["algo"], r["seed"]): r for r in (results or [])}
    rows = []
    for job in jobs:
        run_dir = Path(out_dir) / job["name"]
        result = results.get((job["algo"], job["seed"]), {})
        row = {"algo": job["algo"], "seed": job["seed"], "run": job["name"],
               "returncode": result.get("returncode", ""), "wall_time_s": result.get("wall_time_s", "")}
        if is_done(run_dir):
            with open(run_dir / "evaluation" / "summary.json") as f:
                summary = json.load(f)
            row.update(status="ok", **{k: summary[k] for k in METRICS})
            if row["wall_time_s"] == "" and (run_dir / "manifest.json").exists():
                row["wall_time_s"] = json.loads((run_dir / "manifest.json").read_text()).get("wall_time_s", "")
        else:
            row.update(status="failed" if result else "missing", **dict.fromkeys(METRICS, ""))
        rows.append(row)
    per_algo = {}
    for algo in dict.fromkeys(j["algo"] for j in jobs):
        done = [r for r in rows if r["algo"] == algo and r["status"] == "ok"]
        per_algo[algo] = {"runs": len(done), "seeds": [r["seed"] for r in done]}
        for k in METRICS:
            values = np.array([r[k] for r in done], dtype=float)
            per_algo[algo][k] = {"mean": float(values.mean()) if len(values) else None,
                                 "std": float(values.std(ddof=1)) if len(values) > 1 else None}
    return rows, per_algo


def write_summary(out_dir, rows, per_algo):
    with open(Path(out_dir) / "matrix_summary.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    with open(Path(out_dir) / "matrix_summary.json", "w") as f:
        json.dump(per_algo, f, indent=2)


def format_summary(rows, per_algo):
    lines = [f"  {'run':<24} {'status':<8} {'arrived':>8} {'crashed':>8} {'stall':>8} {'reward':>8} {'time':>8}"]
    for r in rows:
        if r["status"] == "ok":
            lines.append(f"  {r['run']:<24} {r['status']:<8} {r['arrived_pct']:>7.1f}% {r['crashed_pct']:>7.1f}% "
                         f"{r['stall_pct']:>7.1f}% {r['avg_reward']:>8.2f} {float(r['wall_time_s'] or 0) / 60:>6.0f} m")
        else:
            lines.append(f"  {r['run']:<24} {r['status']:<8}")
    lines.append("")
    for algo, s in per_algo.items():
        if s["runs"]:
            def ms(k):
                std = s[k]["std"]
                return f"{s[k]['mean']:.1f}" + (f" ± {std:.1f}" if std is not None else "")
            lines.append(f"  {algo.upper():<4} ({s['runs']} seeds)  arrived {ms('arrived_pct')} %   "
                         f"crashed {ms('crashed_pct')} %   stall {ms('stall_pct')} %   reward {ms('avg_reward')}")
    return "\n".join(lines)


def build_parser():
    parser = argparse.ArgumentParser(description="Run train_continuous for every (algorithm, seed) in parallel")
    parser.add_argument("--algos", nargs="+", choices=continuous_profiles(),
                        help="algorithm profiles to train (train/algos/<profile>.json)")
    parser.add_argument("--seeds", nargs="+", help="seeds, e.g. 1-5 or 1 2 3")
    parser.add_argument("--steps", type=int, help="env steps per run (default: the profile's train.total_timesteps)")
    parser.add_argument("--set", action="append", default=[], metavar="KEY.PATH=VALUE",
                        help="config override passed to every run (must exist in every algo's profile)")
    parser.add_argument("--max-parallel", type=int,
                        help=f"number of runs at the same time (default {DEFAULT_MAX_PARALLEL}; "
                             f"with --resume: the saved value)")
    parser.add_argument("--torch-threads", type=int,
                        help="torch / OpenMP threads per run (default: CPU count / max-parallel, at most 4)")
    parser.add_argument("--name", help="suffix of the matrix directory name (default: description from train.json)")
    parser.add_argument("--out", help="matrix directory (default: runs/matrix/<timestamp>_<name>)")
    parser.add_argument("--resume", help="matrix directory to resume: repeats its matrix.json arguments")
    parser.add_argument("--dry-run", action="store_true", help="print the commands without running them")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.resume:
        out_dir = Path(args.resume)
        saved = json.loads((out_dir / "matrix.json").read_text())
        algos, seeds, steps, sets = saved["algos"], saved["seeds"], saved["steps"], saved["set"]
        max_parallel, torch_threads = args.max_parallel or saved["max_parallel"], saved.get("torch_threads")
    else:
        if not args.algos or not args.seeds:
            raise SystemExit("--algos and --seeds are required (or --resume)")
        algos, seeds, steps, sets = args.algos, parse_seeds(args.seeds), args.steps, args.set
        max_parallel, torch_threads = args.max_parallel or DEFAULT_MAX_PARALLEL, args.torch_threads
        out_dir = None
    torch_threads = torch_threads or default_threads(max_parallel)
    jobs = plan_jobs(algos, seeds, sets)  # fails early on a bad --set or algo
    if args.resume and "names" in saved:  # keep the original run names even if train.json changed since
        jobs = [dict(j, name=saved["names"][f"{j['algo']}/{j['seed']}"]) for j in jobs]

    if args.dry_run:
        for job in jobs:
            print(" ".join(job_command(job, out_dir or "runs/matrix/<timestamp>", steps, sets, torch_threads)))
        return None
    if out_dir is None:
        out_dir = Path(args.out) if args.out else make_run_dir(
            "matrix", args.name or load_config(sets=sets, algo=algos[0])["description"])
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "matrix.json").write_text(json.dumps(
            {"algos": algos, "seeds": seeds, "steps": steps, "set": sets, "max_parallel": max_parallel,
             "torch_threads": torch_threads, "names": {f"{j['algo']}/{j['seed']}": j["name"] for j in jobs}},
            indent=2))

    todo = [j for j in jobs if not is_done(out_dir / j["name"])]
    print(f"=== Matrix {out_dir}: {len(jobs)} runs, {len(jobs) - len(todo)} already done, {len(todo)} to run, "
          f"{max_parallel} in parallel, {torch_threads} torch threads each")
    if jobs[0]["notes"]:
        print(f"    notes: {jobs[0]['notes']}")
    for job in todo:
        moved = set_aside(out_dir / job["name"])
        if moved:
            print(f"  unfinished {job['name']} moved to {moved.name}")
    threads_env = {**os.environ, "OMP_NUM_THREADS": str(torch_threads), "MKL_NUM_THREADS": str(torch_threads)}

    def launch(job):
        print(f"  start {job['name']}")
        result = run_job(job, out_dir, job_command(job, out_dir, steps, sets, torch_threads), threads_env)
        status = "ok" if result["returncode"] == 0 else f"FAILED (exit {result['returncode']}, see {job['name']}.log)"
        print(f"  end   {job['name']}: {status}, {result['wall_time_s'] / 60:.1f} min")
        return result

    with ThreadPoolExecutor(max_workers=max_parallel) as pool:
        results = list(pool.map(launch, todo))
    rows, per_algo = collect(jobs, out_dir, results)
    write_summary(out_dir, rows, per_algo)
    print(format_summary(rows, per_algo))
    print(f"  Summary: {out_dir / 'matrix_summary.csv'}")
    return out_dir


if __name__ == "__main__":
    main()
