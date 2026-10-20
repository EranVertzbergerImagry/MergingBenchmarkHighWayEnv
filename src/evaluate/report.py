"""Evaluation statistics and output files (episodes.csv + summary.json)."""
import csv
import json
from collections import defaultdict

from src.common.outcomes import ARRIVED, CRASHED, STALL

ROW_FIELDS = ["episode", "seed", "entry", "destination", "outcome", "steps", "reward", "crashed", "arrived"]


def _stats(rows):
    n = len(rows)
    counts = {o: sum(r["outcome"] == o for r in rows) for o in (ARRIVED, CRASHED, STALL)}
    stats = {"episodes": n, **counts}
    stats.update({f"{o}_pct": 100 * counts[o] / n for o in counts})
    return stats


def _grouped(rows, key):
    groups = defaultdict(list)
    for r in rows:
        groups[r[key]].append(r)
    return {k: _stats(v) for k, v in sorted(groups.items())}


def summarize(rows):
    """Overall, per-destination and per-entry arrive / crash / stall counts and percentages.

    Every episode has exactly one outcome (arrival wins over a simultaneous crash), so the percentages sum to 100.
    """
    summary = _stats(rows)
    summary["avg_reward"] = sum(r["reward"] for r in rows) / len(rows)
    summary["per_destination"] = _grouped(rows, "destination")
    summary["per_entry"] = _grouped(rows, "entry")
    return summary


def write_report(out_dir, rows, summary):
    with open(out_dir / "episodes.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=ROW_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)


def _table(title, groups):
    lines = [f"  {title:<6} {'Episodes':>8} {'Arrived':>8} {'Crashed':>8} {'Stall':>8}", f"  {'-' * 42}"]
    for name, s in groups.items():
        lines.append(f"  {name:<6} {s['episodes']:>8} {s['arrived_pct']:>7.0f}% {s['crashed_pct']:>7.0f}% "
                     f"{s['stall_pct']:>7.0f}%")
    return lines


def format_report(summary):
    n = summary["episodes"]
    lines = [f"  Arrived: {summary['arrived']}/{n} ({summary['arrived_pct']:.0f}%)  "
             f"Crashed: {summary['crashed']}/{n} ({summary['crashed_pct']:.0f}%)  "
             f"Stall: {summary['stall']}/{n} ({summary['stall_pct']:.0f}%)  "
             f"Avg reward: {summary['avg_reward']:.2f}", ""]
    lines += _table("Dest", summary["per_destination"])
    if len(summary["per_entry"]) > 1:
        lines += [""] + _table("Entry", summary["per_entry"])
    return "\n".join(lines)
