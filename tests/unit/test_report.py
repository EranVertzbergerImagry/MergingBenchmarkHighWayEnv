"""C7: evaluation statistics and output files."""
import csv
import json

import pytest

pytestmark = pytest.mark.new_only


def row(i, outcome, dest, reward, entry="o0"):
    return {"episode": i, "seed": 100 + i, "steps": 10, "reward": reward, "crashed": outcome == "crashed",
            "arrived": outcome == "arrived", "outcome": outcome, "destination": dest, "entry": entry}


ROWS = [row(1, "arrived", "o1", 5.0), row(2, "crashed", "o1", -5.0), row(3, "stall", "o2", 1.0),
        row(4, "arrived", "o2", 7.0, entry="o3")]


def test_summarize_counts_and_percentages():
    from src.evaluate.report import summarize
    s = summarize(ROWS)
    assert (s["episodes"], s["arrived"], s["crashed"], s["stall"]) == (4, 2, 1, 1)
    assert (s["arrived_pct"], s["crashed_pct"], s["stall_pct"]) == (50.0, 25.0, 25.0)
    assert s["avg_reward"] == pytest.approx(2.0)
    assert s["per_destination"]["o1"] == {"episodes": 2, "arrived": 1, "crashed": 1, "stall": 0,
                                          "arrived_pct": 50.0, "crashed_pct": 50.0, "stall_pct": 0.0}
    assert sum(d["episodes"] for d in s["per_destination"].values()) == 4
    assert set(s["per_entry"]) == {"o0", "o3"}


def test_write_report(tmp_path):
    from src.evaluate.report import summarize, write_report
    summary = summarize(ROWS)
    write_report(tmp_path, ROWS, summary)
    with open(tmp_path / "episodes.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    assert [r["outcome"] for r in rows] == ["arrived", "crashed", "stall", "arrived"]
    assert json.loads((tmp_path / "summary.json").read_text()) == summary


def test_format_report_mentions_every_destination():
    from src.evaluate.report import format_report, summarize
    text = format_report(summarize(ROWS))
    assert "Arrived: 2/4 (50%)" in text and "o1" in text and "o2" in text
