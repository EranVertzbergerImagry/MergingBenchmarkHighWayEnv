"""TrainingTracker CSV logging and training plot generation."""
from types import SimpleNamespace

ROUTE = [("o0", "ir0", 0), ("ir0", "il2", 0), ("il2", "o2", 0)]
FAKE_ENV = SimpleNamespace(unwrapped=SimpleNamespace(vehicle=SimpleNamespace(route=ROUTE)))
ARRIVED = {"crashed": False, "rewards": {"arrived_reward": 1}}
CRASHED = {"crashed": True, "rewards": {"arrived_reward": 0}}
RUNNING = {"crashed": False, "rewards": {"arrived_reward": 0}}


def feed(tracker, episode, rewards, final_info):
    for i, r in enumerate(rewards):
        last = i == len(rewards) - 1
        info = final_info if last else RUNNING
        tracker.step_callback(episode, FAKE_ENV, None, (None, r, last and final_info is not RUNNING,
                                                        last and final_info is RUNNING, info), None)


def test_tracker_writes_one_row_per_episode(impl, tmp_path):
    csv_path, plot_path = tmp_path / "episodes.csv", tmp_path / "progress.html"
    tracker = impl.make_tracker(csv_path, plot_path=plot_path, plot_interval=2)
    feed(tracker, 0, [1.0, 1.0, 1.5], ARRIVED)
    feed(tracker, 1, [0.5, -5.0], CRASHED)
    feed(tracker, 2, [0.0] * 4, RUNNING)
    assert csv_path.read_text().splitlines() == [
        "episode,reward,length,crashed,arrived,destination",
        "1,3.5000,3,False,True,o2",
        "2,-4.5000,2,True,False,o2",
        "3,0.0000,4,False,False,o2",
    ]
    assert 'http-equiv="refresh"' in plot_path.read_text()


def write_episodes(path, n=60):
    lines = ["episode,reward,length,crashed,arrived,destination"]
    lines += [f"{i},{(i % 7) - 2:.4f},{5 + i % 9},False,True,o1" for i in range(1, n + 1)]
    path.write_text("\n".join(lines) + "\n")


def test_training_plot(impl, tmp_path):
    csv_path = tmp_path / "episodes.csv"
    write_episodes(csv_path)
    impl.plot_training(csv_path, tmp_path / "live.html", auto_refresh=True)
    impl.plot_training(csv_path, tmp_path / "final.html", auto_refresh=False)
    assert 'http-equiv="refresh"' in (tmp_path / "live.html").read_text()
    final = (tmp_path / "final.html").read_text()
    assert 'http-equiv="refresh"' not in final and "plotly" in final.lower()
