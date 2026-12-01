"""Demo recording and live viewer."""
import pytest
from moviepy import VideoFileClip


def test_demo_recording(impl, ref_agent, ref_config, tmp_path):
    agent, _ = ref_agent
    videos = impl.demo(ref_config["env"], agent, 1, tmp_path)
    assert len(videos) == 1
    with VideoFileClip(str(videos[0])) as clip:
        assert list(clip.size) == [1200, 600]  # scene + Q-value panel
        assert clip.duration > 0


@pytest.mark.display
def test_live_viewer(impl, ref_agent, ref_config):
    agent, _ = ref_agent
    impl.visualize(ref_config["env"], agent, 1)


@pytest.fixture(scope="module")
def sac_agent():
    from src.models.sb3_agents import build_sb3_agent
    from src.simulation.env_factory import make_env
    import helpers as H
    config = H.continuous_test_config("sac")
    env = make_env(config["env"])
    agent = build_sb3_agent(config["agent"], env, seed=0)
    env.close()
    return agent, config


def test_continuous_demo_recording(impl, sac_agent, tmp_path):
    """Scene with attention + speed panel (same 1200x600 layout as the DQN)."""
    agent, config = sac_agent
    videos = impl.demo(config["env"], agent, 1, tmp_path)
    assert len(videos) == 1
    with VideoFileClip(str(videos[0])) as clip:
        assert list(clip.size) == [1200, 600]
        assert clip.duration > 0


@pytest.mark.display
def test_continuous_live_viewer(impl, sac_agent):
    agent, config = sac_agent
    impl.visualize(config["env"], agent, 1)
