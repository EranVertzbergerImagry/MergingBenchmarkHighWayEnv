"""FT-8, FT-9: demo recording and live viewer."""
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
