import subprocess

import numpy as np
import pytest

from guitarvision import media
from guitarvision.check import check


def ffmpeg(*args):
    subprocess.run(["ffmpeg", "-v", "error", "-y", *map(str, args)], check=True)


@pytest.fixture(scope="module")
def phone_clip(tmp_path_factory):
    """HEVC .mov stored sideways with a rotation tag, audio starting 0.5 s late."""
    folder = tmp_path_factory.mktemp("phone")
    ffmpeg("-f", "lavfi", "-i", "color=gray:s=360x640:r=60:d=2",
           "-c:v", "libx265", "-x265-params", "log-level=error", "-tag:v", "hvc1", folder / "raw.mov")
    ffmpeg("-display_rotation", "90", "-i", folder / "raw.mov",
           "-itsoffset", "0.5", "-f", "lavfi", "-i", "sine=frequency=330:duration=1.5",
           "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", folder / "clip.mov")
    return folder / "clip.mov"


def test_audio_stays_on_the_video_clock(phone_clip):
    audio = media.load_audio(phone_clip)
    first_sound = np.argmax(np.abs(audio) > 0.01) / media.SAMPLE_RATE
    assert first_sound == pytest.approx(0.5, abs=0.05)


def test_check_reads_a_phone_clip(phone_clip, tmp_path):
    report = check(phone_clip, tmp_path)
    assert report["size"] == "640x360"  # rotation applied
    assert report["codec"] == "hevc"
    assert report["fps"] == pytest.approx(60, abs=1)
    assert report["seconds"] == pytest.approx(2, abs=0.1)
