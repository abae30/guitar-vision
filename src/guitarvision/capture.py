"""Record the webcam and microphone together with ffmpeg (macOS)."""

import subprocess
import time
from pathlib import Path

CAMERA = "FaceTime HD Camera"
MICROPHONE = "MacBook Pro Microphone"


def list_devices() -> str:
    result = subprocess.run(
        ["ffmpeg", "-hide_banner", "-f", "avfoundation", "-list_devices", "true", "-i", ""],
        capture_output=True, text=True,
    )
    return "\n".join(line.split("] ", 1)[-1] for line in result.stderr.splitlines() if "[AVFoundation" in line)


def command(path: Path, seconds: float, camera: str, microphone: str, size: str) -> list[str]:
    return [
        "ffmpeg", "-hide_banner", "-loglevel", "warning", "-n",
        "-f", "avfoundation", "-framerate", "30", "-video_size", size, "-pixel_format", "nv12",
        "-i", f"{camera}:{microphone}",
        "-t", str(seconds),
        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "18", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k",
        str(path),
    ]


def record(path: Path, seconds: float, camera: str = CAMERA, microphone: str = MICROPHONE,
           size: str = "1920x1080", countdown: int = 3) -> None:
    if path.exists():
        raise FileExistsError(f"{path} already exists; pick another name")
    path.parent.mkdir(parents=True, exist_ok=True)
    for left in range(countdown, 0, -1):
        print(f"Recording in {left}...", flush=True)
        time.sleep(1)
    print(f"RECORDING for {seconds:g}s. Clap once, then play.", flush=True)
    if subprocess.run(command(path, seconds, camera, microphone, size)).returncode:
        raise RuntimeError(
            "ffmpeg could not record. Check that your terminal has Camera and Microphone "
            "permission in System Settings > Privacy & Security, and run `guitarvision devices`."
        )
    print(f"Saved {path}")
