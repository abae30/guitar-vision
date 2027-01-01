"""Reading audio out of video files with ffmpeg."""

import json
import subprocess
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16000  # what the pitch model expects


def load_audio(path: str | Path, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    if not Path(path).is_file():
        raise FileNotFoundError(f"no such file: {path}")
    result = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:a:0", "-ac", "1",
         # Pad or trim so sample 0 is time 0 of the file, matching the video.
         "-af", "aresample=async=1:first_pts=0",
         "-ar", str(sample_rate), "-f", "f32le", "-"],
        capture_output=True,
    )
    if result.returncode:
        raise RuntimeError(f"ffmpeg could not read {path}: {result.stderr.decode().strip()}")
    return np.frombuffer(result.stdout, dtype=np.float32).copy()


VIDEO_SUFFIXES = {".mov", ".mp4", ".m4v"}
HDR_TRANSFERS = {"arib-std-b67", "smpte2084"}


def video_info(path: str | Path) -> dict:
    """Codec and HDR flag of the first video stream."""
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=codec_name,color_transfer", "-of", "json", str(path)],
        capture_output=True,
    )
    streams = json.loads(result.stdout or b"{}").get("streams") if not result.returncode else None
    if not streams:
        raise RuntimeError(f"no video found in {path}")
    return {
        "codec": streams[0].get("codec_name", "unknown"),
        "hdr": streams[0].get("color_transfer") in HDR_TRANSFERS,
    }


PROXY_FPS = 30


def probe(path: Path) -> dict:
    """Length in seconds, and whether there is a picture and a sound track."""
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration:stream=codec_type", "-of", "json", str(path)],
        capture_output=True,
    )
    if result.returncode:
        raise RuntimeError("this file is not a video that can be read")
    data = json.loads(result.stdout)
    kinds = {s.get("codec_type") for s in data.get("streams", [])}
    return {
        "duration": float(data.get("format", {}).get("duration", 0)),
        "video": "video" in kinds, "audio": "audio" in kinds,
    }


def make_proxy(video: Path, out: Path, progress=lambda fraction: None) -> None:
    """Write a 1080p, 30 fps H.264 copy whose frame n is exactly at n/30 seconds.

    Browsers can play and seek it, and it is far quicker to analyse than 4K.
    """
    duration = probe(video)["duration"] or 1.0
    partial = out.with_suffix(".part.mp4")
    filters = (
        f"fps={PROXY_FPS}:start_time=0,scale=w='min(1920,iw)':h=-2:out_color_matrix=bt709:out_range=tv,format=yuv420p,"
        "setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709"
    )
    hardware = (["-hwaccel", "videotoolbox"], ["-c:v", "h264_videotoolbox", "-b:v", "14M"])
    software = ([], ["-c:v", "libx264", "-preset", "veryfast", "-crf", "18"])
    for before, encoder in (hardware, software):
        process = subprocess.Popen(
            ["ffmpeg", "-v", "error", "-nostdin", "-y", *before, "-i", str(video),
             "-map", "0:v:0", "-map", "0:a:0", "-vf", filters, *encoder, "-g", "15",
             "-af", "aresample=async=1:first_pts=0", "-c:a", "aac", "-b:a", "160k",
             "-movflags", "+faststart", "-progress", "pipe:1", str(partial)],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
        )
        for line in process.stdout:
            key, _, value = line.strip().partition("=")
            if key == "out_time_us" and value.isdigit():
                progress(min(int(value) / 1e6 / duration, 1.0))
        if process.wait() == 0:
            partial.replace(out)
            return
    partial.unlink(missing_ok=True)
    raise RuntimeError("ffmpeg could not convert this video")
