"""Phase 0: is this recording good enough to work with?"""

from pathlib import Path

import cv2
import numpy as np

from guitarvision.hand import HandTracker
from guitarvision.media import load_audio, video_info

DETECT_WIDTH = 1920


def check(video: Path, out_dir: Path, samples: int = 6) -> dict:
    """Measure the clip and save a few frames with the detected hands drawn on."""
    info = video_info(video)
    audio = load_audio(video)
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise RuntimeError(f"cannot open {video}")
    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    keep = set(np.linspace(0, max(total - 1, 0), samples).astype(int))
    out_dir.mkdir(parents=True, exist_ok=True)

    frames = with_hand = with_two = 0
    brightness, sharpness = [], []
    timestamp = -1
    start_ms = end_ms = 0.0
    with HandTracker() as tracker:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            # Phones vary the frame rate, so use each frame's own time.
            end_ms = capture.get(cv2.CAP_PROP_POS_MSEC)
            start_ms = end_ms if frames == 0 else start_ms
            timestamp = max(int(end_ms), timestamp + 1)  # must strictly increase
            height, width = frame.shape[:2]  # after any rotation
            scale = min(DETECT_WIDTH / width, 1.0)
            small = cv2.resize(frame, None, fx=scale, fy=scale) if scale < 1 else frame
            hands = [
                [(x / scale, y / scale) for x, y in hand]
                for hand in tracker.detect(cv2.cvtColor(small, cv2.COLOR_BGR2RGB), timestamp)
            ]
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            brightness.append(gray.mean())
            sharpness.append(cv2.Laplacian(gray, cv2.CV_64F).var())
            with_hand += bool(hands)
            with_two += len(hands) == 2
            if frames in keep:
                for hand in hands:
                    for x, y in hand:
                        cv2.circle(frame, (int(x), int(y)), 5, (0, 255, 0), -1)
                cv2.imwrite(str(out_dir / f"frame_{frames:05d}.jpg"), frame)
            frames += 1
    capture.release()

    peak = float(np.abs(audio).max()) if audio.size else 0.0
    seconds = (end_ms - start_ms) / 1000 + 1 / fps if frames else 0.0
    warnings = []
    if width < height:
        warnings.append("portrait video: turn the phone sideways")
    if info["hdr"]:
        warnings.append("HDR video: turn off Settings > Camera > Record Video > HDR Video")
    if width < 3840:
        warnings.append("below 4K: high frets will be harder to tell apart")
    if frames and frames / seconds < 50:
        warnings.append("below 60 fps: fast playing will blur")
    return {
        "size": f"{width}x{height}",
        "codec": info["codec"],
        "fps": round(frames / seconds, 1) if frames else 0.0,
        "seconds": round(seconds, 1),
        "audio_seconds": round(audio.size / 16000, 1),
        "audio_peak": round(peak, 3),
        "hand_seen": f"{with_hand / max(frames, 1):.0%}",
        "both_hands_seen": f"{with_two / max(frames, 1):.0%}",
        "brightness_0_255": round(float(np.mean(brightness)), 1) if brightness else 0.0,
        "sharpness": round(float(np.median(sharpness)), 1) if sharpness else 0.0,
        "frames_saved_to": str(out_dir),
        "warnings": "; ".join(warnings) or "none",
    }
