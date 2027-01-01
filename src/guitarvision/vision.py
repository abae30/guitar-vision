"""Where the fingertips are on the board, and what that says about each note."""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from guitarvision import fretboard
from guitarvision.cache import cached
from guitarvision.hand import HandTracker
from guitarvision.media import PROXY_FPS
from guitarvision.theory import Position

VERSION = 3  # of the saved analysis
FINGERTIPS = (8, 12, 16, 20)  # index, middle, ring, pinky
OPEN_SCORE = -1.5  # an open string beats a finger more than ~1.7 sigma away
FLOOR = -6.0  # one bad frame or finger should not rule a note out completely


@dataclass
class Frame:
    time: float
    homography: np.ndarray  # board mm -> pixels of the WIDTH-wide frame
    fingers: np.ndarray | None  # (4, 2) board mm, or None if the hand was not found


def fretting_hand(hands: list, homography: np.ndarray) -> np.ndarray | None:
    """Fingertips of the hand on the neck, closest to the nut."""
    inverse = np.linalg.inv(homography)
    best = None
    for hand in hands:
        tips = fretboard.project(inverse, [hand[i] for i in FINGERTIPS])
        x, y = np.median(tips, axis=0)
        if -30 <= x <= fretboard.fret_x(fretboard.LAST_FRET) and abs(y) <= 60:
            if best is None or x < np.median(best[:, 0]):
                best = tips
    return best


def analyse(proxy: Path, calibration: Path, progress=lambda fraction: None) -> tuple[list[Frame], int]:
    """Track neck and hand. Returns the frames and how many lost the neck.

    The result is saved; it is recomputed if the video or calibration changes.
    Bump VERSION when tracking or hand picking changes.
    """
    def compute():
        frames, lost = _analyse(proxy, calibration, progress)
        missing = np.full((4, 2), np.nan)
        return {
            "time": np.array([f.time for f in frames]),
            "homography": np.array([f.homography for f in frames]),
            "fingers": np.array([missing if f.fingers is None else f.fingers for f in frames]),
            "lost": np.array(lost),
        }

    data = cached(proxy, "vision", f"{VERSION}|{calibration.read_text()}", compute)
    frames = [
        Frame(float(t), h, None if np.isnan(tips).any() else tips)
        for t, h, tips in zip(data["time"], data["homography"], data["fingers"])
    ]
    return frames, int(data["lost"])


def _analyse(proxy: Path, calibration: Path, progress) -> tuple[list[Frame], int]:
    capture = cv2.VideoCapture(str(proxy))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    total = max(int(capture.get(cv2.CAP_PROP_FRAME_COUNT)), 1)
    time, homography = fretboard.load_calibration(calibration, width)
    reference = cv2.cvtColor(fretboard.read_frame(proxy, time), cv2.COLOR_BGR2GRAY)
    tracker = fretboard.NeckTracker(reference, homography)
    frames: list[Frame] = []
    with HandTracker() as hands:
        while True:
            ok, image = capture.read()
            if not ok:
                break
            index = len(frames)
            current = tracker.update(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
            found = hands.detect(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), round(index * 1000 / PROXY_FPS))
            frames.append(Frame(index / PROXY_FPS, current, fretting_hand(found, current)))
            if index % 15 == 0:
                progress(min(index / total, 1.0))
    capture.release()
    if not frames:
        raise RuntimeError("no frames could be read from this video")
    return frames, tracker.lost


def finger_scores(fingers: np.ndarray, position: Position) -> np.ndarray:
    """Log-likelihood, per fingertip, that it is the one pressing this fret."""
    x, y = fretboard.press_point(position.string, position.fret)
    width = fretboard.fret_x(position.fret) - fretboard.fret_x(position.fret - 1)
    sigma_x, sigma_y = 4 + 0.4 * width, 14.0  # strings are too close to trust much
    return -((fingers[:, 0] - x) ** 2) / (2 * sigma_x**2) - (fingers[:, 1] - y) ** 2 / (2 * sigma_y**2)


def score_fingers(fingers: np.ndarray, position: Position) -> float:
    """How well any fingertip explains this position; open strings need none."""
    if position.fret == 0:
        return OPEN_SCORE
    return float(max(finger_scores(fingers, position).max(), FLOOR))


def fingers_near(onset: float, frames: list[Frame], before: float = 0.03, after: float = 0.12) -> list[np.ndarray]:
    """Fingertips in the frames around an onset."""
    first = max(int((onset - before) * PROXY_FPS), 0)
    last = int((onset + after) * PROXY_FPS) + 2
    return [f.fingers for f in frames[first:last]
            if f.fingers is not None and onset - before <= f.time <= onset + after]
