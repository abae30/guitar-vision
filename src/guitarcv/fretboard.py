"""The neck as a flat board in millimetres, and where it is in each frame.

Board coordinates: x runs from the nut towards the body, y across the neck with
negative values on the low E side. A homography maps board to image pixels.
"""

import json
from pathlib import Path

import cv2
import numpy as np

SCALE_MM = 648.0  # 25.5 inch scale
LAST_FRET = 24


def fret_x(fret: float) -> float:
    return SCALE_MM * (1 - 2 ** (-fret / 12))


def board_width(x: float) -> float:
    return 43 + 10 * x / (SCALE_MM / 2)


def string_y(string: int, x: float) -> float:
    span = board_width(x) - 7  # strings sit inside the board edges
    return -span / 2 + string * span / 5


def press_point(string: int, fret: int) -> tuple[float, float]:
    """Where a fingertip usually is for this note: just behind the fret."""
    x = fret_x(fret - 1) + 0.65 * (fret_x(fret) - fret_x(fret - 1))
    return x, string_y(string, x)


def project(homography: np.ndarray, points) -> np.ndarray:
    points = np.asarray(points, dtype=np.float64).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(points, homography).reshape(-1, 2)


def fit(points: list[dict]) -> np.ndarray:
    """Board-to-image homography from marks {"fret", "side": "low"|"high", "x", "y"}."""
    if len(points) < 4 or len({p["fret"] for p in points}) < 2:
        raise ValueError("mark both edges of at least two different frets")
    board = [
        (fret_x(p["fret"]), (-1 if p["side"] == "low" else 1) * board_width(fret_x(p["fret"])) / 2)
        for p in points
    ]
    image = [(p["x"], p["y"]) for p in points]
    homography, _ = cv2.findHomography(np.array(board), np.array(image))
    if homography is None:
        raise ValueError("those marks do not describe a neck; try again")
    return homography


def outline(homography: np.ndarray, first: float = 0, last: float = LAST_FRET, margin: float = 0) -> np.ndarray:
    a, b = fret_x(first), fret_x(last)
    wa, wb = board_width(a) / 2 + margin, board_width(b) / 2 + margin
    return project(homography, [(a, -wa), (b, -wb), (b, wb), (a, wa)])


def save_calibration(path: Path, homography: np.ndarray, width: int, time: float = 0.0) -> None:
    """`homography` maps to pixels of a frame `width` wide, at `time` seconds."""
    path.write_text(json.dumps({"time": time, "width": width, "homography": np.asarray(homography).tolist()}))


def load_calibration(path: Path, width: int) -> tuple[float, np.ndarray]:
    """The time of the marked frame, and the homography rescaled to `width`."""
    data = json.loads(path.read_text())
    scale = width / data.get("width", 3840)  # the first clips were marked on 4K frames
    return data.get("time", 0.0), np.diag([scale, scale, 1.0]) @ np.array(data["homography"])


def read_frame(video: Path, time: float = 0.0) -> np.ndarray:
    capture = cv2.VideoCapture(str(video))
    try:
        if time > 0:
            capture.set(cv2.CAP_PROP_POS_MSEC, time * 1000)
        ok, frame = capture.read()
        if not ok:
            raise RuntimeError(f"cannot read {Path(video).name} at {time:.1f}s")
        return frame
    finally:
        capture.release()


def transfer(source: np.ndarray, homography: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, int] | None:
    """Find a neck already marked in `source` in another picture (both grayscale).

    Returns the homography and how many details agreed, or None if not convincing.
    """
    mask = np.zeros(source.shape, np.uint8)
    # Include the headstock: it has the most distinctive detail.
    cv2.fillPoly(mask, [outline(homography, -4, LAST_FRET, margin=25).astype(np.int32)], 255)
    sift = cv2.SIFT_create(nfeatures=12000, contrastThreshold=0.015)
    key_a, des_a = sift.detectAndCompute(source, mask)
    key_b, des_b = sift.detectAndCompute(target, None)
    if des_a is None or des_b is None or len(key_b) < 2:
        return None
    pairs = cv2.BFMatcher().knnMatch(des_a, des_b, k=2)
    good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < 0.75 * p[1].distance]
    if len(good) < 25:
        return None
    move, inliers = cv2.findHomography(
        np.float32([key_a[m.queryIdx].pt for m in good]),
        np.float32([key_b[m.trainIdx].pt for m in good]),
        cv2.RANSAC, 3.0,
    )
    if move is None or inliers.sum() < 25:
        return None
    found = move @ homography
    before, after = (cv2.contourArea(outline(h).astype(np.float32)) for h in (homography, found))
    shape = outline(found).astype(np.float32)
    if not cv2.isContourConvex(shape) or not 0.25 < after / max(before, 1) < 4:
        return None
    return found, int(inliers.sum())


class NeckTracker:
    """Follow the neck from a reference frame.

    Points are always matched against the reference, not the previous frame, so
    errors do not pile up. Points hidden by the hand are rejected as outliers.
    """

    def __init__(self, reference: np.ndarray, homography: np.ndarray):
        self.reference = reference  # grayscale
        self.homography = homography
        mask = np.zeros(reference.shape, np.uint8)
        cv2.fillPoly(mask, [outline(homography, 0, LAST_FRET, margin=4).astype(np.int32)], 255)
        self.points = cv2.goodFeaturesToTrack(reference, 600, 0.01, 7, mask=mask)
        if self.points is None or len(self.points) < 20:
            raise RuntimeError("too little detail on the neck to track; check the calibration")
        self.guess = self.points.copy()
        self.move = np.eye(3)
        self.lost = 0

    def update(self, gray: np.ndarray) -> np.ndarray:
        options = dict(winSize=(31, 31), maxLevel=3, flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
        ahead, ok, _ = cv2.calcOpticalFlowPyrLK(self.reference, gray, self.points, self.guess.copy(), **options)
        back, ok_back, _ = cv2.calcOpticalFlowPyrLK(gray, self.reference, ahead, self.points.copy(), **options)
        keep = (ok.ravel() == 1) & (ok_back.ravel() == 1) & (np.linalg.norm(back - self.points, axis=2).ravel() < 1.0)
        move = None
        if keep.sum() >= 20:
            move, inliers = cv2.findHomography(self.points[keep], ahead[keep], cv2.RANSAC, 3.0)
            if move is not None and inliers.sum() < 20:
                move = None
        if move is None:
            self.lost += 1
        else:
            self.move = move
            self.guess = cv2.perspectiveTransform(self.points, move).astype(np.float32)
        return self.move @ self.homography
