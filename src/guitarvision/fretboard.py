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


def snap(gray: np.ndarray, homography: np.ndarray) -> np.ndarray:
    """Move a nearly right neck until its frets lie on the fret wires in the picture.

    A neck matched from another recording is often a few millimetres out, and skewed. All frets
    are tried together: they are unevenly spaced, so only the right place fits many of them at
    once. Where nothing fits well, the neck is returned as it was.
    """
    for _ in range(3):  # wires that lean are seen more sharply once the lean is taken out
        better = _snap(gray, homography)
        if better is None:
            break
        homography = better
    return homography


def _snap(gray: np.ndarray, homography: np.ndarray) -> np.ndarray | None:
    """One step towards the wires, or None if it would not be a clear gain."""
    scale, half = 4.0, 22.0  # pixels per mm, and how far across the neck to look
    flat_to_board = np.array([[1 / scale, 0, 0], [0, 1 / scale, -half], [0, 0, 1]])
    size = (int(fret_x(LAST_FRET) * scale), int(2 * half * scale))
    flat = cv2.warpPerspective(gray, homography @ flat_to_board, size, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    # Keep what is bright and narrow along the neck: wires, but not strings or the wall behind.
    wires = cv2.morphologyEx(flat, cv2.MORPH_TOPHAT, np.ones((1, int(4 * scale) | 1), np.uint8)).astype(float)
    along = np.arange(size[0]) / scale
    frets = np.array([fret_x(f) for f in range(1, LAST_FRET)])
    sides = []  # the half of the neck on the low E side, and the other
    for rows in (slice(4, size[1] // 2 - 4), slice(size[1] // 2 + 4, size[1] - 4)):
        profile = np.median(wires[rows], axis=0)
        # No wire counts for more than another, however it catches the light.
        sides.append(np.minimum(profile / max(np.percentile(profile, 93), 8), 1))

    def fits(profile, moves):
        """How much wire lies under the frets, for each (shift, stretch, bend). 1 is all of them."""
        at = frets + moves @ np.stack([np.ones_like(frets), frets / 300, (frets / 300) ** 2])
        return np.interp(at, along, profile, left=0, right=0).mean(axis=-1)

    def best(profiles, around, *steps):
        """The move near `around` that fits best; of those that fit about as well, the nearest."""
        moves = around + np.stack(np.meshgrid(*steps, indexing="ij"), axis=-1).reshape(-1, 3)
        score = sum(fits(p, moves) for p in profiles) / len(profiles) - 0.004 * np.abs(moves[:, 0] - around[0])
        return moves[score.argmax()]

    # First the neck as a whole, then how far each side of it still wants to go.
    whole = best(sides, np.zeros(3), np.arange(-10, 10.1, 0.25), np.arange(-6, 6.1, 0.75), np.arange(-3, 3.1, 1.0))
    low, high = (best([p], whole, np.arange(-3, 3.1, 0.25), np.arange(-4, 4.1, 0.5), np.zeros(1)) for p in sides)
    after = (fits(sides[0], low) + fits(sides[1], high)) / 2
    before = (fits(sides[0], np.zeros(3)) + fits(sides[1], np.zeros(3))) / 2
    if after < 0.45 or after < before + 0.02:
        return None
    corners = np.array([(fret_x(f), s * half) for f in (0, 20) for s in (-1, 1)])
    x = corners[:, 0] / 300
    move_low, move_high = (np.stack([np.ones(4), x, x**2], axis=1) @ m for m in (low, high))
    moved = corners.copy()
    # The two sides were read half way out, `half` apart.
    moved[:, 0] += (move_low + move_high) / 2 + (move_high - move_low) * corners[:, 1] / half
    return cv2.getPerspectiveTransform(corners.astype(np.float32), project(homography, moved).astype(np.float32))


class NeckTracker:
    """Follow the neck from a reference frame.

    Points are always matched against the reference, not the previous frame, so
    errors do not pile up. Points hidden by the hand are rejected as outliers.

    A hand over part of the neck leaves nothing to follow there, and the lines would swing
    about. So the four corners are fitted while leaning a little on where the last frame puts
    them: too little to matter where there are points, enough to hold them still where not.
    """

    CORNERS = np.array([(fret_x(fret), y) for fret in (0, 20) for y in (-22, 22)])
    LEAN = 2.0  # pixels a corner may easily move against the rest of the neck from frame to frame
    WITNESSES = 60  # points close together err together, so more than this many count no more

    def __init__(self, reference: np.ndarray, homography: np.ndarray):
        self.reference = reference  # grayscale
        # The nut end is where the hand is, so take in the start of the headstock, and
        # look for points in every stretch of that half, not just where they are clearest.
        found = [self._points(outline(homography, -1.5, LAST_FRET, margin=4), 600, 7)]
        edges = np.linspace(fret_x(-1.5), fret_x(12), 9)
        for start, end in zip(edges, edges[1:]):
            half = board_width(max(start, 0)) / 2 + 4
            found.append(self._points(project(homography, [(start, -half), (end, -half), (end, half), (start, half)]), 50, 5))
        points = np.unique(np.concatenate(found), axis=0)
        if len(points) < 20:
            raise RuntimeError("too little detail on the neck to track; check the calibration")
        self.points = points.reshape(-1, 1, 2)
        self.on_board = project(np.linalg.inv(homography), points)
        self.guess = self.points.copy()
        self.corners = project(homography, self.CORNERS)
        self.homography = homography
        self.lost = 0

    def _points(self, area: np.ndarray, most: int, apart: int) -> np.ndarray:
        mask = np.zeros(self.reference.shape, np.uint8)
        cv2.fillPoly(mask, [np.asarray(area).astype(np.int32)], 255)
        points = cv2.goodFeaturesToTrack(self.reference, most, 0.01, apart, mask=mask)
        return np.zeros((0, 2), np.float32) if points is None else points.reshape(-1, 2)

    def update(self, gray: np.ndarray) -> np.ndarray:
        options = dict(winSize=(31, 31), maxLevel=3, flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
        ahead, ok, _ = cv2.calcOpticalFlowPyrLK(self.reference, gray, self.points, self.guess.copy(), **options)
        back, ok_back, _ = cv2.calcOpticalFlowPyrLK(gray, self.reference, ahead, self.points.copy(), **options)
        keep = (ok.ravel() == 1) & (ok_back.ravel() == 1) & (np.linalg.norm(back - self.points, axis=2).ravel() < 1.0)
        move = None
        if keep.sum() >= 20:
            move, inliers = cv2.findHomography(self.points[keep], ahead[keep], cv2.RANSAC, 3.0)
        if move is None or inliers.sum() < 20:
            self.lost += 1
            return self.homography
        sure = inliers.ravel() == 1
        self._fit(self.on_board[keep][sure], ahead[keep][sure].reshape(-1, 2).astype(float))
        self.guess = project(self.homography, self.on_board).astype(np.float32).reshape(-1, 1, 2)
        return self.homography

    def _fit(self, board: np.ndarray, seen: np.ndarray) -> None:
        # Where the corners would be if the neck only moved, turned and came nearer.
        before = project(self.homography, board)
        shift, _ = cv2.estimateAffinePartial2D(before.astype(np.float32), seen.astype(np.float32), method=cv2.LMEDS)
        expected = self.corners if shift is None else self.corners @ shift[:, :2].T + shift[:, 2]
        corners, lean, count = expected, 1 / self.LEAN**2, min(1, self.WITNESSES / len(board))
        for _ in range(4):
            at = project(self._from(corners), board)
            off = seen - at
            trust = count / (1 + (off**2).sum(axis=1) / 4)
            change = np.stack([(project(self._from(corners + step.reshape(4, 2)), board) - at) / 0.5 for step in 0.5 * np.eye(8)], axis=2)
            curve = np.einsum("nij,n,nik->jk", change, trust, change) + lean * np.eye(8)
            pull = np.einsum("nij,n,ni->j", change, trust, off) + lean * (expected - corners).ravel()
            corners = corners + np.linalg.solve(curve, pull).reshape(4, 2)
        self.corners, self.homography = corners, self._from(corners)

    def _from(self, corners: np.ndarray) -> np.ndarray:
        return cv2.getPerspectiveTransform(self.CORNERS.astype(np.float32), corners.astype(np.float32))
