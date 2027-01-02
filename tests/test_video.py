import cv2
import numpy as np
import pytest

from guitarvision import fretboard, vision
from guitarvision.theory import Position

# A board seen slightly tilted: (x_mm, y_mm) -> pixels.
TRUE_H = np.array([[2.6, 0.1, 200.0], [0.25, 2.8, 300.0], [0.00005, 0.0, 1.0]])


def marks(frets=(1, 12)):
    result = []
    for fret in frets:
        for side, sign in (("low", -1), ("high", 1)):
            x = fretboard.fret_x(fret)
            px, py = fretboard.project(TRUE_H, [(x, sign * fretboard.board_width(x) / 2)])[0]
            result.append({"fret": fret, "side": side, "x": px, "y": py})
    return result


def test_twelfth_fret_is_half_the_scale():
    assert fretboard.fret_x(12) == pytest.approx(fretboard.SCALE_MM / 2)


def test_fit_recovers_the_neck_from_four_marks():
    found = fretboard.fit(marks())
    points = [(fretboard.fret_x(n), 0) for n in range(25)]
    assert np.allclose(fretboard.project(found, points), fretboard.project(TRUE_H, points), atol=0.5)


def test_fit_needs_two_frets():
    with pytest.raises(ValueError):
        fretboard.fit(marks((5, 5)))


def test_lines_snap_onto_the_fret_wires():
    picture = np.full((720, 2200), 40, np.uint8)
    for fret in range(25):
        x = fretboard.fret_x(fret)
        ends = fretboard.project(TRUE_H, [(x, -24), (x, 24)]).astype(int)
        cv2.line(picture, tuple(map(int, ends[0])), tuple(map(int, ends[1])), 220, 3)
    off = TRUE_H @ np.array([[1.0, 0, 6], [0, 1, 0], [0, 0, 1]])  # 6 mm along the neck
    points = [(fretboard.fret_x(n), 0) for n in (1, 5, 12)]
    found = fretboard.project(fretboard.snap(picture, off), points)
    assert np.allclose(found, fretboard.project(TRUE_H, points), atol=2.0)
    blank = np.full_like(picture, 40)
    assert fretboard.snap(blank, off) is off  # nothing to go by


def test_finger_position_picks_between_same_pitch_positions():
    g3 = [Position(0, 15), Position(1, 10), Position(2, 5), Position(3, 0)]
    for truth in g3[:3]:
        finger = np.array([fretboard.press_point(truth.string, truth.fret)] * 4)
        scores = [vision.score_fingers(finger, p) for p in g3]
        assert g3[int(np.argmax(scores))] == truth
    # Hand far from every fretted option: the open string wins.
    away = np.array([fretboard.press_point(2, 20)] * 4)
    assert int(np.argmax([vision.score_fingers(away, p) for p in g3])) == 3


def test_picks_the_hand_nearest_the_nut():
    def hand(fret):
        point = fretboard.project(TRUE_H, [fretboard.press_point(2, fret)])[0]
        return [tuple(point)] * 21

    tips = vision.fretting_hand([hand(20), hand(5)], TRUE_H)
    assert np.allclose(tips[0], fretboard.press_point(2, 5), atol=0.5)


def test_tracker_follows_a_moving_neck():
    rng = np.random.default_rng(0)
    noise = cv2.GaussianBlur(rng.integers(0, 255, (900, 1600), dtype=np.uint8), (5, 5), 0)
    tracker = fretboard.NeckTracker(noise, TRUE_H)
    shift = np.float64([[1, 0, 18], [0, 1, -11], [0, 0, 1]])
    moved = cv2.warpPerspective(noise, shift, (1600, 900))
    found = tracker.update(moved)
    point = [(fretboard.fret_x(7), 0)]
    assert np.allclose(fretboard.project(found, point), fretboard.project(shift @ TRUE_H, point), atol=1.0)
    assert tracker.lost == 0


def test_lines_hold_still_where_the_neck_is_covered():
    rng = np.random.default_rng(0)
    noise = cv2.GaussianBlur(rng.integers(0, 255, (900, 1600), dtype=np.uint8), (5, 5), 0)
    tracker, spots = fretboard.NeckTracker(noise, TRUE_H), [(fretboard.fret_x(f), y) for f in (0, 5, 12, 20) for y in (-20, 20)]
    for i in range(12):
        shift = np.float64([[1, 0, 3 * i], [0, 1, -2 * i], [0, 0, 1]])
        picture = cv2.warpPerspective(noise, shift, (1600, 900))
        picture = np.clip(picture + rng.normal(0, 12, picture.shape), 0, 255).astype(np.uint8)
        if i > 2:  # a hand over everything up to the ninth fret
            picture[:, :int(fretboard.project(shift @ TRUE_H, [(fretboard.fret_x(9), 0)])[0, 0])] = 90
        off = fretboard.project(tracker.update(picture), spots) - fretboard.project(shift @ TRUE_H, spots)
        assert np.linalg.norm(off, axis=1).max() < 6
    assert tracker.lost == 0
