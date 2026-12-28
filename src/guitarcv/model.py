"""The part that learns from corrections.

Two small models sit on top of the hand and pitch detectors:

* position: scores every string/fret that could make a note. It starts out as the
  model that comes with the program (model.json) and only moves away from them as corrections give it
  reason to, so a handful of examples cannot wreck it.
* filter: decides whether a detected sound is a note at all (slaps, scrapes).
  A missing note costs more to fix than an extra one, so it is only used once it
  has proved, on whole clips it never saw, that it hardly drops real notes.

A trained version is used only if it beats what it started from on notes it was
not trained on.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logsumexp

from guitarcv import fretboard, fusion, theory, vision
from guitarcv.audio import CLEAR, FRAME, Note
from guitarcv.theory import Position

POSITION_FEATURES = ("hand", "open", "along", "along2", "across", "across2", "fret", "string", "timbre")
HAND_SET = np.array([1.0] + [0.0] * (len(POSITION_FEATURES) - 1))
FILTER_FEATURES = ("length", "attack", "held", "velocity", "loudness", "gap", "repeat", "overtone")
MIN_NOTES = 30  # checked notes needed before training
MIN_FALSE = 8  # deleted notes needed before the filter is trained
WEIGHTS = fusion.Weights(height=0.02)
SHIPPED = Path(__file__).with_name("model.json")  # what the program comes with; `guitarcv share-model` renews it


@dataclass
class Model:
    position: np.ndarray = field(default_factory=lambda: HAND_SET.copy())
    filter: dict | None = None  # {"mean", "std", "weights", "bias"}
    report: dict | None = None  # how it did when last trained

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".part")
        partial.write_text(json.dumps({
            "position_features": POSITION_FEATURES, "position": list(self.position),
            "filter_features": FILTER_FEATURES, "filter": self.filter, "report": self.report,
        }, indent=1))
        partial.replace(path)

    @classmethod
    def load(cls, path: Path) -> "Model":
        if not path.exists():
            return cls()
        data = json.loads(path.read_text())
        # A part trained by an older version is only used if it still means the same.
        if tuple(data["position_features"]) != POSITION_FEATURES:
            return cls()
        same = tuple(data["filter_features"]) == FILTER_FEATURES
        return cls(np.array(data["position"]), data["filter"] if same else None, data["report"])


def _slice(values: np.ndarray, start: float, end: float) -> np.ndarray:
    first = max(int(start / FRAME), 0)
    return values[first:max(int(end / FRAME), first + 1)]


def position_features(time: float, midi: int, sound: dict, frames: list) -> tuple[list[Position], np.ndarray]:
    """One row of features per string/fret that can make this pitch."""
    options = theory.candidates(midi)
    near = vision.fingers_near(time, frames)
    colour = _slice(sound["brightness"], time + 0.03, time + 0.15)
    # Brightness relative to the pitch: thick strings high up the neck sound darker.
    frequency = 440 * 2 ** ((midi - 69) / 12)
    timbre = float(np.log(max(np.median(colour), 1.0) / frequency)) - 1.0 if len(colour) else 0.0
    rows = []
    for p in options:
        hand = float(np.mean([vision.score_fingers(tips, p) for tips in near])) if near else 0.0
        along = across = 0.0
        if p.fret and near:
            x, y = fretboard.press_point(p.string, p.fret)
            width = fretboard.fret_x(p.fret) - fretboard.fret_x(p.fret - 1)
            best = [tips[int(vision.finger_scores(tips, p).argmax())] for tips in near]
            along = float(np.clip(np.mean([(b[0] - x) / width for b in best]), -3, 3))
            across = float(np.clip(np.mean([(b[1] - y) / 14.0 for b in best]), -3, 3))
        string = (p.string - 2.5) / 2.5
        rows.append([hand, float(p.fret == 0), along, along**2, across, across**2, p.fret / 12, string, timbre * string])
    return options, np.array(rows)


def filter_features(notes: list[Note], sound: dict) -> np.ndarray:
    """One row per detected note, saying how note-like it is."""
    loudest = sound["loudness"].max() if len(sound["loudness"]) else 0.0
    rows = []
    for i, n in enumerate(notes):
        loud = _slice(sound["loudness"], n.onset, n.onset + 0.1)
        before = [m for m in notes[max(i - 12, 0):i + 6] if m is not n]
        same = [n.onset - m.onset for m in before if m.midi == n.midi and m.onset < n.onset]
        rows.append([
            np.log(max(n.duration, 0.02)), n.attack, n.held, n.velocity,
            (loud.max() - loudest) / 10 if len(loud) else -5.0,
            np.log(np.clip(min((n.onset - m.onset for m in before if m.onset < n.onset), default=2.0), 0.01, 2.0)),
            float(min(same, default=9.0) < 0.2),
            # An octave or octave-and-a-fifth above a stronger note may be its overtone.
            float(any(n.midi - m.midi in (12, 19, 24) and m.velocity > n.velocity
                      and m.onset - 0.05 <= n.onset <= m.onset + m.duration for m in before)),
        ])
    return np.array(rows).reshape(-1, len(FILTER_FEATURES))


def chance_real(rows: np.ndarray, fitted: dict) -> np.ndarray:
    scaled = (rows - np.array(fitted["mean"])) / np.array(fitted["std"])
    return expit(scaled @ np.array(fitted["weights"]) + fitted["bias"])


def transcribe(found: list[Note], sound: dict, frames: list, model: Model) -> tuple[list[Note], list[fusion.Choice]]:
    """Detected sounds in, notes with positions out."""
    notes = [n for n in found if theory.candidates(n.midi)]
    if model.filter and notes:
        notes = [n for n, real in zip(notes, chance_real(filter_features(notes, sound), model.filter) >= 0.5) if real]
    features = [position_features(n.onset, n.midi, sound, frames) for n in notes]
    ends = [n.onset + n.duration for n in notes]
    options, evidence = [o for o, _ in features], [rows @ model.position for _, rows in features]
    faint = {i for i, n in enumerate(notes) if n.attack < CLEAR}
    drop = {i for group in fusion.strikes([n.onset for n in notes], [n.midi for n in notes], ends) if faint & set(group)
            for i in fusion.misfits(group, faint, options, evidence, WEIGHTS)}
    notes, features, ends = ([x for i, x in enumerate(items) if i not in drop] for items in (notes, features, ends))
    return notes, _place([n.onset for n in notes], features, model.position, ends)


def _place(times, features, weights, ends=None) -> list[fusion.Choice]:
    return fusion.decode(times, [o for o, _ in features], [rows @ weights for _, rows in features], WEIGHTS, ends)


# --- training ---------------------------------------------------------------

@dataclass
class Example:
    """One clip's notes, with the right answer where a person has given it."""
    clip: str
    times: list[float]
    features: list[tuple[list[Position], np.ndarray]]
    truth: list[Position | None]
    sounds: np.ndarray  # filter features of detections a person has judged
    sound_times: np.ndarray
    real: np.ndarray  # 1 = kept, 0 = deleted
    ends: list[float] | None = None  # when each note stops sounding


def fit_position(pairs: list[tuple[np.ndarray, int]], start: np.ndarray = HAND_SET, strength: float = 2.0) -> np.ndarray:
    """Weights that make the right position most likely, pulled towards `start`."""
    pairs = [(rows, right) for rows, right in pairs if len(rows) > 1]
    if not pairs:
        return start.copy()

    def loss(w):
        value, slope = strength / 2 * np.sum((w - start) ** 2), strength * (w - start)
        for rows, right in pairs:
            scores = rows @ w
            total = logsumexp(scores)
            value += total - scores[right]
            slope = slope + np.exp(scores - total) @ rows - rows[right]
        return value, slope

    return minimize(loss, start, jac=True, method="L-BFGS-B").x


def fit_filter(rows: np.ndarray, real: np.ndarray, strength: float = 1.0) -> dict | None:
    if (real == 0).sum() < MIN_FALSE or (real == 1).sum() < MIN_FALSE:
        return None
    mean, std = rows.mean(axis=0), np.maximum(rows.std(axis=0), 1e-3)
    x = np.column_stack([(rows - mean) / std, np.ones(len(rows))])
    sign = np.where(real == 1, 1.0, -1.0)

    def loss(w):
        margin = sign * (x @ w)
        shrink = np.append(w[:-1], 0.0) * strength
        return np.logaddexp(0, -margin).sum() + (shrink @ w) / 2, -(x.T @ (sign * expit(-margin))) + shrink

    w = minimize(loss, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B").x
    return {"mean": mean.tolist(), "std": std.tolist(), "weights": w[:-1].tolist(), "bias": float(w[-1])}


def _groups(examples: list[Example]) -> tuple[list[np.ndarray], list[np.ndarray], bool]:
    """Split notes into test groups: by clip if there are enough, else by 10 s stretch."""
    by_clip = sum(sum(t is not None for t in e.truth) >= 10 for e in examples) >= 3

    def split(index, times):
        times = np.asarray(times, dtype=float)
        return np.full(len(times), index) if by_clip else ((times // 10).astype(int) + index) % 5

    return ([split(i, e.times) for i, e in enumerate(examples)],
            [split(i, e.sound_times) for i, e in enumerate(examples)], by_clip)


def _pairs(examples, groups, skip=None):
    return [
        (rows, options.index(truth))
        for e, group in zip(examples, groups)
        for (options, rows), truth, g in zip(e.features, e.truth, group)
        if truth is not None and truth in options and g != skip
    ]


def train(examples: list[Example], start: np.ndarray = HAND_SET) -> Model:
    checked = sum(t is not None for e in examples for t in e.truth)
    if checked < MIN_NOTES:
        raise ValueError(f"check at least {MIN_NOTES} notes first (you have {checked})")
    note_groups, sound_groups, by_clip = _groups(examples)

    # Test on held-out groups: train without a group, then place that group's notes.
    before = after = 0
    for g in sorted({int(x) for group in note_groups for x in group}):
        weights = fit_position(_pairs(examples, note_groups, skip=g), start)
        for e, group in zip(examples, note_groups):
            held = [i for i, t in enumerate(e.truth) if t is not None and group[i] == g]
            if not held:
                continue
            for w, trained in ((start, False), (weights, True)):
                placed = _place(e.times, e.features, w, e.ends)
                right = sum(placed[i].position == e.truth[i] for i in held)
                before, after = (before, after + right) if trained else (before + right, after)

    rows = np.concatenate([e.sounds for e in examples])
    real = np.concatenate([e.real for e in examples])
    where = np.concatenate(sound_groups)
    caught = lost = 0
    for g in np.unique(where):
        fitted = fit_filter(rows[where != g], real[where != g])
        if fitted:
            dropped = chance_real(rows[where == g], fitted) < 0.5
            caught += int((dropped & (real[where == g] == 0)).sum())
            lost += int((dropped & (real[where == g] == 1)).sum())

    use_position = after > before
    use_filter = by_clip and caught >= MIN_FALSE and caught >= 10 * lost
    return Model(
        fit_position(_pairs(examples, note_groups), start) if use_position else start.copy(),
        fit_filter(rows, real) if use_filter else None,
        {
            "checked": checked, "clips": sum(any(t is not None for t in e.truth) for e in examples),
            "before": before, "after": after, "by_clip": by_clip,
            "false_notes": int((real == 0).sum()), "false_caught": caught, "real_lost": lost,
            "use_position": use_position, "use_filter": use_filter,
        },
    )
