"""The part that learns from corrections.

Small models sit on top of the hand and pitch detectors:

* position: scores every string/fret that could make a note. It starts out as the
  model that comes with the program (model.json) and only moves away from them as corrections give it
  reason to, so a handful of examples cannot wreck it.
* filter: decides whether a detected sound is a note at all (slaps, scrapes).
  A missing note costs more to fix than an extra one, so it is only used once it
  has proved, on whole clips it never saw, that it hardly drops real notes.
* rescue: the opposite, picks real notes out of sounds too faint to count by
  themselves. It learns from notes a person added.
* technique: tells picked notes from hammer-ons, pull-offs, slides and bends. It
  starts out as the fixed rules in techniques.py.
* string_change: how reluctant the search in fusion.py is to change strings. This
  decides most mix-ups between an open string and the same pitch fretted.

Each part is used only if it beats what it started from on notes it was not
trained on.
"""

import json
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logsumexp

from guitarvision import fretboard, fusion, techniques, theory, vision
from guitarvision.audio import CLEAR, FRAME, Note, overlooked
from guitarvision.theory import Position

POSITION_FEATURES = ("hand", "open", "along", "along2", "across", "across2", "fret", "string", "timbre", "ring")
HAND_SET = np.array([1.0] + [0.0] * (len(POSITION_FEATURES) - 1))
FILTER_FEATURES = ("length", "attack", "held", "velocity", "loudness", "gap", "repeat", "overtone")
MIN_NOTES = 30  # checked notes needed before training
MIN_FALSE = 8  # deleted notes needed before the filter is trained
WEIGHTS = fusion.Weights(height=0.02)
STRING_CHANGE = (0.3, 0.6, 0.8, 1.0, 1.3, 1.7)  # values to try
MIN_RESCUED = 5  # missed notes that must be found before faint sounds are let in
# The rules in techniques.py as weights: what they say goes, until marked notes say otherwise.
RULES = np.zeros((len(techniques.FEATURES), len(techniques.KINDS)))
RULES[0], RULES[1, 2], RULES[2, 3] = (2, -2, -2, -2), 8, 8
SHIPPED = Path(__file__).with_name("model.json")  # what the program comes with; `guitarvision share-model` renews it


@dataclass
class Model:
    position: np.ndarray = field(default_factory=lambda: HAND_SET.copy())
    filter: dict | None = None  # {"mean", "std", "weights", "bias"}
    report: dict | None = None  # how it did when last trained
    rescue: dict | None = None  # like filter
    technique: np.ndarray | None = None  # weights by feature and kind; None means the rules
    string_change: float = WEIGHTS.string_change

    @property
    def search(self) -> fusion.Weights:
        return replace(WEIGHTS, string_change=self.string_change)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".part")
        partial.write_text(json.dumps({
            "position_features": POSITION_FEATURES, "position": list(self.position),
            "filter_features": FILTER_FEATURES, "filter": self.filter, "rescue": self.rescue,
            "technique_features": techniques.FEATURES, "technique": None if self.technique is None else self.technique.tolist(),
            "string_change": self.string_change, "report": self.report,
        }, indent=1))
        partial.replace(path)

    @classmethod
    def load(cls, path: Path) -> "Model":
        if not path.exists():
            return cls()
        data = json.loads(path.read_text())
        # A part trained by an older version is only used if it still means the same.
        known = tuple(data["position_features"])
        if known != POSITION_FEATURES[:len(known)]:
            return cls()
        position = np.array(data["position"] + [0.0] * (len(POSITION_FEATURES) - len(known)))  # what came later says nothing yet
        same = tuple(data["filter_features"]) == FILTER_FEATURES
        technique = data.get("technique") if tuple(data.get("technique_features", ())) == techniques.FEATURES else None
        return cls(position, data["filter"] if same else None, data["report"], data.get("rescue") if same else None,
                   None if technique is None else np.array(technique), data.get("string_change", WEIGHTS.string_change))


def _slice(values: np.ndarray, start: float, end: float) -> np.ndarray:
    first = max(int(start / FRAME), 0)
    return values[first:max(int(end / FRAME), first + 1)]


def _ring(time: float, midi: int, sound: dict) -> float:
    """How strongly this note's high overtones ring, see audio.ring."""
    if not len(sound.get("ring", ())):
        return 0.0
    rows = sound["notes"]
    apart = np.where(rows[:, 2] == midi, np.abs(rows[:, 0] - time), np.inf)
    return float(sound["ring"][apart.argmin()]) if apart.min() <= 0.1 else 0.0


def alone(times: list[float], ends: list[float]) -> list[bool]:
    """Which notes sound by themselves, so what is heard then is theirs."""
    starts, stops = np.array(times), np.array(ends)
    return [int(((starts < t + 0.03) & (stops > t + 0.05)).sum()) - int(stops[i] > t + 0.05) == 0 for i, t in enumerate(times)]


def position_features(time: float, midi: int, sound: dict, frames: list, by_itself: bool = False) -> tuple[list[Position], np.ndarray]:
    """One row of features per string/fret that can make this pitch."""
    options = theory.candidates(midi)
    near = vision.fingers_near(time, frames)
    colour = _slice(sound["brightness"], time + 0.03, time + 0.15)
    # Brightness relative to the pitch: thick strings high up the neck sound darker.
    frequency = 440 * 2 ** ((midi - 69) / 12)
    timbre = float(np.log(max(np.median(colour), 1.0) / frequency)) - 1.0 if len(colour) else 0.0
    ring = _ring(time, midi, sound) if by_itself else 0.0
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
        rows.append([hand, float(p.fret == 0), along, along**2, across, across**2, p.fret / 12, string, timbre * string, ring * (p.fret == 0)])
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


def rescued(found: list[Note], sound: dict) -> tuple[list[Note], np.ndarray]:
    """Sounds that were passed over, and how note-like each is among the notes that were not."""
    faint = [n for n in overlooked(sound, found) if theory.candidates(n.midi)]
    together = sorted([*found, *faint], key=lambda n: (n.onset, n.midi))
    rows, chosen = filter_features(together, sound), {id(n) for n in faint}
    at = [i for i, n in enumerate(together) if id(n) in chosen]
    return [together[i] for i in at], rows[at]


def transcribe(found: list[Note], sound: dict, frames: list, model: Model) -> tuple[list[Note], list[fusion.Choice]]:
    """Detected sounds in, notes with positions out."""
    notes = [n for n in found if theory.candidates(n.midi)]
    if model.filter and notes:
        notes = [n for n, real in zip(notes, chance_real(filter_features(notes, sound), model.filter) >= 0.5) if real]
    if model.rescue and notes:
        faint, rows = rescued(notes, sound)
        if faint:
            notes = sorted([*notes, *(n for n, real in zip(faint, chance_real(rows, model.rescue) >= 0.5) if real)], key=lambda n: (n.onset, n.midi))
    ends = [n.onset + n.duration for n in notes]
    features = [position_features(n.onset, n.midi, sound, frames, by_itself)
                for n, by_itself in zip(notes, alone([n.onset for n in notes], ends))]
    options, evidence = [o for o, _ in features], [rows @ model.position for _, rows in features]
    faint = {i for i, n in enumerate(notes) if n.attack < CLEAR}
    drop = {i for group in fusion.strikes([n.onset for n in notes], [n.midi for n in notes], ends) if faint & set(group)
            for i in fusion.misfits(group, faint, options, evidence, model.search)}
    notes, features, ends = ([x for i, x in enumerate(items) if i not in drop] for items in (notes, features, ends))
    return notes, _place([n.onset for n in notes], features, model.position, ends, model.search)


def _place(times, features, weights, ends=None, search=WEIGHTS) -> list[fusion.Choice]:
    return fusion.decode(times, [o for o, _ in features], [rows @ weights for _, rows in features], search, ends)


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
    faint: np.ndarray = field(default_factory=lambda: np.zeros((0, len(FILTER_FEATURES))))  # sounds passed over in checked parts
    faint_times: np.ndarray = field(default_factory=lambda: np.zeros(0))
    faint_real: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=int))
    moves: np.ndarray = field(default_factory=lambda: np.zeros((0, len(techniques.FEATURES))))  # see techniques.features
    moves_possible: np.ndarray = field(default_factory=lambda: np.zeros((0, len(techniques.KINDS)), dtype=bool))
    moves_times: np.ndarray = field(default_factory=lambda: np.zeros(0))
    moves_kind: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=int))  # what the person says it was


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


def fit_technique(rows: np.ndarray, possible: np.ndarray, kinds: np.ndarray, strength: float = 1.0) -> np.ndarray:
    """Weights that make the marked technique likeliest, pulled towards the rules."""
    if not len(rows):
        return RULES.copy()
    right = np.eye(len(techniques.KINDS))[kinds]

    def loss(w):
        w = w.reshape(RULES.shape)
        scores = techniques.chances(rows, possible, w)
        total = logsumexp(scores, axis=1)
        slope = rows.T @ (np.exp(scores - total[:, None]) - right) + strength * (w - RULES)
        return (total - scores[np.arange(len(kinds)), kinds]).sum() + strength / 2 * ((w - RULES) ** 2).sum(), slope.ravel()

    return minimize(loss, RULES.ravel(), jac=True, method="L-BFGS-B").x.reshape(RULES.shape)


def _split(examples: list[Example]):
    """How to split notes into test groups: by clip if there are enough, else by 10 s stretch."""
    by_clip = sum(sum(t is not None for t in e.truth) >= 10 for e in examples) >= 3

    def split(index, times):
        times = np.asarray(times, dtype=float)
        return np.full(len(times), index) if by_clip else ((times // 10).astype(int) + index) % 5

    return split, by_clip


def _pairs(examples, groups, skip=None):
    return [
        (rows, options.index(truth))
        for e, group in zip(examples, groups)
        for (options, rows), truth, g in zip(e.features, e.truth, group)
        if truth is not None and truth in options and g != skip
    ]


def _test_filter(rows, real, where, dropping: bool) -> tuple[int, int]:
    """(right, wrong) decisions to drop or let in, on groups that were left out of the fit."""
    right = wrong = 0
    for g in np.unique(where):
        fitted = fit_filter(rows[where != g], real[where != g])
        if fitted:
            chosen = (chance_real(rows[where == g], fitted) >= 0.5) != dropping
            truth = (real[where == g] == 1) != dropping
            right, wrong = right + int((chosen & truth).sum()), wrong + int((chosen & ~truth).sum())
    return right, wrong


def _learn_technique(examples: list[Example], split) -> tuple[np.ndarray | None, dict]:
    """Weights if they beat the rules on notes left out of the fit, and how both did on each kind."""
    rows, possible, kinds = (np.concatenate([getattr(e, k) for e in examples]) for k in ("moves", "moves_possible", "moves_kind"))
    where = np.concatenate([split(i, e.moves_times) for i, e in enumerate(examples)])
    clips = np.concatenate([np.full(len(e.moves_kind), i) for i, e in enumerate(examples)])
    ruled = techniques.chances(rows, possible, RULES).argmax(axis=1) if len(rows) else kinds
    learned = ruled.copy()
    for g in np.unique(where):
        out = where == g
        if not out.all():
            learned[out] = techniques.chances(rows[out], possible[out], fit_technique(rows[~out], possible[~out], kinds[~out])).argmax(axis=1)
    report = {name: {"marked": int((kinds == k).sum()), "clips": len(np.unique(clips[kinds == k])),
                     "rules": int(((ruled == k) & (kinds == k)).sum()), "rules_wrong": int(((ruled == k) & (kinds != k)).sum()),
                     "learned": int(((learned == k) & (kinds == k)).sum()), "learned_wrong": int(((learned == k) & (kinds != k)).sum())}
              for k, name in ((1, "joined"), (2, "slides"), (3, "bends"))}
    use = int((learned == kinds).sum()) > int((ruled == kinds).sum())
    return fit_technique(rows, possible, kinds) if use else None, {"use": use, **report}


def train(examples: list[Example], start: np.ndarray = HAND_SET, string_change: float = WEIGHTS.string_change) -> Model:
    checked = sum(t is not None for e in examples for t in e.truth)
    if checked < MIN_NOTES:
        raise ValueError(f"check at least {MIN_NOTES} notes first (you have {checked})")
    split, by_clip = _split(examples)
    note_groups = [split(i, e.times) for i, e in enumerate(examples)]

    # Test on held-out groups: train without a group, then place that group's notes.
    groups = sorted({int(x) for group in note_groups for x in group})
    before, right = 0, np.zeros((len(groups), len(STRING_CHANGE)), dtype=int)

    def count(e, held, weights, reluctance) -> int:
        placed = _place(e.times, e.features, weights, e.ends, replace(WEIGHTS, string_change=reluctance))
        return sum(placed[i].position == e.truth[i] for i in held)

    for row, g in enumerate(groups):
        weights = fit_position(_pairs(examples, note_groups, skip=g), start)
        for e, group in zip(examples, note_groups):
            held = [i for i, t in enumerate(e.truth) if t is not None and group[i] == g]
            if held:
                before += count(e, held, start, string_change)
                right[row] += [count(e, held, weights, value) for value in STRING_CHANGE]
    # The reluctance for each group is chosen on the others, so it is tested fairly too.
    after = int(sum(right[row][(right.sum(axis=0) - right[row]).argmax()] for row in range(len(groups))))

    rows, real, where = (np.concatenate(x) for x in (
        [e.sounds for e in examples], [e.real for e in examples], [split(i, e.sound_times) for i, e in enumerate(examples)]))
    caught, lost = _test_filter(rows, real, where, dropping=True)
    faint, faint_real, where = (np.concatenate(x) for x in (
        [e.faint for e in examples], [e.faint_real for e in examples], [split(i, e.faint_times) for i, e in enumerate(examples)]))
    found, invented = _test_filter(faint, faint_real, where, dropping=False)
    technique, moves = _learn_technique(examples, split)

    use_position = after > before
    use_filter = by_clip and caught >= MIN_FALSE and caught >= 10 * lost
    use_rescue = by_clip and found >= MIN_RESCUED and found >= 3 * invented
    return Model(
        fit_position(_pairs(examples, note_groups), start) if use_position else start.copy(),
        fit_filter(rows, real) if use_filter else None,
        {
            "checked": checked, "clips": sum(any(t is not None for t in e.truth) for e in examples),
            "before": before, "after": after, "by_clip": by_clip,
            "false_notes": int((real == 0).sum()), "false_caught": caught, "real_lost": lost,
            "missed": int((faint_real == 1).sum()), "missed_found": found, "invented": invented,
            "techniques": moves,
            "use_position": use_position, "use_filter": use_filter, "use_rescue": use_rescue,
        },
        fit_filter(faint, faint_real) if use_rescue else None,
        technique,
        STRING_CHANGE[int(right.sum(axis=0).argmax())] if use_position else string_change,
    )
