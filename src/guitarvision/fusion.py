"""Choose one string and fret per note by searching over the whole clip.

Notes struck together are placed together: each needs its own string and the
frets must be within reach of one hand. The search remembers the last two
strikes, so a note that is still ringing keeps its string and holds the hand
near it. Open strings need no finger, so they do not move the hand.

Each note can carry "evidence", one log-score per candidate position, from the
video and the trained model. Without it only movement decides.
"""

from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy.special import logsumexp

from guitarvision.theory import Position

TOGETHER = 0.04  # seconds; notes this close were struck as one
ROLL = 0.13  # longest gap between neighbouring strings of a strum
STRAGGLER = 0.2  # the same, for the last strings of a full chord
LONGEST_ROLL = 0.7  # longest whole strum


@dataclass(frozen=True)
class Weights:
    move: float = 0.6  # per fret the hand travels beyond its comfortable reach
    reach: float = 2.0  # frets reachable either way from the middle of the hand
    hurry: float = 0.25  # seconds; moves faster than this cost noticeably more
    string_change: float = 0.3  # per string crossed
    height: float = 0.08  # per fret up the neck
    stretch: float = 0.5  # per fret beyond a four-fret hand span
    cut: float = 1.7  # for using a string whose last note is still ringing
    misfit: float = 1.5  # strain a faint note may add to a chord before it is dropped
    shapes: int = 12  # ways of playing one strike to keep


@dataclass(frozen=True)
class Choice:
    position: Position
    confidence: float  # probability of this position given all the notes, 0..1


def strum_at(start: int, times, midis, ends) -> list[int]:
    """The strum beginning at note `start`, if there is one: at least three different
    pitches in quick succession while the first still rings."""
    group = [start]
    for i in range(start + 1, len(times)):
        if times[i] - times[group[-1]] > (STRAGGLER if len(group) >= 4 else ROLL) or times[i] - times[start] > LONGEST_ROLL or ends[start] < times[i] + ROLL:
            break
        if midis[i] in {midis[k] for k in group} or len(group) == 6:
            break
        group.append(i)
    return group if len(group) >= 3 else []


def strikes(times: list[float], midis: list[int] | None = None, ends: list[float] | None = None) -> list[list[int]]:
    """Indices of notes grouped by strike. `times` must be sorted.

    Knowing pitches and ends as well, a slow strum counts as one strike.
    """
    groups: list[list[int]] = []
    i = 0
    while i < len(times):
        group = strum_at(i, times, midis, ends) if midis is not None and ends is not None else []
        if not group:
            group = [i]
            while group[-1] + 1 < len(times) and times[group[-1] + 1] - times[i] <= TOGETHER:
                group.append(group[-1] + 1)
        groups.append(group)
        i = group[-1] + 1
    return groups


def _shapes(members, candidates, scores, weights) -> list[tuple[tuple[int, ...], float]]:
    """Playable ways to place one strike, best first: (candidate per note, score)."""
    found, awkward = [], []
    # Only the likeliest few positions per note matter once there are many notes.
    keep = 7 if len(members) <= 3 else 5 if len(members) <= 5 else 4
    choices = [np.argsort(-scores[i])[:keep] for i in members]
    for picks in product(*choices):
        places = [candidates[i][k] for i, k in zip(members, picks)]
        frets = [p.fret for p in places if p.fret]
        span = max(frets) - min(frets) if frets else 0
        score = sum(scores[i][k] for i, k in zip(members, picks)) - weights.stretch * max(span - 3, 0)
        clash = len(places) - len({p.string for p in places})
        (awkward if clash or span > 6 else found).append((picks, float(score) - 5.0 * clash))
    return sorted(found or awkward, key=lambda s: -s[1])[: weights.shapes]


def misfits(members, faint, candidates, evidence, weights: Weights = Weights()) -> list[int]:
    """Faint notes of a strum that no hand could be playing along with the rest."""
    scores = {i: np.asarray(evidence[i]) - weights.height * np.array([p.fret for p in candidates[i]]) for i in members}

    def strain(group) -> float:
        """How much worse the best shape is than every note at its own best place."""
        return sum(scores[i].max() for i in group) - _shapes(group, candidates, scores, weights)[0][1]

    left, out = list(members), []
    while True:
        now = strain(left)
        relief = {i: now - strain([k for k in left if k != i]) for i in left if i in faint}
        worst = max(relief, key=relief.get, default=None)
        if worst is None or relief[worst] < weights.misfit:
            return out
        left.remove(worst)
        out.append(worst)


def decode(
    times: list[float],
    candidates: list[list[Position]],
    evidence: list[np.ndarray | None] | None = None,
    weights: Weights = Weights(),
    ends: list[float] | None = None,
) -> list[Choice]:
    """`ends` says when each note stops sounding; leave it out if unknown."""
    if not candidates:
        return []
    if any(not c for c in candidates):
        raise ValueError("every note needs at least one candidate position")
    evidence = evidence or [None] * len(candidates)
    ends = ends or list(times)
    scores = [
        np.array([-weights.height * p.fret for p in options]) + (0.0 if e is None else np.asarray(e, dtype=float))
        for options, e in zip(candidates, evidence)
    ]
    groups = strikes(times, [options[0].midi() for options in candidates], ends)
    shapes = [_shapes(g, candidates, scores, weights) for g in groups]
    places = [[[candidates[i][k] for i, k in zip(g, picks)] for picks, _ in s] for g, s in zip(groups, shapes)]

    def hand(place) -> float | None:
        frets = [p.fret for p in place if p.fret]
        return float(np.median(frets)) if frets else None

    hands = [[hand(p) for p in options] for options in places]
    middle = [[float(np.mean([p.string for p in place])) for place in options] for options in places]

    def ringing(t: int, back: int, old: int, new: int) -> float:
        """Cost of playing shape `new` at strike t while strike `back` still sounds."""
        cost, now = 0.0, times[groups[t][0]]
        for i, before in zip(groups[back], places[back][old]):
            if ends[i] < now + 0.12:
                continue
            for after in places[t][new]:
                if after.string == before.string:
                    cost += weights.cut if after != before else 0.0
                elif after.fret and before.fret:
                    cost += weights.stretch * max(abs(after.fret - before.fret) - 4, 0)
        return cost

    # A state is (previous shape, current shape, where the hand is).
    states = [[(-1, k, h) for k, h in enumerate(hands[0])]]
    emits = [np.array([score for _, score in s]) for s in shapes]
    forward = [emits[0][[k for _, k, _ in states[0]]]]
    best = forward[0]
    steps = []  # per strike: (from state, to state, score) arrays
    back = []
    for t in range(1, len(groups)):
        gap = max(times[groups[t][0]] - times[groups[t - 1][0]], 0.05)
        near = [[ringing(t, t - 1, a, b) for b in range(len(places[t]))] for a in range(len(places[t - 1]))]
        far = [[ringing(t, t - 2, a, b) for b in range(len(places[t]))] for a in range(len(places[t - 2]))] if t > 1 else []
        index: dict = {}
        source, target, value = [], [], []
        for s, (p, c, anchor) in enumerate(states[-1]):
            for n, h in enumerate(hands[t]):
                travel = 0.0 if h is None or anchor is None else max(abs(h - anchor) - weights.reach, 0)
                cost = (weights.move * travel * (1 + weights.hurry / gap)
                        + weights.string_change * abs(middle[t][n] - middle[t - 1][c])
                        + near[c][n] + (far[p][n] if p >= 0 else 0.0))
                # The hand only goes as far as it must, and then stays there.
                settled = anchor if h is None else h if anchor is None else min(max(anchor, h - weights.reach), h + weights.reach)
                source.append(s)
                target.append(index.setdefault((c, n, settled), len(index)))
                value.append(-cost)
        states.append(list(index))
        source, target, value = np.array(source), np.array(target), np.array(value)
        steps.append((source, target, value))
        emit = emits[t][[n for _, n, _ in states[-1]]]
        table = np.full((len(states[-2]), len(index)), -np.inf)
        table[source, target] = value
        reach = best[:, None] + table
        back.append(reach.argmax(axis=0))
        best = reach.max(axis=0) + emit
        forward.append(logsumexp(forward[-1][:, None] + table, axis=0) + emit)

    path = [int(best.argmax())]
    for pointers in reversed(back):
        path.insert(0, int(pointers[path[0]]))

    result: list[Choice | None] = [None] * len(times)
    norm = logsumexp(forward[-1])
    behind = np.zeros(len(states[-1]))
    for t in range(len(groups) - 1, -1, -1):
        chance = np.exp(forward[t] + behind - norm)
        for slot, i in enumerate(groups[t]):
            place = places[t][states[t][path[t]][1]][slot]
            same = [s for s, (_, c, _) in enumerate(states[t]) if places[t][c][slot] == place]
            result[i] = Choice(place, float(min(chance[same].sum(), 1.0)))
        if t:
            source, target, value = steps[t - 1]
            table = np.full((len(states[t - 1]), len(states[t])), -np.inf)
            table[source, target] = value
            behind = logsumexp(table + emits[t][[c for _, c, _ in states[t]]] + behind, axis=1)
    return result
