"""Work out the beat behind a list of strike times, and write each strike on a grid.

The grid is sixteenth notes. Strikes are taken to fall on it, and common note lengths
(eighths, quarters) are likelier than odd ones. The tempo may drift a little from one
strike to the next, as a person's does. Triplets are not handled.
"""

from dataclasses import dataclass

import numpy as np

SLOWEST, FASTEST = 45, 210  # beats per minute
HIGHEST_USUAL = 150  # above this, a steady stream is more likely sixteenths at half the tempo
USUAL, SPREAD = 105, 0.35  # typical tempo, and how far (in log units) others may be
REPEAT = 0.35  # how often a strike is simply as long as the one before
GUESSES = 600  # how many tempo and pulse combinations to follow at once
TIMING = 0.025  # seconds a player is typically early or late
LOST = 9.0  # cost of a gap that fits no note length, such as a pause between licks
BAR = 16  # sixteenths in a 4/4 bar
# How often each gap, in sixteenths, turns up in ordinary playing.
LENGTHS = {1: .16, 2: .36, 3: .05, 4: .22, 5: .004, 6: .06, 7: .004, 8: .08, 10: .01, 12: .02, 14: .006, 16: .025, 24: .003, 32: .004}


@dataclass(frozen=True)
class Rhythm:
    tempo: float  # beats per minute, over the whole clip
    steps: list[int]  # where each strike falls, in sixteenths from the start of bar 1
    fit: float  # share of gaps that land close to the grid, 0..1
    beats: list[float]  # seconds at which each beat falls; every fourth starts a bar
    step: float  # typical seconds per sixteenth
    metronome: bool = False  # whether the beats come from a metronome in the recording


def _follow(times: np.ndarray, tempo: float | None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sixteenths before each strike, the length of one, and how far off the grid it is.

    Many guesses are followed at once. Each has a tempo and a pulse; every strike
    pulls them a little, so one late note does not shift the notes after it.
    """
    low, high = (tempo / 1.06, tempo * 1.06) if tempo else (SLOWEST, FASTEST)
    step = np.exp(np.arange(np.log(15 / high), np.log(15 / low), 0.01))
    cost = (np.log(step * (tempo or USUAL) / 15) / (0.03 if tempo else SPREAD)) ** 2 / 2
    pulse = np.full(len(step), times[0])
    counts = np.array(list(LENGTHS))
    usual = np.array(list(LENGTHS.values()))
    last = np.zeros(len(step), dtype=int)
    trail = []
    for time in times[1:]:
        error = time - (pulse[:, None] + counts * step[:, None])
        spread = np.hypot(TIMING, 0.02 * counts * step[:, None])
        chance = -np.log((1 - REPEAT) * usual + REPEAT * (counts == last[:, None]))
        each = cost[:, None] + error**2 / (2 * spread**2) + chance + np.log(spread / TIMING)
        gap = np.maximum(np.round((time - pulse) / step), 1)
        # After a hesitation people come back in on a beat, not a sixteenth beside it.
        gap = np.where(gap >= 6, 4 * np.round((time - pulse) / step / 4), gap)
        # One more choice: the gap means nothing and the pulse starts again here.
        each = np.concatenate([each, (cost + LOST)[:, None]], axis=1)
        order = np.argsort(each, axis=None)[: 4 * GUESSES]
        parent, choice = np.unravel_index(order, each.shape)
        lost = choice == len(counts)
        amount = np.where(lost, gap[parent], counts[np.minimum(choice, len(counts) - 1)])
        off = np.where(lost, 0.0, error[parent, np.minimum(choice, len(counts) - 1)])
        length = step[parent] * np.exp(np.clip(0.12 * off / (amount * step[parent]), -0.03, 0.03))
        beat = np.where(lost, time, time - 0.6 * off)
        # Guesses that have become the same are one guess.
        same = np.stack([np.round(np.log(length) / 0.004), np.round(beat / 0.004), amount], axis=1)
        keep = np.sort(np.unique(same, axis=0, return_index=True)[1])[:GUESSES]
        trail.append((parent[keep], amount[keep].astype(int), length[keep], np.where(lost, np.inf, off)[keep]))
        cost, step, pulse, last = each[parent, choice][keep], length[keep], beat[keep], amount[keep]
    at, found = int(cost.argmin()), []
    for parent, amount, length, off in reversed(trail):
        found.append((amount[at], length[at], off[at]))
        at = int(parent[at])
    amounts, lengths, off = zip(*reversed(found))
    return np.array(amounts), np.array(lengths), np.array(off)


def _phase(steps: np.ndarray, weight: np.ndarray, every: int = 1) -> int:
    """How many sixteenths into a bar the first strike is."""
    pull = np.array([3, 0, 1, 0, 2, 0, 1, 0, 2.5, 0, 1, 0, 2, 0, 1, 0], dtype=float)
    scores = [float((weight * pull[(steps + shift) % BAR]).sum()) for shift in range(BAR)]
    # Most clips start on the first beat, so anything else has to be clearly better.
    scores[0] += 0.12 * weight.sum()
    return every * int(np.argmax(scores[::every]))


def _first(steps: np.ndarray, times: np.ndarray, weight, bar_at: float | None, every: int = 1) -> int:
    """What to add to the steps so that bars start in the right place, in jumps of `every`."""
    if bar_at is not None:
        return -int(steps[np.abs(times - bar_at).argmin()]) % BAR
    longest = np.append(np.minimum(np.diff(steps), 8), 4)  # long notes tend to start on strong beats
    weight = (np.ones(len(times)) if weight is None else np.asarray(weight)) * np.sqrt(longest)
    return _phase(steps, weight, every)


def _usual_speed(times, counts, lengths, off):
    """The same rhythm can be written at half or double speed; prefer an ordinary tempo."""
    for _ in range(2):
        tempo = 15 / float(np.median(lengths))
        if tempo > HIGHEST_USUAL and (counts % 2 == 1).mean() <= 0.1:
            tempo /= 2
        elif tempo < HIGHEST_USUAL / 2:
            tempo *= 2
        else:
            break
        new = _follow(times, tempo)
        # The same allowance for both, or the finer grid would look worse just for being finer.
        room = 0.25 * min(float(np.median(lengths)), float(np.median(new[1])))
        fits = [(np.abs(o) < room).mean() for o in (off, new[2])]
        if fits[1] < fits[0] - 0.1:
            break
        counts, lengths, off = new
    return counts, lengths, off


def _on_clicks(times, clicks, weight, tempo, bar_at) -> Rhythm:
    """Place strikes against a metronome, which says exactly where the beats are."""
    period, offset = np.polyfit(np.arange(len(clicks)), clicks, 1)
    if tempo:  # the person may count two clicks as one beat, or the other way round
        period *= 2.0 ** np.clip(np.round(np.log2(60 / tempo / period)), -2, 2)
    step = period / 4
    exact = (times - offset) / step
    # A player sits slightly ahead of or behind the click throughout.
    lean = float(np.angle(np.exp(2j * np.pi * exact).mean()) / (2 * np.pi))
    exact = exact - lean
    near = np.round(exact).astype(int)
    shifts = np.arange(-2, 7)
    cost, back = (exact[0] - near[0] - shifts) ** 2, []
    for i in range(1, len(times)):  # every strike needs a sixteenth of its own
        allowed = near[i - 1] + shifts[:, None] < near[i] + shifts[None]
        reach = np.where(allowed, cost[:, None], np.inf)
        if not np.isfinite(reach.min(axis=0)).any():
            near[i:] += near[i - 1] + 7 - near[i]
            reach = np.repeat(cost[:, None], len(shifts), axis=1)
        back.append(reach.argmin(axis=0))
        cost = reach.min(axis=0) + (exact[i] - near[i] - shifts) ** 2
    at = [int(cost.argmin())]
    for pointers in reversed(back):
        at.insert(0, int(pointers[at[0]]))
    raw = near + shifts[at]
    start = 4 * int(np.floor(raw[0] / 4))  # bars can only begin on a click
    steps = raw - start
    first = _first(steps, times, weight, bar_at, every=4)
    grid = np.arange(0, steps[-1] + first + 5, 4)
    beats = offset + (grid - first + start) * step
    return Rhythm(round(60 / period, 1), [int(s) for s in steps + first], float((np.abs(exact - raw) < 0.25).mean()),
                  [round(float(b), 3) for b in beats], float(step), True)


def find(times: list[float], weight: list[float] | None = None, tempo: float | None = None,
         bar_at: float | None = None, clicks: np.ndarray | None = None) -> Rhythm:
    """`tempo` and `bar_at` (a moment at which a bar starts) are given by a person, if known.
    `clicks` are the times of a metronome, if one was heard."""
    times = np.asarray(times, dtype=float)
    if clicks is not None and len(clicks) and len(times):
        return _on_clicks(times, np.asarray(clicks, dtype=float), weight, tempo, bar_at)
    if len(times) < 2:
        beat = tempo or USUAL
        return Rhythm(beat, [0] * len(times), 0.0, [float(t) for t in times], 15 / beat)
    counts, lengths, off = _follow(times, tempo)
    if tempo is None:
        counts, lengths, off = _usual_speed(times, counts, lengths, off)
    steps = np.concatenate([[0], np.cumsum(counts)])
    steps = steps + _first(steps, times, weight, bar_at)
    step = float(np.median(lengths))
    grid = np.arange(0, steps[-1] + 5, 4)
    beats = np.interp(grid, steps, times)
    beats = np.where(grid < steps[0], times[0] - (steps[0] - grid) * lengths[0], beats)
    beats = np.where(grid > steps[-1], times[-1] + (grid - steps[-1]) * lengths[-1], beats)
    return Rhythm(round(15 / step, 1), [int(s) for s in steps], float((np.abs(off) < 0.25 * lengths).mean()),
                  [round(float(b), 3) for b in beats], step)
