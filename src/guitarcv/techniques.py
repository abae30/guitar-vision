"""Tell slides and bends from separately fretted notes.

A technique is written as a short code: "s" slide, "h" hammer-on and "p" pull-off from
the note before on that string, "b2" a bend up two semitones, "r2" one that comes back
down, and "" for a plain note.

Both make the pitch glide. In a slide the hand travels along the neck by as many
frets as the pitch changes; in a bend it stays where it is. Hammer-ons and pull-offs
are not detected, only marked by hand: they sound too much like softly picked notes.
"""

from dataclasses import replace

import numpy as np

from guitarcv.audio import PITCH_STEP as STEP, Note
from guitarcv.fretboard import fret_x
from guitarcv.theory import MAX_FRET

CODES = {"", "s", "h", "p", "b1", "b2", "b3", "r1", "r2", "r3"}
LOWEST_BEND = 50  # the D string open; lower strings are hardly ever bent, and trace less clearly
WIDEST_BEND = 3.4  # semitones
SLOWEST = int(0.15 / STEP)  # longest a bend takes to get clearly off its own note
_FRETS = np.array([fret_x(n) for n in range(MAX_FRET + 1)])


def hand_fret(frames, time: float) -> float:
    """Where along the neck the fingers are, in frets."""
    seen = [f.fingers[:, 0].mean() for f in frames[max(int(time * 30) - 3, 0):int(time * 30) + 4]
            if f.fingers is not None and abs(f.time - time) < 0.04]
    return float(np.interp(np.median(seen), _FRETS, np.arange(MAX_FRET + 1))) if seen else np.nan


def travel(frames, time: float) -> float:
    """Frets the hand moves around this moment."""
    return hand_fret(frames, time + 0.1) - hand_fret(frames, time - 0.1)


def _still(frames, time: float) -> bool:
    return abs(np.nan_to_num(travel(frames, time))) < 1


def _fits(moved: float, frets: int) -> bool:
    """Whether the hand went about as far as the pitch says, and the same way."""
    return bool(moved * frets > 0 and max(0.95, 0.6 * abs(frets)) <= abs(moved) <= 1.6 * abs(frets) + 0.6)


def _between(pitch: np.ndarray, start: float, end: float, low: float, high: float) -> float:
    """Seconds spent clearly between two pitches."""
    part = pitch[max(int(start / STEP), 0):int(end / STEP)]
    return float(((part > low + 0.3) & (part < high - 0.3)).sum() * STEP)


def _alone(notes: list[Note], i: int) -> bool:
    """Whether nothing else is struck with this note, so its pitch can be followed."""
    return not any(j != i and abs(n.onset - notes[i].onset) < 0.03 for j, n in enumerate(notes))


def bends(notes: list[Note], pitch: np.ndarray, frames, faint: list[Note] = ()) -> list[Note]:
    """Find bent notes, joining the pieces they were heard as, and notes only slid to.

    A pitch that glides from one fretted note to another could be anything. What gives a
    bend away is a pitch no fret has: well above the note that was heard with nothing new
    struck there, or a quarter tone sharp and sinking into the note below without a pick.

    A string bent right after it is picked is heard only faintly, so `faint` notes are
    let in where nothing else starts and the pitch line shows a bend from them.
    """
    settled = pitch[~np.isnan(pitch)]
    off = float(np.median((settled + 0.5) % 1 - 0.5)) if len(settled) else 0.0
    pitch = pitch - off  # the guitar's own tuning
    for n in sorted(faint, key=lambda n: -n.attack):
        up = _above(pitch, n.onset, n.onset + 0.8, n.midi) if n.midi >= LOWEST_BEND else None
        if up and _still(frames, up[3]) and not any(m.onset < up[1] and m.onset + m.duration > n.onset - 0.05 for m in notes):
            notes = sorted([*notes, replace(n, duration=max(n.duration, up[1] - n.onset))], key=lambda m: m.onset)
    result, i = [], 0
    while i < len(notes):
        first = notes[i]
        after = notes[i + 1] if i + 1 < len(notes) else None
        end = first.onset + first.duration
        if _alone(notes, i) and first.midi >= LOWEST_BEND:
            limit = min(after.onset if after else np.inf, first.onset + 2)
            top = after if after and 0 < after.midi - first.midi <= 3 and _alone(notes, i + 1) \
                and after.onset < end + 0.04 and _glides_up(first, after, pitch) \
                and all(_still(frames, after.onset - ago) for ago in (0, 0.05, 0.1)) else None
            if top:
                back = notes[i + 2] if i + 2 < len(notes) else None
                back = back if back and back.midi == first.midi and back.onset - top.onset - top.duration < 0.12 \
                    and _alone(notes, i + 2) and _glides_up(back, top, pitch, back.onset) else None
                last = back or top
                result.append(replace(first, duration=last.onset + last.duration - first.onset,
                                      bend=f"{'r' if back else 'b'}{top.midi - first.midi}"))
                i += 3 if back else 2
                continue
            up = _above(pitch, first.onset, min(max(end, first.onset + 0.8), limit), first.midi)
            # A higher note struck just as the pitch gets there is that note, not a bend.
            if up and _still(frames, up[3]) and not (after and after.midi > first.midi and after.onset - up[3] < 0.15):
                # The same note heard again straight after is the string coming back down.
                back = after and after.midi == first.midi and after.onset - up[1] < 0.12 and _alone(notes, i + 1)
                last = after if back else first
                result.append(replace(first, duration=max(last.onset + last.duration, up[1]) - first.onset,
                                      bend=f"{'r' if back or up[2] else 'b'}{min(up[0], 3)}"))
                i += 2 if back else 1
                continue
            if up and not (after and after.midi > first.midi and after.onset - up[3] < 0.15) \
                    and _fits(travel(frames, up[3]), up[0]):
                # The hand went along: a slide to a note that was not heard as a new one.
                result += [replace(first, duration=up[3] - first.onset),
                           replace(first, onset=up[3], duration=up[1] - up[3], midi=first.midi + up[0])]
                i += 1
                continue
            if after and after.midi == first.midi - 1 and _alone(notes, i + 1) and _sinks(first, after, pitch) \
                    and _still(frames, after.onset):
                result.append(replace(first, midi=after.midi, duration=after.onset + after.duration - first.onset,
                                      attack=max(first.attack, after.attack), bend="r1"))
                i += 2
                continue
        result.append(first)
        i += 1
    return result


def _above(pitch: np.ndarray, start: float, end: float, midi: int) -> tuple[int, float, bool, float] | None:
    """(semitones, when it ends, whether it came down, when it got there) if the pitch glides up from this note and stays."""
    a = int((start + 0.01) / STEP)
    part = pitch[a:int((end - 0.01) / STEP)]
    high = np.flatnonzero((part > midi + 0.75) & (part < midi + WIDEST_BEND))
    if len(high) * STEP < 0.05:
        return None
    # Only the first stretch: what follows a gap is another note, or noise.
    high = np.split(high, np.flatnonzero(np.diff(high) > 0.04 / STEP) + 1)[0]
    if len(high) * STEP < 0.05:
        return None
    begin, stop = high[0], high[-1]
    rise = part[max(begin - 30, 0):begin + 1]
    if np.isnan(rise[-8:]).any() or np.abs(np.diff(rise[-8:])).max(initial=0) > 0.5:
        return None  # a jump: another note
    if not (np.abs(rise - midi) < 0.45).any():
        return None  # never was this note
    if begin > SLOWEST and not (part[begin - SLOWEST:begin] < midi + 0.3).any():
        return None  # drifting sharp as it dies away
    if (np.isnan(part[begin:stop + 1])).mean() > 0.1 or len(high) < 0.8 * (stop - begin + 1):
        return None
    top = float(np.percentile(part[high], 80))
    return max(int(round(top - midi)), 1), start + 0.01 + stop * STEP, bool((np.abs(part[stop:] - midi) < 0.4).sum() >= 4), start + 0.01 + begin * STEP


def _glides_up(low: Note, high: Note, pitch: np.ndarray, at: float | None = None) -> bool:
    """Whether the pitch takes so long, and goes so smoothly, that no finger landed on the higher note.

    Quicker bends sound just like hammer-ons, so they stay two notes.
    """
    at = high.onset if at is None else at
    part = pitch[max(int((at - 0.15) / STEP), 0):int((at + 0.15) / STEP)]
    between = np.flatnonzero((part > low.midi + 0.3) & (part < high.midi - 0.3))
    if not len(between):
        return False
    run = max(np.split(between, np.flatnonzero(np.diff(between) > 1) + 1), key=len)
    around = part[max(run[0] - 3, 0):run[-1] + 4]
    needed = 0.045 if high.midi - low.midi == 1 else 0.09
    return len(run) * STEP >= needed and not np.isnan(around).any() and np.abs(np.diff(around)).max() <= 0.35


def _sinks(a: Note, b: Note, pitch: np.ndarray) -> bool:
    """Whether a quarter-tone-sharp note sinks smoothly into the one a semitone below."""
    part = pitch[int((a.onset + 0.02) / STEP):int((b.onset + 0.06) / STEP)]
    if len(part) < 12 or np.isnan(part).mean() > 0.1:
        return False
    part = part[~np.isnan(part)]
    top = float(np.percentile(part, 80)) - a.midi
    falling = ((part > b.midi + 0.3) & (part < a.midi + 0.2)).sum() * STEP
    return 0.25 <= top <= 0.8 and falling >= 0.03 and np.abs(np.diff(part)).max() <= 0.5


def is_slide(before: tuple, after: tuple, pitch: np.ndarray, frames) -> bool:
    """Each is (start, end, string, fret, midi). Whether the finger slid from one to the other."""
    _, end, string, fret, midi = before
    start, _, string2, fret2, midi2 = after
    frets = fret2 - fret
    if string != string2 or not frets or not fret or not fret2 or start > end + 0.04:
        return False
    moved = travel(frames, start)
    glides = _between(pitch, start - 0.1, start + 0.12, min(midi, midi2), max(midi, midi2)) >= 0.02
    return glides and _fits(moved, frets)


def marks(notes: list[Note], choices, pitch: np.ndarray, frames) -> list[str]:
    """The technique of each placed note."""
    placed = [(n.onset, n.onset + n.duration, c.position.string, c.position.fret, n.midi) for n, c in zip(notes, choices)]
    return [n.bend or ("s" if i and _alone(notes, i) and _alone(notes, i - 1)
                       and is_slide(placed[i - 1], placed[i], pitch, frames) else "") for i, n in enumerate(notes)]
