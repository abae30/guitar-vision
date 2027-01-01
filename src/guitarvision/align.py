"""Line up a tab with a recording of somebody playing it.

The tab says which notes, on which strings and how; the recording says when, and whether they
were really played. The person may play only a part, at any tempo, and make mistakes. So the
order of the notes is matched first, as a whole, and the beat is then read off the matches to
look for single notes near where they should be.

What both agree on needs no person. Everything else becomes a question with a reason:

    "unheard"  the tab has it, the recording does not seem to
    "extra"    it was heard, but the tab does not have it
    "differs"  heard as something else than the tab says; the note is as heard, "tab" is as written
    "place"    the pitch agrees, but the hand was somewhere else on the neck
"""

from bisect import bisect_left
from dataclasses import dataclass, field

import numpy as np

from guitarvision import fusion, techniques
from guitarvision.audio import FAINT, Note
from guitarvision.theory import Position

SKIP_TAB = 0.7  # cost, per note, of something in the tab that was not played
SKIP_HEARD = 0.6  # the same for something played that is not in the tab
WRONG = 0.8  # cost of a wrong pitch inside a match
NEAR = 0.16  # seconds around its expected time to look for a single note
FAR = 5  # frets between hand and tab that cannot be a mistake of the camera
ENOUGH = 0.5  # share of the notes that must agree, or it is another piece
FEWEST = 6


@dataclass
class Result:
    agreed: list[dict] = field(default_factory=list)  # {"time", "string", "fret", "how", "origin"}
    questions: list[dict] = field(default_factory=list)  # the same, with "why"
    extra: list[Note] = field(default_factory=list)  # heard, but not in the tab
    start: float = 0.0  # the part of the recording that the tab covers
    end: float = 0.0

    @property
    def share(self) -> float:
        return len(self.agreed) / max(len(self.agreed) + len(self.questions) + len(self.extra), 1)


def _midi(n: dict) -> int:
    return Position(n["string"], n["fret"]).midi()


def _pitches(n: dict) -> set[int]:
    """What a note may be heard as: a bend also as the note it goes to."""
    base = _midi(n)
    return {base, base + int(n["how"][1])} if n["how"][:1] in ("b", "r") and n["how"] else {base}


def _path(chords: list[list[dict]], strikes: list[list[Note]]) -> list[tuple[int, int]]:
    """Best pairing of chords in the tab with strikes in the recording, both in order.

    Starting and stopping anywhere in the tab is free, and so is playing something before or after.
    """
    heard = np.zeros((len(strikes), 128), dtype=bool)
    for j, strike in enumerate(strikes):
        heard[j, [n.midi for n in strike]] = True
    sizes, skip = heard.sum(axis=1), SKIP_HEARD * np.sqrt(heard.sum(axis=1))
    along = np.concatenate([[0.0], np.cumsum(skip)])
    best = np.zeros(len(strikes) + 1)
    came = np.zeros((len(chords) + 1, len(strikes) + 1), dtype=np.int8)  # 0 begins here, 1 pair, 2 skips tab, 3 skips heard
    top, where = 0.0, (0, 0)
    for i, chord in enumerate(chords, 1):
        hits = sum(heard[:, sorted(_pitches(n))].any(axis=1).astype(float) for n in chord)
        match = (hits - WRONG * (len(chord) - hits) * 0.5 - WRONG * np.maximum(sizes - hits, 0) * 0.5) / np.sqrt(len(chord))
        match = np.where(hits > 0, match, -WRONG)
        options = np.stack([np.zeros(len(best)), np.concatenate([[-np.inf], best[:-1] + match]), best - SKIP_TAB * np.sqrt(len(chord))])
        pick = options.argmax(axis=0)
        now = options.max(axis=0)
        # Skipping strikes costs the same wherever one starts, so one sweep finds the best start.
        raised = np.maximum.accumulate(now + along)
        swept = raised - along
        pick[swept > now + 1e-9] = 3
        came[i], best = pick, swept
        if best.max() > top:
            top, where = float(best.max()), (i, int(best.argmax()))
    pairs, (i, j) = [], where
    while i and j and came[i, j]:
        if came[i, j] == 1:
            if any(n.midi in _pitches(t) for t in chords[i - 1] for n in strikes[j - 1]):
                pairs.append((i - 1, j - 1))
            i, j = i - 1, j - 1
        elif came[i, j] == 2:
            i -= 1
        else:
            j -= 1
    return pairs[::-1]


def _expected(beats: list[float], anchors: list[tuple[float, float]]) -> np.ndarray:
    """When each beat should fall, from (beat, time) pairs."""
    at, when = zip(*anchors)
    pace = (when[-1] - when[0]) / max(at[-1] - at[0], 1e-6)
    beats = np.asarray(beats, dtype=float)
    inside = np.interp(beats, at, when)
    return np.where(beats < at[0], when[0] + (beats - at[0]) * pace, np.where(beats > at[-1], when[-1] + (beats - at[-1]) * pace, inside))


def _glided(pitch: np.ndarray, time: float, midi: int) -> bool:
    """Whether the pitch line gets to this note around this moment, though nothing was struck."""
    step = techniques.STEP
    part = pitch[max(int((time - 0.08) / step), 0):int((time + 0.2) / step)]
    return bool((np.abs(part - midi) < 0.4).sum() * step >= 0.05)


def align(tab: list[dict], heard: list[Note], rows: np.ndarray, pitch: np.ndarray, frames: list = (), timed: bool = True) -> Result | None:
    """`heard` are the notes found in the recording and `rows` every sound, however faint.

    None if the tab does not seem to be what was played.
    """
    chords: list[list[dict]] = []
    for n in sorted(tab, key=lambda n: (n["beat"], n["string"])):
        if chords and n["beat"] - chords[-1][0]["beat"] < 0.02:
            chords[-1].append(n)
        else:
            chords.append([n])
    heard = sorted(heard, key=lambda n: n.onset)
    strikes = [[heard[i] for i in g] for g in fusion.strikes([n.onset for n in heard])]
    if not chords or not strikes:
        return None
    pairs = _path(chords, strikes)
    if len(pairs) < 2:
        return None

    first, last = pairs[0][0], pairs[-1][0]
    anchors = [(chords[i][0]["beat"], strikes[j][0].onset) for i, j in pairs]
    due = dict(zip(range(first, last + 1), _expected([chords[i][0]["beat"] for i in range(first, last + 1)], anchors)))
    paired, used = dict(pairs), set()
    slots = {id(n): k for k, n in enumerate(heard)}
    result, open_ = Result(), []

    def add(note: dict, time: float, origin: Note | None, why: str = "", **more) -> None:
        item = {"time": round(float(time), 3), "string": note["string"], "fret": note["fret"], "how": note["how"],
                "origin": origin and {"time": round(origin.onset, 3), "midi": origin.midi}, **more}
        if why:
            result.questions.append({**item, "why": why})
        else:
            result.agreed.append(item)

    def settle(note: dict, time: float, origin: Note | None) -> None:
        """The sound agrees; does the hand?"""
        hand = techniques.hand_fret(frames, time + 0.03) if len(frames) and note["fret"] else np.nan
        # The hand is judged by all its fingers, which cover about four frets.
        add(note, time, origin, "place" if abs(hand - note["fret"]) > FAR else "")

    # First what was struck together, then what came a little earlier or later.
    for i in range(first, last + 1):
        for note in chords[i]:
            here = [n for n in strikes[paired[i]] if n.midi in _pitches(note) and slots[id(n)] not in used] if i in paired else []
            if here:
                used.add(slots[id(here[0])])
                settle(note, here[0].onset, here[0])
            else:
                open_.append((i, note))
    onsets, left = [n.onset for n in heard], []
    for i, note in open_:
        around = range(bisect_left(onsets, due[i] - NEAR), bisect_left(onsets, due[i] + NEAR))
        near = [k for k in around if k not in used and heard[k].midi in _pitches(note)]
        if near:
            k = min(near, key=lambda k: abs(onsets[k] - due[i]))
            used.add(k)
            settle(note, onsets[k], heard[k])
        else:
            left.append((i, note))
    taken = {(n.midi, round(n.onset, 3)) for n in heard}
    for i, note in left:
        # Too faint to count by itself, but the tab says to expect it.
        faint = [r for r in rows if r[3] >= FAINT and abs(r[0] - due[i]) <= NEAR and int(r[2]) in _pitches(note)
                 and (int(r[2]), round(float(r[0]), 3)) not in taken]
        if faint:
            r = max(faint, key=lambda r: r[3])
            taken.add((int(r[2]), round(float(r[0]), 3)))
            settle(note, max(float(r[0]), 0.0), None)
        elif note["how"] in ("s", "h", "p") and len(chords[i]) == 1 and i in range(first + 1, last) and _glided(pitch, due[i], _midi(note)):
            settle(note, due[i], None)
        else:
            near = [k for k in range(len(heard)) if k not in used and abs(onsets[k] - due[i]) <= NEAR]
            if near:
                k = min(near, key=lambda k: abs(heard[k].midi - _midi(note)))
                used.add(k)
                # Where the wrong note was played is not known, so the nearest place is offered.
                wrong = min((Position(s, heard[k].midi - Position(s, 0).midi()) for s in range(6)),
                            key=lambda p: (not 0 <= p.fret <= 24, abs(p.string - note["string"]), abs(p.fret - note["fret"])))
                add({"string": wrong.string, "fret": wrong.fret, "how": ""}, onsets[k], heard[k], "differs",
                    tab={"string": note["string"], "fret": note["fret"], "how": note["how"]})
            else:
                add(note, due[i], None, "unheard")

    result.start, result.end = anchors[0][1] - 0.06, anchors[-1][1] + 0.06
    result.extra = [n for k, n in enumerate(heard) if k not in used and result.start <= n.onset <= result.end]
    agreed = len(result.agreed) + sum(q["why"] == "place" for q in result.questions)
    asked = len(result.questions) + len(result.extra)
    if agreed < FEWEST or agreed / (len(result.agreed) + asked) < ENOUGH:
        return None
    return result
