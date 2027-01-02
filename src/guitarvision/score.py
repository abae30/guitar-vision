"""Turn notes into what the page draws: columns of numbers, in bars if the beat is known.

A column is everything struck at one moment. The page decides where columns go; here it
is only worked out what belongs together, how long it lasts, what each slide or
hammer-on starts from, and what the chords are called.
"""

import numpy as np

from guitarvision import chords, fusion, render, rhythm
from guitarvision.render import Strike

LINKED = 1.5  # seconds a string may have been silent for a slide to start from its last note


Timed = tuple[float, float, dict]  # start, end, note


def timed(notes: list[dict]) -> list[Timed]:
    """Notes as they are saved, ready to be arranged."""
    return sorted(((n["time"], n["time"] + n.get("duration", 0.5), n) for n in notes), key=lambda n: n[0])


def _groups(notes: list[Timed]) -> list[list[Timed]]:
    """Notes struck together."""
    found = fusion.strikes([a for a, _, _ in notes], [n["midi"] for _, _, n in notes], [b for _, b, _ in notes])
    groups: list[list[Timed]] = []
    for indices in found:
        groups.append([])
        for i in indices:
            note = notes[i][2]
            # A string sounds one note at a time, so a fast run on one is not a strum. A removed
            # note and its replacement do share a moment.
            if any(n["string"] == note["string"] and "gone" not in (n.get("mark"), note.get("mark")) for _, _, n in groups[-1]):
                groups.append([])
            groups[-1].append(notes[i])
    return groups


def _strike(group: list[Timed], step: int = 0, length: int = 1) -> Strike:
    # Where a removed note and its replacement share a string, the replacement is shown.
    played = sorted((n for _, _, n in group), key=lambda n: n.get("mark") != "gone")
    return Strike(step, length, {n["string"]: n["fret"] for n in played},
                  {n["string"]: n["how"] for n in played if n.get("how")}, group[0][0],
                  {n["string"]: n["mark"] for n in played if n.get("mark")},
                  {n["string"]: n["time"] for n in played if "time" in n})


def _strikes(groups: list[list[Timed]], steps: list[int], step: float) -> list[Strike]:
    strikes = []
    for k, group in enumerate(groups):
        rings = max(int(np.ceil((max(b for _, b, _ in group) - group[0][0]) / step)), 1)
        space = steps[k + 1] - steps[k] if k + 1 < len(groups) else min(rings, rhythm.BAR // 2)
        # Only a clear silence is written as a rest.
        length = min(rings + rings % 2, space) if space > 4 and rings < 0.75 * space else space
        strikes.append(_strike(group, steps[k], length))
    return strikes


def arrange(notes: list[Timed], tempo: float | None = None, bar_at: float | None = None,
            clicks: np.ndarray | None = None) -> tuple[list[Strike], rhythm.Rhythm]:
    """Strikes on a grid of sixteenths, with the beat worked out from the playing."""
    groups = _groups(sorted(notes, key=lambda n: n[0]))
    weights = []
    for k, group in enumerate(groups):
        pitches = {n["midi"] for _, _, n in group}
        before = {n["midi"] for _, _, n in groups[k - 1]} if k else set()
        # Bars tend to start where the chord changes.
        changed = k > 0 and len(group) >= 3 and len(pitches & before) < 0.5 * len(pitches)
        weights.append(1 + 0.25 * (len(group) - 1) + 3 * changed)
    found = rhythm.find([g[0][0] for g in groups], weights, tempo, bar_at, clicks)
    return _strikes(groups, found.steps, found.step), found


def on_beat(notes: list[Timed], grid: dict) -> list[Strike]:
    """Strikes against a beat the player followed.

    `grid` has the tempo and, for the start and after every pause, when a bar began and which
    step that was. People play a little ahead of or behind a beat. How much is learned from
    the notes before each one only, so what has been written never changes.
    """
    step, starts = 15 / grid["tempo"], grid["starts"]
    groups, steps, lean, kept = _groups(notes), [], 0.0, []
    for group in groups:
        time = group[0][0]
        begun = [s for s in starts if s["at"] - 1.5 * step <= time]
        if not begun:
            continue  # noodling during the count-in
        exact = begun[-1]["step"] + (time - begun[-1]["at"]) / step
        at = max(round(exact - lean), begun[-1]["step"], steps[-1] + 1 if steps else 0)
        lean = float(np.clip(lean + 0.1 * np.clip(exact - at - lean, -0.5, 0.5), -0.6, 0.6))
        steps.append(int(at))
        kept.append(group)
    return _strikes(kept, steps, step)


def beat_times(grid: dict) -> list[list[float]]:
    """Moments with the step they fall on, for a line that follows the music. Between them it moves evenly."""
    step, result = 15 / grid["tempo"], []
    for i, start in enumerate(grid["starts"]):
        if i:  # it stopped in the middle of a bar and went on at the start of another
            before = grid["starts"][i - 1]
            until = max(start["at"] - start.get("early", 0.25), before["at"])
            result.append([round(until, 3), round(before["step"] + (until - before["at"]) / step, 2)])
        result.append([start["at"], start["step"]])
    return result


def _columns(strikes: list[Strike]) -> list[dict]:
    names = chords.names([s.frets for s in strikes])
    columns, last = [], {}  # string -> (time, fret) of its last note
    for s, name in zip(strikes, names):
        notes = []
        for string, fret in sorted(s.frets.items()):
            note = {"string": string, "fret": fret}
            if string in s.marks:
                note["mark"] = s.marks[string]
            if string in s.ids:
                note["id"] = s.ids[string]
            how = s.how.get(string, "")
            if how:
                note["how"] = how
            if how in ("s", "h", "p"):
                time, before = last.get(string, (-np.inf, fret))
                if before != fret and s.time - time <= LINKED:
                    note["from"] = before
            notes.append(note)
        last.update({string: (s.time, fret) for string, fret in s.frets.items()})
        column = {"time": round(s.time, 3), "notes": notes}
        if name:
            column["chord"] = name
        columns.append(column)
    return columns


def free(notes: list[Timed]) -> dict:
    """Without a beat: just columns, to be spaced by time."""
    return {"columns": _columns([_strike(group) for group in _groups(sorted(notes, key=lambda n: n[0]))])}


def bars(strikes: list[Strike], tempo: float, playing: bool = False, beats: list[list[float]] | None = None) -> dict:
    """Bars of 4/4: what is not played is a rest, what is held over is tied.

    The last bar is filled up with rests too, unless someone is still playing it.
    `beats` says when things are played, see beat_times.
    """
    result = [[] for _ in range((strikes[-1].step + max(strikes[-1].length, 1) - 1) // rhythm.BAR + 1)] if strikes else []

    def write(step: int, length: int, column: dict | None) -> None:
        for i, (at, size) in enumerate(render._notated(step, length)):
            piece = {"step": at % rhythm.BAR, "length": size}
            if column is None:
                piece["rest"] = True
            elif i:  # still sounding
                piece |= {"tied": True, "notes": [{"string": n["string"], "fret": n["fret"]} for n in column["notes"]]}
            else:
                piece |= column
            result[at // rhythm.BAR].append(piece)

    now = 0
    for strike, column in zip(strikes, _columns(strikes)):
        write(now, strike.step - now, None)
        write(strike.step, strike.length, column)
        now = strike.step + strike.length
    if not playing:
        write(now, -now % rhythm.BAR, None)
    return {"tempo": round(tempo), "bars": result, "beats": beats or []}
