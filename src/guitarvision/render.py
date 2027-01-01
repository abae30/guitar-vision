"""Tab as text, JSON and Guitar Pro."""

import json
from dataclasses import dataclass, field
from pathlib import Path

import guitarpro

from guitarvision.audio import Note
from guitarvision.fusion import Choice
from guitarvision.rhythm import BAR
from guitarvision.theory import STANDARD_TUNING, note_name

LABELS = ("E", "A", "D", "G", "B", "e")  # index 0 = low E


@dataclass(frozen=True)
class Strike:
    step: int  # sixteenths from the start of bar 1
    length: int  # in sixteenths; a rest follows if the next strike is later
    frets: dict[int, int]  # string -> fret
    how: dict[int, str] = field(default_factory=dict)  # string -> technique, see techniques.py
    time: float = field(default=0.0, compare=False)  # seconds into the clip
    marks: dict[int, str] = field(default_factory=dict, compare=False)  # string -> what a second look changed
    ids: dict[int, float] = field(default_factory=dict, compare=False)  # string -> time of the note as it is saved


def _written(strikes: list[Strike]) -> list[dict[int, str]]:
    """What to write on each string: 7, h9, p7, /9, \\7, 7b9, 7b9r7 if it comes back down, or <12> for a harmonic."""
    before, result = {}, []
    for s in strikes:
        row = {}
        for string, fret in s.frets.items():
            how, last = s.how.get(string, ""), before.get(string)
            text = str(fret)
            if how in ("h", "p"):
                text = how + text
            elif how == "s":
                text = ("\\" if last is not None and last > fret else "/") + text
            elif how == "n":
                text = f"<{fret}>"
            elif how:
                text += f"b{fret + int(how[1])}" + (f"r{fret}" if how[0] == "r" else "")
            row[string] = text
        before.update(s.frets)
        result.append(row)
    return result


def ascii_tab(strikes: list[Strike], names: dict[int, str] | None = None, width: int = 104) -> str:
    """Tab in 4/4 with bar lines, spaced by time, with the beats counted above.

    `names` are chord names to write above, by step.
    """
    if not strikes:
        return ""
    unit = 1 if any(s.step % 2 for s in strikes) else 2  # sixteenths per column
    written = _written(strikes)
    cell = 1 + max(len(text) for row in written for text in row.values())
    columns = BAR // unit
    count = ("1", "e", "&", "a", "2", "e", "&", "a", "3", "e", "&", "a", "4", "e", "&", "a")[::unit]
    bars = [{} for _ in range(strikes[-1].step // BAR + 1)]
    for s, row in zip(strikes, written):
        bars[s.step // BAR][s.step % BAR // unit] = row
    across = max((width - 2) // (columns * cell + 2), 1)
    blocks = []
    for start in range(0, len(bars), across):
        some = bars[start:start + across]
        lines = ["   " + "  ".join("".join(c.ljust(cell) for c in count) for _ in some).rstrip()]
        if names:
            above = ""
            for step in sorted(s for s in names if start * BAR <= s < (start + across) * BAR):
                bar, within = divmod(step - start * BAR, BAR)
                above = above.ljust(3 + bar * (columns * cell + 2) + within // unit * cell) + names[step] + " "
            lines.insert(0, above.rstrip())
        for string in range(5, -1, -1):
            lines.append(LABELS[string] + "|" + "|".join("-" + "".join(
                str(bar.get(i, {}).get(string, "")).ljust(cell, "-") for i in range(columns)) for bar in some) + "|")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def write_json(path: Path, notes: list[Note], choices: list[Choice], how: list[str] | None = None) -> None:
    path.write_text(json.dumps([
        {
            "time": round(n.onset, 3), "duration": round(n.duration, 3),
            "midi": n.midi, "note": note_name(n.midi),
            "string": c.position.string, "fret": c.position.fret, "how": h,
            # Doubt about whether it is a note counts as well as doubt about where.
            "confidence": round(min(c.confidence, n.attack / 0.6, 1.0), 3),
        }
        for n, c, h in zip(notes, choices, how or [""] * len(notes))
    ], indent=2))


NOTATED = {16: (1, False), 12: (2, True), 8: (2, False), 6: (4, True), 4: (4, False), 3: (8, True), 2: (8, False), 1: (16, False)}


def _notated(step: int, length: int) -> list[tuple[int, int]]:
    """Split a length into (step, length) pieces that can be written, none crossing a bar."""
    pieces = []
    while length:
        room = min(length, BAR - step % BAR)
        if step % 4:  # finish the beat first, so the beats stay visible
            room = min(room, 4 - step % 4)
        piece = next(n for n in NOTATED if n <= room)
        pieces.append((step, piece))
        step, length = step + piece, length - piece
    return pieces


def _bend(semitones: int, release: bool) -> guitarpro.BendEffect:
    top = 2 * semitones  # quarter tones
    shape = [(0, 0), (4, top), (8, top), (12, 0)] if release else [(0, 0), (6, top), (12, top)]
    return guitarpro.BendEffect(type=guitarpro.BendType.bendRelease if release else guitarpro.BendType.bend, value=top,
                                points=[guitarpro.BendPoint(at, value) for at, value in shape])


def write_guitar_pro(path: Path, strikes: list[Strike], tempo: float, title: str) -> None:
    song = guitarpro.Song()
    song.title, song.tempo = title, max(int(round(tempo)), 1)
    track = song.tracks[0]
    # Guitar Pro numbers strings from 1 = high E.
    track.strings = [guitarpro.GuitarString(6 - i, v) for i, v in reversed(list(enumerate(STANDARD_TUNING)))]
    header, measure = song.measureHeaders[0], track.measures[0]

    # (step, length, strike or None for a rest, whether it continues the piece before)
    pieces, now = [], 0
    for s in strikes:
        pieces += [(a, n, None, False) for a, n in _notated(now, s.step - now)]
        pieces += [(a, n, s, i > 0) for i, (a, n) in enumerate(_notated(s.step, s.length))]
        now = s.step + s.length
    pieces += [(a, n, None, False) for a, n in _notated(now, -now % BAR)]

    latest = {}  # string -> the last note written on it
    for step, length, strike, tied in pieces:
        if step and step % BAR == 0:
            header = guitarpro.MeasureHeader(number=header.number + 1, start=header.start + header.length)
            song.measureHeaders.append(header)
            measure = guitarpro.Measure(track, header)
            track.measures.append(measure)
        value, dotted = NOTATED[length]
        voice = measure.voices[0]
        beat = guitarpro.Beat(voice, duration=guitarpro.Duration(value=value, isDotted=dotted))
        beat.status = guitarpro.BeatStatus.normal if strike else guitarpro.BeatStatus.rest
        for string, fret in sorted((strike.frets if strike else {}).items(), reverse=True):
            note = guitarpro.Note(
                beat, value=fret, string=6 - string, type=guitarpro.NoteType.tie if tied else guitarpro.NoteType.normal)
            how = "" if tied else strike.how.get(string, "")
            # Guitar Pro puts slides and hammer-ons on the note they start from.
            if how == "s" and string in latest:
                latest[string].effect.slides = [guitarpro.SlideType.shiftSlideTo]
            elif how in ("h", "p") and string in latest:
                latest[string].effect.hammer = True
            elif how == "n":
                note.effect.harmonic = guitarpro.NaturalHarmonic()
            elif how[:1] in ("b", "r") and how:
                note.effect.bend = _bend(int(how[1]), how[0] == "r")
            beat.notes.append(note)
            latest[string] = note
        voice.beats.append(beat)
    guitarpro.write(song, str(path), version=(5, 1, 0))
