"""Read a tab somebody else wrote: Guitar Pro files, or tab as text.

Every track becomes a list of notes in playing order, repeats written out:

    {"beat": 12.5, "string": 3, "fret": 7, "how": "h"}

`beat` counts quarter notes in a Guitar Pro file. Text says little about rhythm, so there
it is only how far along the line a note stands. Techniques are coded as in techniques.py.
"""

import io
import re
import zipfile
from dataclasses import dataclass, field
from xml.etree import ElementTree

import guitarpro

from guitarvision.techniques import HARMONICS
from guitarvision.theory import MAX_FRET, STANDARD_TUNING, note_name

LARGEST = 20_000_000  # bytes, also once unpacked
LONGEST = 5000  # bars with repeats written out


@dataclass
class Track:
    name: str
    tuning: tuple[int, ...] = STANDARD_TUNING  # low to high
    notes: list[dict] = field(default_factory=list)
    timed: bool = True  # whether `beat` really is rhythm

    @property
    def warning(self) -> str:
        if self.tuning == STANDARD_TUNING:
            return ""
        return "This tab is for a guitar tuned " + " ".join(note_name(p) for p in self.tuning) + \
            ". It was read as the same frets in standard tuning."


def read(data: bytes, name: str = "") -> list[Track]:
    """All guitar tracks with notes in them."""
    if len(data) > LARGEST:
        raise ValueError("that file is too large to be a tab")
    try:
        if data[:4] == b"PK\x03\x04":
            tracks = _gpif(data)
        elif b"FICHIER GUITAR PRO" in data[:40]:
            tracks = _guitar_pro(data)
        elif data[:4] in (b"BCFZ", b"BCFS"):
            raise ValueError("Guitar Pro 6 files cannot be read. Save it as .gp or .gp5 first")
        else:
            tracks = [read_text(data.decode("utf-8", "replace"))]
    except ValueError:
        raise
    except Exception as error:
        raise ValueError(f"{name or 'that file'} could not be read as a tab") from error
    tracks = [t for t in tracks if t.notes]
    if not tracks:
        raise ValueError("no guitar notes were found in it")
    return tracks


def _bend(points: list[float]) -> str:
    """The code for a bend from its heights in semitones."""
    top = round(max(points, default=0))
    return "" if top < 1 else f"{'r' if points[-1] < max(points) / 2 else 'b'}{min(top, 3)}"


def _finish(notes: list[dict]) -> list[dict]:
    """Work out hammer-ons, pull-offs and slides, which files keep on the note they start from."""
    last: dict[int, dict] = {}
    done = []
    for n in sorted(notes, key=lambda n: (n["beat"], n["string"])):
        before, how = last.get(n["string"]), n.pop("how", "")
        leaves = n.pop("leaves", "")
        if not how and before:
            how = before.get("_leaves", "")
        if how == "h" and before and before["fret"] > n["fret"]:
            how = "p"
        if how in ("h", "p", "s") and before and before["fret"] == n["fret"]:
            how = ""
        note = {"beat": round(float(n["beat"]), 4), "string": n["string"], "fret": n["fret"], "how": how, "_leaves": leaves}
        last[n["string"]] = note
        done.append(note)
    for n in done:
        del n["_leaves"]
    return done


def _order(bars: list[tuple[bool, int, set[int]]]) -> list[int]:
    """Bars in playing order. Each is (repeat starts, times played again, numbers of its ending)."""
    order, at, start, turn = [], 0, 0, 1
    while at < len(bars) and len(order) < LONGEST:
        opens, again, endings = bars[at]
        if opens and at != start:
            start, turn = at, 1
        if not endings or turn in endings:
            order.append(at)
            if again and turn <= again:
                at, turn = start, turn + 1
                continue
            if again:
                start, turn = at + 1, 1
        at += 1
    return order


# --- Guitar Pro 3 to 5
def _guitar_pro(data: bytes) -> list[Track]:
    song = guitarpro.parse(io.BytesIO(data))
    bars = [(h.isRepeatOpen, max(h.repeatClose, 0), {i + 1 for i in range(8) if h.repeatAlternative >> i & 1})
            for h in song.measureHeaders]
    quarter = guitarpro.Duration.quarterTime
    tracks = []
    for t in song.tracks:
        if t.isPercussionTrack or len(t.strings) != 6:
            continue
        notes, now = [], 0.0
        for number in _order(bars):
            measure = t.measures[number]
            for voice in measure.voices:
                for beat in voice.beats:
                    at = now + (beat.start - measure.start) / quarter
                    for n in beat.notes:
                        if n.type != guitarpro.NoteType.normal or not 0 <= n.value <= MAX_FRET:
                            continue  # tied notes are not struck, dead ones have no pitch
                        string, e, how = 6 - n.string, n.effect, ""
                        if e.grace and not e.grace.isDead and 0 <= e.grace.fret <= MAX_FRET and e.grace.fret != n.value:
                            notes.append({"beat": at - 0.1, "string": string, "fret": e.grace.fret})
                            how = {"hammer": "h", "slide": "s"}.get(e.grace.transition.name, "")
                        if e.bend and e.bend.points:
                            how = _bend([p.value / 2 for p in e.bend.points]) or how
                        if isinstance(e.harmonic, guitarpro.NaturalHarmonic) and n.value in HARMONICS:
                            how = "n"
                        slides = {s.name for s in e.slides}
                        if not how and slides & {"intoFromBelow", "intoFromAbove"}:
                            how = "s"
                        leaves = "h" if e.hammer else "s" if slides & {"shiftSlideTo", "legatoSlideTo"} else ""
                        notes.append({"beat": at, "string": string, "fret": n.value, "how": how, "leaves": leaves})
            now += measure.length / quarter
        tuning = tuple(s.value for s in sorted(t.strings, key=lambda s: -s.number))
        tracks.append(Track(t.name.strip() or f"Track {t.number}", tuning, _finish(notes)))
    return tracks


# --- Guitar Pro 7 and 8: XML in a zip file
VALUES = {"Whole": 4, "Half": 2, "Quarter": 1, "Eighth": 0.5, "16th": 0.25, "32nd": 0.125, "64th": 0.0625, "128th": 0.03125}


def _gpif(data: bytes) -> list[Track]:
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        inside = next((i for i in archive.infolist() if i.filename.endswith("score.gpif")), None)
        if inside is None:
            raise ValueError("that zip file is not a Guitar Pro tab")
        if inside.file_size > LARGEST * 5:
            raise ValueError("that file is too large to be a tab")
        text = archive.read(inside)
    if b"<!DOCTYPE" in text or b"<!ENTITY" in text:
        raise ValueError("that file could not be read as a tab")
    root = ElementTree.fromstring(text)

    def table(path):
        return {e.get("id"): e for e in root.findall(path)}

    def ids(element, tag):
        return (element.findtext(tag) or "").split()

    def properties(element):
        return {p.get("name"): p for p in element.findall("Properties/Property")}

    voices, beats, notes_, rhythms, bars = (table(p) for p in (
        "Voices/Voice", "Beats/Beat", "Notes/Note", "Rhythms/Rhythm", "Bars/Bar"))

    def length(beat) -> float:
        r = rhythms[beat.find("Rhythm").get("ref")]
        value = VALUES.get(r.findtext("NoteValue"), 1)
        dots = r.find("AugmentationDot")
        value *= 2 - 0.5 ** int(dots.get("count", 1)) if dots is not None else 1
        tuplet = r.find("PrimaryTuplet")
        return value * int(tuplet.get("den")) / int(tuplet.get("num")) if tuplet is not None else value

    masters = root.findall("MasterBars/MasterBar")
    shape, sizes = [], []
    for m in masters:
        r = m.find("Repeat")
        again = int(r.get("count", 2)) - 1 if r is not None and r.get("end") == "true" else 0
        shape.append((r is not None and r.get("start") == "true", again, {int(x) for x in ids(m, "AlternateEndings")}))
        top, _, below = (m.findtext("Time") or "4/4").partition("/")
        sizes.append(int(top) * 4 / int(below or 4))

    tracks, column = [], 0
    for t in root.findall("Tracks/Track"):
        staves = t.findall("Staves/Staff") or [t]
        for staff in staves:
            here, column = column, column + 1
            tuning = properties(staff).get("Tuning")
            pitches = tuple(int(x) for x in (tuning.findtext("Pitches") or "").split()) if tuning is not None else ()
            if len(pitches) != 6:
                continue
            found, now = [], 0.0
            for number in _order(shape):
                bar = bars.get((ids(masters[number], "Bars") + [None] * (here + 1))[here])
                for voice in (ids(bar, "Voices") if bar is not None else []):
                    at = now
                    for beat in (beats[b] for b in (ids(voices[voice], "Beats") if voice in voices else [])):
                        grace = beat.find("GraceNotes") is not None
                        for n in (notes_[i] for i in ids(beat, "Notes")):
                            note = _gpif_note(n, properties(n))
                            if note:
                                found.append({"beat": at - 0.1 * grace, **note})
                        at += 0 if grace else length(beat)
                now += sizes[number]
            tracks.append(Track((t.findtext("Name") or "Track").strip(), pitches, _finish(found)))
    return tracks


def _gpif_note(n, has) -> dict | None:
    tie = n.find("Tie")
    if tie is not None and tie.get("destination") == "true" or "Muted" in has or "String" not in has or "Fret" not in has:
        return None
    string, fret = int(has["String"].findtext("String")), int(has["Fret"].findtext("Fret"))
    if not (0 <= string < 6 and 0 <= fret <= MAX_FRET):
        return None
    how = ""
    if "Bended" in has:  # heights are percentages of a whole tone
        points = [float(has[k].findtext("Float") or 0) / 50 for k in ("BendOriginValue", "BendMiddleValue", "BendDestinationValue") if k in has]
        how = _bend(points or [0])
    if "HarmonicType" in has and has["HarmonicType"].findtext("HType") == "Natural" and fret in HARMONICS:
        how = "n"
    slide = int(has["Slide"].findtext("Flags") or 0) if "Slide" in has else 0
    if not how and slide & 48:
        how = "s"
    return {"string": string, "fret": fret, "how": how, "leaves": "h" if "HopoOrigin" in has else "s" if slide & 3 else ""}


# --- text
LINE = re.compile(r"^\s*([A-Ga-g][#b]?)?\s*[|:]?(?=.*-)([-0-9hpbrsxXtv~/\\|()<>^*=. :]+)\s*$")
TOKEN = re.compile(r"\d+")


def read_text(text: str) -> Track:
    """Tab as text: six lines per block, high string on top."""
    notes, block, at = [], [], 0.0
    for raw in [*text.replace("\t", " ").splitlines(), ""]:
        found = LINE.match(raw)
        if found and found[2].count("-") >= 3:
            block.append(found[2])
            if len(block) == 6:
                notes += _block(block, at)
                at += max(len(x) for x in block)
                block = []
        elif block and raw.strip():
            continue  # a remark between the lines
        else:
            block = []
    return Track("Text tab", STANDARD_TUNING, _finish(notes), timed=False)


def _numbers(digits: str) -> list[int]:
    """12 is one fret, 57 can only be two."""
    return [int(digits)] if int(digits) <= MAX_FRET and len(digits) <= 2 else [int(d) for d in digits]


def _block(lines: list[str], at: float) -> list[dict]:
    notes = []
    for row, text in enumerate(lines):
        last, before = 0, None
        for m in TOKEN.finditer(text):
            between, last = text[last:m.start()], m.end()
            if before and between in ("b", "^", "b(", "^("):  # 7b9
                before["how"] = f"b{min(max(int(m[0]) - before['fret'], 1), 3)}"
                continue
            if before and between in ("r", ")r", "r(", ")r(") and before["how"][:1] == "b":  # 7b9r7
                before["how"] = "r" + before["how"][1]
                continue
            sign = re.search(r"([hps/\\])[-(<]*$", between)
            for k, fret in enumerate(_numbers(m[0])):
                before = {"beat": at + m.start() + k, "string": 5 - row, "fret": fret,
                          "how": {"h": "h", "p": "p"}.get(sign[1], "s") if sign and k == 0 else ""}
                notes.append(before)
            if between.endswith("<") and text[m.end():].startswith(">") and before["fret"] in HARMONICS:
                before["how"] = "n"  # <12>
            after = text[m.end():m.end() + 2]
            if after[:1] in ("b", "^"):  # 7b by itself is taken for a whole tone
                before["how"] = "r2" if after == "br" else "b2"
    return notes
