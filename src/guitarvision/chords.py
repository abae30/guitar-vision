"""Name chords, recognise common shapes, and fill in the strings that were not heard.

Filling is only for showing: it never touches what was detected or corrected.
"""

import re
from dataclasses import replace
from functools import lru_cache

from guitarvision.render import Strike
from guitarvision.theory import MAX_FRET, STANDARD_TUNING

NAMES = ("C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B")
# Low E to high e, commonest first: when several shapes fit, the first is taken.
OPEN = (
    ("C", "x32010"), ("D", "xx0232"), ("G", "320003"), ("G", "320033"), ("E", "022100"), ("A", "x02220"),
    ("Em", "022000"), ("Am", "x02210"), ("Dm", "xx0231"),
    ("G7", "320001"), ("C7", "x32310"), ("D7", "xx0212"), ("E7", "020100"), ("A7", "x02020"), ("B7", "x21202"),
    ("Cmaj7", "x32000"), ("Dmaj7", "xx0222"), ("Fmaj7", "xx3210"), ("Em7", "022030"), ("Am7", "x02010"), ("Dm7", "xx0211"),
    ("Dsus4", "xx0233"), ("Asus4", "x02230"), ("Esus4", "022200"), ("Dsus2", "xx0230"), ("Asus2", "x02200"),
    ("Cadd9", "x32033"),
)
# Shapes that move up the neck, as played with the barre at fret 1, and the string of the root.
BARRE = (
    ("", "133211", 0), ("m", "133111", 0), ("", "x13331", 1), ("m", "x13321", 1),
    ("7", "131211", 0), ("m7", "131111", 0), ("7", "x13131", 1), ("m7", "x13121", 1), ("maj7", "x13231", 1),
)


def _frets(shape: str, up: int = 0) -> dict[int, int]:
    return {string: int(fret) + up for string, fret in enumerate(shape) if fret != "x"}


SHAPES = [(name, _frets(shape)) for name, shape in OPEN] + [
    (NAMES[(STANDARD_TUNING[root] + 1 + up) % 12] + kind, _frets(shape, up))
    for up in range(MAX_FRET - 4) for kind, shape, root in BARRE
]


def _fitting(played: dict[int, int]) -> list[tuple[str, dict[int, int]]]:
    return [(name, shape) for name, shape in SHAPES if played.items() <= shape.items()]


def sections(strikes: list[Strike]) -> list[tuple[int, int, str, dict[int, int]]]:
    """Runs of strikes that belong to one known chord: (first, end, name, shape)."""
    found, start = [], 0
    while start < len(strikes):
        played, fitting, end = {}, [], start
        while end < len(strikes):
            strike = strikes[end].frets
            if any(played.get(s, f) != f for s, f in strike.items()):
                break
            more = _fitting({**played, **strike})
            if not more:
                break
            played, fitting, end = {**played, **strike}, more, end + 1
        run = strikes[start:end]
        strummed = sum(len(s.frets) >= 3 for s in run)
        kinds = {(STANDARD_TUNING[s] + f) % 12 for s, f in played.items()}
        # Two different notes are a power chord, and mostly single notes are a riff.
        if fitting and len(kinds) >= 3 and strummed * 2 >= len(run):
            found.append((start, end, *fitting[0]))
        start = max(end, start + 1)
    return found


def fill(strikes: list[Strike]) -> tuple[list[Strike], dict[int, str]]:
    """Every strum of a known chord with all its strings, and chord names by step."""
    full, names = list(strikes), {}
    for start, end, name, shape in sections(strikes):
        names[strikes[start].step] = name
        for i in range(start, end):
            full[i] = replace(strikes[i], frets=dict(shape))
    return full, names


TRIADS = ({0, 4, 7}, {0, 3, 7})
INVERTED = 2.5  # how much odder a name must be before one with another note in the bass is better
REACH = 4  # frets a hand spans
UNCLEAR = 7.0  # names odder than this say nothing


def _classes(frets: dict[int, int]) -> set[int]:
    return {(STANDARD_TUNING[s] + f) % 12 for s, f in frets.items()}


def _kind(steps: set[int]) -> tuple[float, str]:
    """What notes this many semitones above a root (0 among them) are called, and how odd that is."""
    left, odd, name, more = steps - {0}, 0.0, "", []

    def take(step: int) -> bool:
        found = step in left
        left.discard(step)
        return found

    major, seventh = take(4), take(10)
    big = not seventh and take(11)
    minor = not major and take(3)
    fifth = take(7)
    third = major or minor
    odd += 0.3 * (seventh or big) + 0.3 * (big and minor)
    if minor and not fifth and not big and 6 in left and 9 in left and not seventh:
        left -= {6, 9}
        name, fifth = "dim7", True
        seventh = True  # it has one, only a smaller one
        return odd + 0.3 + 1.5 * len(left), name + _added(left)
    sus = ""
    if not third:
        if take(5):
            sus = "sus4"
        elif take(2):
            sus = "sus2"
        odd += (2.9 if big else 0.4) if sus else 3.0
    low = high = False
    if not fifth:
        # With another fifth missing, this one is a changed fifth and not an added note.
        if minor or not third:
            low = take(6)
        else:
            high = take(8)
            low = not high and take(6)
        odd += (0.5 if minor or high else 1.0) if low or high else 0.4 if seventh or big else 2.0
    if minor and low and seventh:
        name = "m7b5"
    elif minor and low:
        name = "dim(maj7)" if big else "dim"
    elif high and not (seventh or big):
        name = "aug"
    else:
        name = "m" if minor else ""
        sixth = not (seventh or big) and take(9)
        ninth = 2 in left
        if seventh or big:
            top = "7"
            if take(9):
                top, _ = "13", take(2)
                eleventh = third and not major and take(5)
            elif minor and take(5):
                top, _ = "11", take(2)
            elif ninth and major and take(5):
                top, _ = "11", take(2)
            elif take(2):
                top = "9"
            odd += 0.3 * (top != "7")
            name += f"(maj{top})" if minor and big else f"maj{top}" if big else top
        elif sixth:
            odd += 0.8 + (0.5 if not fifth else 0)
            name += "6"
            if take(2):
                name += "/9"
        elif sus != "sus4" and take(2):
            odd += 0.5
            more.append("add9")
        name += sus
        if low:
            more.insert(0, "b5")
        if high:
            more.insert(0, "#5")
    # Whatever is left is a changed or an added note.
    odd += sum(1.0 if (seventh or big) and step in (1, 3, 6, 8) else 1.7 if step in (2, 5) else 2.4 for step in left)
    plain = not (seventh or big)
    for step, text in ((1, "b9"), (2, "9"), (3, "#9"), (5, "11"), (6, "#11"), (8, "b13"), (9, "13"), (10, "7"), (11, "maj7")):
        if step in left:
            more.append(("add" if plain or step in (2, 5, 9, 10, 11) else "") + text)
    if not third and not sus:
        more.append("no3")
    if len(more) == 1 and more[0][0] in "b#" and name[-1:].isdigit() or len(more) == 1 and more[0].startswith("add") and not name:
        return odd, name + more[0]
    return odd, name + (f"({','.join(more)})" if more else "")


def _added(left: set[int]) -> str:
    texts = [text for step, text in ((1, "addb9"), (2, "add9"), (5, "add11"), (7, "add5"), (8, "addb13"), (11, "addmaj7")) if step in left]
    return f"({','.join(texts)})" if texts else ""


@lru_cache(maxsize=None)
def _called(classes: frozenset[int], bass: int) -> str:
    """The least odd name for these notes."""
    options = []
    for root in classes:
        odd, kind = _kind({(c - root) % 12 for c in classes})
        options.append((odd + INVERTED * (root != bass), root != bass, root, NAMES[root] + kind + (f"/{NAMES[bass]}" if root != bass else "")))
    # A plain chord over a bass note of its own, like D/G.
    for root in classes - {bass}:
        if {(c - root) % 12 for c in classes - {bass}} in TRIADS:
            minor = (root + 3) % 12 in classes - {bass}
            options.append((INVERTED + 0.45, True, root, f"{NAMES[root]}{'m' if minor else ''}/{NAMES[bass]}"))
    odd, _, _, text = min(options)
    return text if odd <= UNCLEAR else ""


def name(frets: dict[int, int]) -> str:
    """What notes struck together are called. "" if they are only an interval, or a cluster that has no name."""
    if len(frets) < 2:
        return ""
    bass = min(STANDARD_TUNING[s] + f for s, f in frets.items()) % 12
    classes = _classes(frets)
    if len(classes) < 3:
        return f"{NAMES[bass]}5" if classes == {bass, (bass + 7) % 12} else ""
    return _called(frozenset(classes), bass)


def _picked(strikes: list[dict[int, int]]) -> dict[int, dict[int, int]]:
    """Chords picked one string at a time: {first strike: the strings held}."""
    found, start = {}, 0
    while start < len(strikes):
        held, end = {}, start
        while end < len(strikes) and len(strikes[end]) < 3 and all(held.get(s, f) == f for s, f in strikes[end].items()):
            more = {**held, **strikes[end]}
            pressed = [f for f in more.values() if f]
            if not _fitting(more) and pressed and max(pressed) - min(pressed) > REACH:
                break
            held, end = more, end + 1
        # A tune also goes from string to string, but it rarely stays on four of them without moving a finger.
        known = [shape for _, shape in _fitting(held)]
        if len(held) >= 4 and len(_classes(held)) >= 3 and (known or _common(name(held))):
            found[start] = known[0] if known else held
        start = max(end, start + 1)
    return found


def _common(called: str) -> bool:
    """Has a third and a seventh. The notes of a lick add up to a plainer chord by chance too easily."""
    return bool(re.search(r"7|9|11|13", called)) and not re.search(r"\(|/|sus|add", called)


def names(strikes: list[dict[int, int]]) -> list[str]:
    """The chord name to write above each strike: "" unless the chord changes there."""
    picked = _picked(strikes)
    marks: list[tuple[int, str, dict[int, int]]] = []  # (strike, name, strings held)
    clear = True  # nothing outside the last chord was played since
    for i, frets in enumerate(strikes):
        shape = picked.get(i, frets)
        known = _fitting(shape) if i in picked else []
        found = known[0][0] if known else name(shape)
        held = marks[-1][2] if marks else {}
        classes, before = _classes(shape), _classes(held)
        # Some strings of the chord being held are still that chord. The same notes in another place are not.
        moved = sum(held.get(s) != f for s, f in shape.items())
        # Nor is a chord without its bass note another one: the top of a C7 is an Edim.
        part = classes <= before and (moved < 2 or len(classes) < 3 or "/" in found or "dim" in found)
        if not found or marks and found == marks[-1][1] or part:
            clear = clear and classes <= before
            continue
        open_name = marks and (marks[-1][1] == found.split("/")[0] + "5" or "no3" in marks[-1][1])
        if marks and clear and open_name and before < classes:
            marks[-1] = marks[-1][0], found, shape  # the first strum only missed some strings
        else:
            marks.append((i, found, shape))
        clear = True
    result = [""] * len(strikes)
    for i, found, _ in marks:
        result[i] = found
    return result
