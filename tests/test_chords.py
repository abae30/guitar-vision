from guitarvision import chords, render
from guitarvision.render import Strike


def strum(step, shape):
    return Strike(step, 4, {i: int(f) for i, f in enumerate(shape) if f != "x"})


def shown(strikes):
    return ["".join(str(s.frets.get(i, "x")) for i in range(6)) for s in chords.fill(strikes)[0]]


def test_small_versions_become_the_usual_shapes():
    played = [strum(0, "x3201x"), strum(16, "xx0232"), strum(32, "3200xx"), strum(48, "x0222x"), strum(64, "xx3211"), strum(80, "355433")]
    full, names = chords.fill(played)
    assert shown(played) == ["x32010", "xx0232", "320003", "x02220", "133211", "355433"]
    assert list(names.values()) == ["C", "D", "G", "A", "F", "G"] and list(names) == [0, 16, 32, 48, 64, 80]
    assert played[0].frets == {1: 3, 2: 2, 3: 0, 4: 1}  # what was played is untouched


def test_partial_strums_follow_the_chord_around_them():
    assert shown([strum(0, "x3201x"), strum(4, "x3xxxx"), strum(8, "x3201x")]) == ["x32010"] * 3


def test_power_chords_riffs_and_unknown_shapes_stay_as_played():
    power = [strum(0, "577xxx"), strum(4, "577xxx")]
    picked = [strum(0, "x3xxxx"), strum(2, "xx2xxx"), strum(4, "xxx0xx"), strum(6, "xxxx1x")]
    odd = [strum(0, "57964x")]
    for strikes in (power, picked, odd):
        assert chords.fill(strikes) == (strikes, {})


def test_barre_chords_are_named_by_their_root():
    names = [chords.fill([strum(0, s)])[1][0] for s in ("x7978x", "x5756x", "x3534x", "577655", "355333")]
    assert names == ["Em7", "Dm7", "Cm7", "A", "Gm"]


def test_names_sit_above_their_strums():
    strikes = [strum(0, "x32010"), strum(16, "xx0232")]
    lines = render.ascii_tab(strikes, {0: "C", 16: "D"}).splitlines()
    assert lines[0].index("C") == lines[1].index("1") == lines[3].index("1") and lines[0].index("D") == lines[1].rindex("1")


def test_no_strikes():
    assert chords.fill([]) == ([], {})


# Every usual kind of chord, in semitones above the root.
KINDS = {
    "": "0 4 7", "m": "0 3 7", "dim": "0 3 6", "aug": "0 4 8", "sus4": "0 5 7", "sus2": "0 2 7",
    "6": "0 4 7 9", "m6": "0 3 7 9", "6/9": "0 2 4 7 9", "m6/9": "0 2 3 7 9", "add9": "0 2 4 7", "m(add9)": "0 2 3 7", "add11": "0 4 5 7",
    "7": "0 4 7 10", "m7": "0 3 7 10", "maj7": "0 4 7 11", "m(maj7)": "0 3 7 11", "m7b5": "0 3 6 10", "dim7": "0 3 6 9",
    "7sus4": "0 5 7 10", "9sus4": "0 2 5 7 10", "13sus4": "0 2 5 7 9 10", "7b5": "0 4 6 10", "7#5": "0 4 8 10", "maj7#5": "0 4 8 11", "maj7b5": "0 4 6 11",
    "9": "0 2 4 7 10", "m9": "0 2 3 7 10", "maj9": "0 2 4 7 11", "m(maj9)": "0 2 3 7 11",
    "11": "0 2 4 5 7 10", "m11": "0 2 3 5 7 10", "13": "0 2 4 7 9 10", "m13": "0 2 3 7 9 10", "maj13": "0 2 4 7 9 11",
    "7b9": "0 1 4 7 10", "7#9": "0 3 4 7 10", "7#11": "0 4 6 7 10", "7b13": "0 4 7 8 10", "9#11": "0 2 4 6 7 10", "maj7#11": "0 4 6 7 11",
    "7(b9,#9)": "0 1 3 4 7 10", "7(#5,#9)": "0 3 4 8 10", "7(#5,b9)": "0 1 4 8 10", "7(b5,b9)": "0 1 4 6 10", "13b9": "0 1 4 7 9 10",
}


def notes(steps, root):
    return frozenset((root + int(s)) % 12 for s in steps.split())


def test_every_usual_chord_has_its_name_on_every_root():
    wrong = [(chords.NAMES[root] + kind, got) for kind, steps in KINDS.items() for root in range(12)
             if (got := chords._called(notes(steps, root), root)) != chords.NAMES[root] + kind]
    assert not wrong


def test_chords_without_their_fifth_keep_their_name():
    for kind in ("7", "m7", "maj7", "9", "m9", "maj9", "13", "7#9", "7b9"):
        steps = " ".join(s for s in KINDS[kind].split() if s != "7")
        assert chords._called(notes(steps, 0), 0) == "C" + kind


def test_guitar_shapes():
    shapes = {"x3234x": "C7#9", "x7678x": "E7#9", "076780": "E7#9", "x32333": "C9", "3x344x": "G7#5", "x3233x": "C9", "x5454x": "D7b9", "xx0232": "D",
              "x32010": "C", "032010": "C/E", "3x0232": "D/G", "x02210": "Am", "xx2210": "Am/E" , "332010": "C/G", "x20202": "Bm7", "2x0232": "D/F#",
              "x3545x": "Cmaj7", "8x998x": "Cmaj7", "7x789x": "B13", "x2323x": "Bm7b5", "xx1212": "Ebdim7", "x02013": "Am7"}
    named = {s: chords.name({i: int(f) for i, f in enumerate(s) if f != "x"}) for s in shapes}
    assert named == shapes


def test_almost_any_notes_have_a_name():
    from itertools import combinations
    for size in (3, 4, 5, 6):
        for others in combinations(range(1, 12), size - 1):
            steps = [0, *others]
            called = chords._called(frozenset(steps), 0)
            packed = any(all((s + k) % 12 in steps for k in range(size)) for s in range(12))  # neighbours only
            assert called or packed or size > 4, steps


def frets(*shapes):
    return [{i: int(f) for i, f in enumerate(s) if f != "x"} for s in shapes]


def test_a_chord_of_the_same_notes_elsewhere_is_a_new_chord():
    assert chords.names(frets("x32000", "x320xx", "022000")) == ["Cmaj7", "", "Em"]


def test_chords_picked_string_by_string():
    assert chords.names(frets("x3xxxx", "xx2xxx", "xxx3xx", "xxxx4x"))[0] == "C7#9"
    assert not any(chords.names(frets("5xxxxx", "8xxxxx", "x5xxxx", "x7xxxx", "xx5xxx", "xx7xxx")))


def test_a_chord_without_its_bass_note_is_no_new_chord():
    assert chords.names(frets("x32313", "xx898x", "x32313")) == ["C7", "", ""]
