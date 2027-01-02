"""Chord names, and notes arranged into columns and bars."""

import pytest

from guitarvision import chords, score
from guitarvision.render import Strike
from guitarvision.theory import STANDARD_TUNING


def shape(text):
    return {i: int(f) for i, f in enumerate(text) if f != "x"}


@pytest.mark.parametrize("frets, name", [
    ("x32010", "C"), ("320003", "G"), ("022000", "Em"), ("x02210", "Am"), ("133211", "F"), ("x13331", "Bb"),
    ("577xxx", "A5"), ("x799xx", "E5"), ("xx0212", "D7"), ("xx0222", "Dmaj7"), ("xx0233", "Dsus4"), ("x02200", "Asus2"),
    ("x32033", "Cadd9"), ("200232", "D/F#"), ("x20003", "G/B"), ("x7978x", "Em7"),
    ("x5x5xx", ""), ("x3xxxx", ""), ("55xxxx", ""), ("0123xx", ""),
])
def test_chords_are_named_from_their_notes(frets, name):
    assert chords.name(shape(frets)) == name


def test_a_name_is_written_only_where_the_chord_changes():
    played = [shape(s) for s in ("x32010", "xx201x", "x32010", "320003", "3xxxxx", "x32010")]
    assert chords.names(played) == ["C", "", "", "G", "", "C"]


def test_a_first_strum_that_missed_strings_gets_the_whole_name():
    assert chords.names([shape(s) for s in ("xx02xx", "xxx2xx", "xx0232")]) == ["D", "", ""]
    assert chords.names([shape(s) for s in ("577xxx", "355xxx", "577655")]) == ["A5", "G5", "A"]


def test_picked_chords_need_a_known_shape():
    assert chords.names([shape(s) for s in ("x3xxxx", "xx2xxx", "xxx0xx", "xxxx1x")]) == ["C", "", "", ""]
    assert not any(chords.names([shape(s) for s in ("xx7xxx", "xx9xxx", "xxx7xx", "xxx9xx", "xxxx8x")]))


def note(time, string, fret, how="", length=0.4):
    return time, time + length, {"string": string, "fret": fret, "how": how, "midi": STANDARD_TUNING[string] + fret}


def test_slides_know_where_they_start():
    columns = score.free([note(0, 3, 5), note(0.5, 3, 7, "s"), note(4, 2, 9, "s"), note(9, 2, 7, "s")])["columns"]
    assert [c["notes"][0].get("from") for c in columns] == [None, 5, None, None]


def test_every_bar_is_full_and_held_notes_are_tied():
    strikes = [Strike(2, 4, {0: 3}), Strike(14, 6, {1: 2}), Strike(30, 1, {2: 0})]
    found = score.bars(strikes, 100)["bars"]
    assert [sum(p["length"] for p in bar) for bar in found] == [16, 16]
    assert all(a["step"] + a["length"] == b["step"] for bar in found for a, b in zip(bar, bar[1:]))
    held = found[1][0]
    assert held["tied"] and held["step"] == 0 and held["notes"] == [{"string": 1, "fret": 2}]
    assert sum("time" in p for bar in found for p in bar) == 3  # each strike is written once


def test_nothing_played():
    assert score.free([]) == {"columns": []}
    assert score.bars([], 100)["bars"] == []


def test_the_line_knows_where_it_is_across_a_pause():
    grid = {"tempo": 60, "starts": [{"at": 0.0, "step": 0}, {"at": 5.0, "step": 32, "early": 0.0}]}
    assert score.beat_times(grid) == [[0.0, 0], [5.0, 20.0], [5.0, 32]]


def test_a_fast_run_on_one_string_is_not_a_chord():
    run = [{"time": 1 + 0.097 * i, "string": 4, "fret": fret, "midi": 59 + fret} for i, fret in enumerate([12, 0, 10, 0, 9, 0])]
    drawn = score.free(score.timed(run))["columns"]
    assert [n["fret"] for c in drawn for n in c["notes"]] == [12, 0, 10, 0, 9, 0]
