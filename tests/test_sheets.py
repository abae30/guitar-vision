"""Saved tabs: what a live recording keeps, and second looks at it."""

import json

import pytest

from guitarvision import score, sheets
from guitarvision.library import Library
from guitarvision.theory import STANDARD_TUNING


def note(time, string, fret, how=""):
    return {"time": time, "duration": 0.4, "string": string, "fret": fret, "how": how, "midi": STANDARD_TUNING[string] + fret, "confidence": 0.9}


OLD = [note(1.0, 4, 5), note(2.0, 3, 7), note(3.0, 2, 5)]
NEW = [note(1.01, 4, 5), note(2.0, 4, 3), note(2.5, 1, 0)]  # the second is the same pitch elsewhere


@pytest.fixture
def library(tmp_path):
    lib = Library(tmp_path)
    (lib.recordings / "a.mov").write_bytes(b"video")
    sheets.save(lib, "a", OLD, 4.0, None)
    return lib


def frets(library, **options):
    drawn = sheets.view(library, "a", **options)["score"]
    pieces = drawn.get("columns") or [p for bar in drawn["bars"] for p in bar if "time" in p]
    return [(n["string"], n["fret"], n.get("mark", "")) for p in pieces for n in p["notes"]]


def offer(library, notes):
    library.prediction("a").write_text(json.dumps(notes))
    sheets.propose(library, "a")


def test_an_analysis_does_not_change_a_saved_tab(library):
    library.prediction("a").write_text(json.dumps(NEW))
    assert frets(library) == [(4, 5, ""), (3, 7, ""), (2, 5, "")]


def test_a_second_look_is_offered_kept_and_undone(library):
    offer(library, NEW)
    assert sheets.view(library, "a")["changes"] == {"added": 1, "moved": 1, "gone": 1}
    assert frets(library) == [(4, 5, ""), (3, 7, ""), (2, 5, "")]
    assert frets(library, proposal=True) == [(4, 5, ""), (4, 3, "moved"), (1, 0, "added"), (2, 5, "gone")]
    sheets.keep(library, "a")
    assert frets(library) == [(4, 5, ""), (4, 3, ""), (1, 0, "")] and sheets.view(library, "a")["changes"] is None
    sheets.go_back(library, "a")
    assert frets(library) == [(4, 5, ""), (3, 7, ""), (2, 5, "")]
    sheets.go_back(library, "a")
    assert len(frets(library)) == 3 and frets(library)[1] == (4, 3, "")


def test_a_second_look_can_be_dropped(library):
    offer(library, NEW)
    sheets.drop(library, "a")
    assert sheets.view(library, "a")["changes"] is None
    with pytest.raises(ValueError):
        sheets.keep(library, "a")


def test_corrections_come_first(library):
    library.save_labels("a", {"revision": 0, "reviewed_until": 2.2, "removed": [],
                              "notes": [note(1.0, 4, 5), {**note(2.0, 2, 12), "origin": {"time": 2.0, "midi": 62}}]})
    assert frets(library)[1] == (2, 12, "")
    offer(library, NEW)
    assert (2, 12, "") in frets(library, proposal=True)


def test_rename_and_remove_take_the_tab_along(library):
    offer(library, NEW)
    library.rename("a", "Riff")
    assert sheets.names(library) == ["Riff"] and sheets.view(library, "Riff")["changes"]
    target = library.remove("Riff")
    assert not list(library.sheets.iterdir()) and {"Riff.mov", "Riff.sheet.json"} <= {p.name for p in target.iterdir()}


def test_names_do_not_clash_with_waiting_tabs(library):
    sheets.save(library, "b", OLD, 4.0, None)  # its video is still being finished
    assert library.free_name("b.mov") == "b-2" and "b" in sheets.names(library)
    for bad in ("b", "B", "a.previous"):
        with pytest.raises(ValueError):
            library.rename("a", bad)


GRID = {"tempo": 120, "starts": [{"at": 2.0, "step": 0}, {"at": 10.0, "step": 64}]}


def test_playing_to_a_beat_lands_on_it():
    late = 0.05  # behind the beat throughout
    notes = [note(2 + k * 0.25 + late, 3, 5) for k in range(20)] + [note(10 + k * 0.5 + late, 3, 7) for k in range(4)]
    strikes = score.on_beat(score.timed([note(0.7, 0, 0)] + notes), GRID)  # one note during the count-in
    assert [s.step for s in strikes] == [2 * k for k in range(20)] + [64 + 4 * k for k in range(4)]


def test_what_was_written_stays_when_more_is_played():
    notes = score.timed([note(2 + k * 0.187 + 0.03 * (k % 3), k % 6, 5) for k in range(60)])
    whole = [s.step for s in score.on_beat(notes, GRID)]
    for k in range(1, 60):
        assert [s.step for s in score.on_beat(notes[:k], GRID)] == whole[:k]
