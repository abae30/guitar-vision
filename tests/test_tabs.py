import base64
import io
import json
import zipfile

import numpy as np
import pytest

from guitarvision import align, audio, model, render, tabfile, techniques
from guitarvision.audio import Note
from guitarvision.library import Library
from guitarvision.theory import Position


def written(track):
    return [(n["string"], n["fret"], n["how"]) for n in track.notes]


# --- reading tabs

def test_text_tab_with_every_sign():
    track = tabfile.read(b"""Intro
e|-----------------|-0-|
B|-----5h8p5-------|-1-|
G|-7b9-------7/9---|-0-|
D|-----------7\\5---|-2-|
A|-12-----7b9r7----|-3-|
E|-----------------|-x-|
""")[0]
    assert not track.timed
    assert sorted(written(track)[:-5]) == sorted([(3, 7, "b2"), (1, 12, ""), (4, 5, ""), (4, 8, "h"), (4, 5, "p"), (1, 7, "r2"),
                                                  (3, 7, ""), (3, 9, "s"), (2, 7, ""), (2, 5, "s")])
    assert written(track)[-5:] == [(1, 3, ""), (2, 2, ""), (3, 0, ""), (4, 1, ""), (5, 0, "")]
    assert len({n["beat"] for n in track.notes[-5:]}) == 1


def test_our_own_guitar_pro_file_reads_back(tmp_path):
    strikes = [render.Strike(0, 4, {3: 7}), render.Strike(4, 4, {3: 9}, {3: "h"}), render.Strike(8, 4, {3: 7}, {3: "p"}),
               render.Strike(12, 4, {3: 5}, {3: "s"}), render.Strike(16, 4, {3: 7, 4: 8}, {3: "b2"}), render.Strike(20, 12, {5: 7}, {5: "r1"})]
    render.write_guitar_pro(tmp_path / "a.gp5", strikes, 90, "a")
    track = tabfile.read((tmp_path / "a.gp5").read_bytes())[0]
    assert written(track) == [(3, 7, ""), (3, 9, "h"), (3, 7, "p"), (3, 5, "s"), (3, 7, "b2"), (4, 8, ""), (5, 7, "r1")]
    assert [n["beat"] for n in track.notes] == [0, 1, 2, 3, 4, 4, 5]


def test_repeats_and_endings_are_written_out():
    # |: A  B(1st) :|  C(2nd)  D
    assert tabfile._order([(True, 0, set()), (False, 1, {1}), (False, 0, {2}), (False, 0, set())]) == [0, 1, 0, 2, 3]
    assert tabfile._order([(False, 2, set()), (False, 0, set())]) == [0, 0, 0, 1]


GPIF = """<GPIF><MasterBars><MasterBar><Time>4/4</Time><Bars>0</Bars></MasterBar></MasterBars>
<Tracks><Track id="0"><Name>Lead</Name><Staves><Staff><Properties><Property name="Tuning"><Pitches>40 45 50 55 59 64</Pitches></Property></Properties></Staff></Staves></Track></Tracks>
<Bars><Bar id="0"><Voices>0 -1 -1 -1</Voices></Bar></Bars><Voices><Voice id="0"><Beats>0 1 1 2</Beats></Voice></Voices>
<Beats><Beat id="0"><Rhythm ref="0"/><Notes>0</Notes></Beat><Beat id="1"><Rhythm ref="1"/><Notes>1</Notes></Beat><Beat id="2"><Rhythm ref="0"/><Notes>2</Notes></Beat></Beats>
<Notes><Note id="0"><Properties><Property name="String"><String>3</String></Property><Property name="Fret"><Fret>7</Fret></Property><Property name="HopoOrigin"><Enable/></Property></Properties></Note>
<Note id="1"><Properties><Property name="String"><String>3</String></Property><Property name="Fret"><Fret>5</Fret></Property></Properties></Note>
<Note id="2"><Properties><Property name="String"><String>4</String></Property><Property name="Fret"><Fret>8</Fret></Property><Property name="Bended"><Enable/></Property><Property name="BendOriginValue"><Float>0</Float></Property><Property name="BendDestinationValue"><Float>100</Float></Property></Properties></Note></Notes>
<Rhythms><Rhythm id="0"><NoteValue>Quarter</NoteValue></Rhythm><Rhythm id="1"><NoteValue>Eighth</NoteValue></Rhythm></Rhythms></GPIF>"""


def zipped(text):
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as archive:
        archive.writestr("Content/score.gpif", text)
    return out.getvalue()


def test_newer_guitar_pro_file():
    track = tabfile.read(zipped(GPIF))[0]
    assert track.name == "Lead" and not track.warning
    assert [(n["beat"], n["string"], n["fret"], n["how"]) for n in track.notes] == [(0, 3, 7, ""), (1, 3, 5, "p"), (1.5, 3, 5, ""), (2, 4, 8, "b2")]


@pytest.mark.parametrize("data", [b"", b"just some words", b"BCFZ1234", b"PK\x03\x04broken", zipped("<!DOCTYPE x><GPIF/>")])
def test_other_files_are_refused(data):
    with pytest.raises(ValueError):
        tabfile.read(data)


# --- lining up

def song(count=60, seed=0):
    rng = np.random.default_rng(seed)
    return [{"beat": i / 2, "string": int(rng.integers(1, 6)), "fret": int(rng.integers(1, 12)), "how": ""} for i in range(count)]


def midi(n):
    return Position(n["string"], n["fret"]).midi()


def play(tab, start=1.0, beat=0.6):
    return [Note(start + (n["beat"] - tab[0]["beat"]) * beat, 0.25, midi(n)) for n in tab]


QUIET, SILENT = np.zeros((0, 6)), np.full(20000, np.nan)


def test_a_part_of_the_tab_is_found_and_timed():
    tab = song(80)
    r = align.align(tab, play(tab[30:60]), QUIET, SILENT)
    assert len(r.agreed) == 30 and not r.questions and not r.extra
    assert [(a["string"], a["fret"]) for a in r.agreed] == [(n["string"], n["fret"]) for n in tab[30:60]]
    assert r.agreed[0]["time"] == 1.0


def test_differences_become_questions():
    tab = song()
    heard = play(tab)
    dropped, wrong = heard.pop(40), heard[20]
    heard[20] = Note(wrong.onset, 0.25, wrong.midi + 1)
    heard.append(Note(heard[10].onset + 0.15, 0.1, 80))
    r = align.align(tab, heard, QUIET, SILENT)
    assert len(r.agreed) == 58
    assert sorted(q["why"] for q in r.questions) == ["differs", "unheard"]
    unheard, differs = (next(q for q in r.questions if q["why"] == w) for w in ("unheard", "differs"))
    assert abs(unheard["time"] - dropped.onset) < 0.05 and midi(differs) == wrong.midi + 1 and midi(differs["tab"]) == wrong.midi
    assert [n.midi for n in r.extra] == [80]


def test_faint_sound_is_enough_where_the_tab_has_a_note():
    tab, heard = song(), play(song())
    gone = heard.pop(25)
    r = align.align(tab, heard, np.array([[gone.onset + 0.02, 0.2, gone.midi, 0.08, 0.1, 0.3]]), SILENT)
    assert len(r.agreed) == 60 and not r.questions


def test_hand_far_away_is_asked_about():
    from test_techniques import hand
    tab = song()
    tab[5]["fret"] = 1
    r = align.align(tab, play(tab), QUIET, SILENT, hand((0, 11), (40, 11), seconds=40))
    assert any(q["why"] == "place" and q["fret"] == 1 for q in r.questions)


def test_another_song_is_refused():
    assert align.align(song(seed=1), play(song(seed=2)), QUIET, SILENT) is None


# --- filling in the workshop

@pytest.fixture
def clip(tmp_path, monkeypatch):
    lib, tab = Library(tmp_path), song()
    (lib.recordings / "a.mov").write_bytes(b"a video")
    heard = play(tab)
    lost = heard.pop(40)
    heard.append(Note(heard[10].onset + 0.15, 0.1, 80))
    heard.sort(key=lambda n: n.onset)
    sound = {"notes": QUIET, "pitch": SILENT, "peaks": np.zeros(4000)}
    monkeypatch.setattr(lib, "evidence", lambda name: (sound, [], 0))
    monkeypatch.setattr(lib, "heard", lambda name: heard)
    lib.prediction("a").write_text(json.dumps([{"time": round(n.onset, 3), "midi": n.midi, "string": 5, "fret": max(n.midi - 64, 0), "how": ""} for n in heard]))
    signs = {"h": "h", "": "-"}
    text = "\n".join("eBGDAE"[5 - s] + "|" + "".join((signs[""] + (str(n["fret"]) if n["string"] == s else "").ljust(2, "-")) for n in tab) + "|" for s in range(5, -1, -1))
    return lib, tab, text.encode(), lost


def test_a_tab_fills_in_the_workshop_and_can_be_taken_out(clip):
    lib, tab, text, lost = clip
    mine = {"time": 1.0, "string": 0, "fret": 24, "how": ""}  # already checked by hand, so it stays
    first = tab[0]
    mine = {"time": 1.0, **next({"string": s, "fret": midi(first) - Position(s, 0).midi()} for s in range(6)
                                if s != first["string"] and 0 <= midi(first) - Position(s, 0).midi() <= 24), "how": ""}
    lib.save_labels("a", {"revision": 0, "reviewed_until": 1.2, "notes": [mine], "removed": []})
    reply = lib.fill("a", text)
    assert (reply["agreed"], reply["asked"]) == (58, 2)
    state = lib.state("a")
    assert sorted(n["why"] for n in state["notes"] if not n["checked"]) == ["extra", "unheard"]
    assert [(n["string"], n["fret"]) for n in state["notes"] if n["time"] == 1.0] == [(mine["string"], mine["fret"])]
    assert lib.fill("a", text)["agreed"] == 58 and len(lib.state("a")["notes"]) == len(state["notes"])  # twice changes nothing
    lib.unfill("a")
    labels = lib.read_labels("a")
    assert len(labels["notes"]) == 1 and labels["asked"] == [] and labels["reviewed_until"] == 1.2 and "own_until" not in labels


def test_open_questions_are_kept_but_not_learned_from(clip):
    lib, _, text, _ = clip
    lib.fill("a", text)
    labels = lib.read_labels("a")
    lib.save_labels("a", labels)
    assert [q["why"] for q in lib.read_labels("a")["asked"]] == [q["why"] for q in labels["asked"]]
    assert all("why" not in n for n in labels["notes"])
    with pytest.raises(ValueError):
        lib.save_labels("a", {**lib.read_labels("a"), "asked": [{"time": 1, "string": 1, "fret": 1, "why": "<b>"}]})


def test_a_tab_of_something_else_changes_nothing(clip):
    lib, *_ = clip
    other = "\n".join(f"{name}|" + "-3--5--7-" * 8 + "|" for name in "eBGDAE")
    with pytest.raises(ValueError, match="does not match"):
        lib.fill("a", other.encode())
    assert not lib.label_path("a").exists()


# --- learning techniques and missed notes

def moves(rng, legato=20, picked=40):
    """Pull-offs are quieter than picked notes."""
    rows = np.zeros((legato + picked, len(techniques.FEATURES)))
    rows[:, 0] = 1
    rows[:, techniques.FEATURES.index("louder")] = np.r_[rng.normal(-0.2, 0.1, legato), rng.normal(1.0, 0.2, picked)]
    possible = np.ones((len(rows), 4), dtype=bool)
    return rows, possible, np.arange(len(rows)) * 1.0, np.r_[np.ones(legato, int), np.zeros(picked, int)]


def test_pull_offs_are_learned_once_several_clips_have_them():
    rng = np.random.default_rng(0)
    from test_review import lesson
    examples = [lesson(n, rng, False) for n in "abc"]
    plain = model.train(examples)
    assert plain.technique is None and not plain.report["techniques"]["use"]
    for e in examples:
        e.moves, e.moves_possible, e.moves_times, e.moves_kind = moves(rng)
    trained = model.train(examples)
    r = trained.report["techniques"]
    assert r["use"] and r["joined"]["marked"] == 60 and r["joined"]["learned"] >= 55 and r["joined"]["learned_wrong"] <= 3


def test_everything_learned_survives_saving(tmp_path):
    before = model.Model(technique=model.RULES * 2, string_change=1.3, rescue={"mean": [0]})
    before.save(tmp_path / "model.json")
    after = model.Model.load(tmp_path / "model.json")
    assert np.array_equal(after.technique, before.technique) and after.string_change == 1.3 and after.search.string_change == 1.3 and after.rescue == {"mean": [0]}


def test_untrained_techniques_are_what_the_rules_say():
    from test_techniques import STILL, line
    from types import SimpleNamespace
    pitch = line((0, 62), (0.45, 62), (0.55, 64), (2, 64))
    notes = [Note(0.1, 0.4, 62), Note(0.5, 0.5, 64), Note(1.2, 0.5, 60, bend="b2")]
    choices = [SimpleNamespace(position=Position(3, f)) for f in (7, 9, 5)]
    sound = {"pick": np.zeros(200), "loudness": np.zeros(200)}
    assert techniques.marks(notes, choices, pitch, STILL, sound, model.RULES) == techniques.rules(notes, choices, pitch, STILL) == ["", "", "b2"]


def test_filling_in_over_the_web(clip):
    import threading
    from test_review import fetch, refused
    from guitarvision import app
    lib, _, text, _ = clip
    for path in (lib.proxy("a"), lib.neck("a")):
        path.write_text("{}")
    server = app.make_server(lib)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}/api"
    try:
        reply = json.loads(fetch(url + "/fill/a", json.dumps({"file": base64.b64encode(text).decode()}).encode())[1])
        assert reply["agreed"] == 59 and reply["tracks"] == ["Text tab"]
        refused(400, url + "/fill/a", b'{"file": "AAAA"}')
        refused(400, url + "/fill/a", json.dumps({"file": base64.b64encode(text).decode(), "track": 7}).encode())
        fetch(url + "/unfill/a", b"{}")
        assert lib.read_labels("a")["notes"] == []
    finally:
        server.shutdown()
        server.server_close()
