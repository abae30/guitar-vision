from types import SimpleNamespace

import numpy as np
import pytest

from guitarvision import audio, fretboard, render, tabfile, techniques
from guitarvision.audio import Note
from guitarvision.library import merge
from guitarvision.theory import Position


def line(*points, seconds=2.0):
    """A pitch line through (time, pitch) points."""
    times = np.arange(int(seconds / audio.PITCH_STEP)) * audio.PITCH_STEP
    return np.interp(times, *zip(*points))


def hand(*points, seconds=2.0):
    """Frames with the fingers over the given (time, fret) points."""
    times = np.arange(int(seconds * 30)) / 30
    return [SimpleNamespace(time=t, fingers=np.array([[x, 0.0]] * 4))
            for t, x in zip(times, np.interp(times, *zip(*[(t, fretboard.fret_x(f)) for t, f in points])))]


STILL = hand((0, 8), (2, 8))


def test_bend_is_one_note():
    # D bent a whole tone and let down again, which is heard as two Ds.
    pitch = line((0, 62), (0.5, 62), (0.65, 64), (1.0, 64), (1.1, 62), (2, 62))
    notes = techniques.bends([Note(0.3, 0.3, 62), Note(1.1, 0.5, 62)], pitch, STILL)
    assert [(n.midi, n.bend) for n in notes] == [(62, "r2")]
    assert notes[0].onset == 0.3 and notes[0].onset + notes[0].duration == pytest.approx(1.6)


def test_unheard_end_of_a_slide_is_added():
    pitch = line((0, 62), (0.5, 62), (0.6, 64), (1.0, 64), (1.1, 62), (2, 62))
    frames = hand((0, 7), (0.5, 7), (0.6, 9), (1.0, 9), (1.1, 7), (2, 7))
    notes = techniques.bends([Note(0.3, 0.3, 62), Note(1.08, 0.5, 62)], pitch, frames)
    assert [(n.midi, n.bend) for n in notes] == [(62, ""), (64, ""), (62, "")]
    choices = [SimpleNamespace(position=Position(3, f)) for f in (7, 9, 7)]
    assert techniques.marks(notes, choices, pitch, frames) == ["", "s", "s"]


def test_quarter_bend_that_sinks_back_is_named_by_its_fret():
    pitch = line((0, 63.5), (0.45, 63.5), (0.55, 62), (2, 62))
    notes = techniques.bends([Note(0.3, 0.2, 63), Note(0.5, 0.4, 62)], pitch, STILL)
    assert [(n.midi, n.bend) for n in notes] == [(62, "r1")]


def test_fretted_notes_are_not_bends():
    # Up a fret and back, each struck: the pitch moves, but to notes that were heard.
    pitch = line((0, 62), (0.5, 62), (0.54, 63), (1, 63), (1.04, 62), (2, 62))
    notes = [Note(0.2, 0.3, 62), Note(0.52, 0.5, 63), Note(1.02, 0.5, 62)]
    assert techniques.bends(notes, pitch, STILL) == notes
    vibrato = 62 + 0.4 * np.sin(np.arange(400) / 6)
    assert techniques.bends([Note(0.2, 1.5, 62)], vibrato, STILL)[0].bend == ""


@pytest.mark.parametrize("frames, slid", [(hand((0, 7), (0.45, 7), (0.6, 9), (2, 9)), True), (STILL, False)])
def test_slide_needs_the_hand_to_travel(frames, slid):
    pitch = line((0, 62), (0.45, 62), (0.55, 64), (2, 64))
    choices = [SimpleNamespace(position=Position(3, f)) for f in (7, 9)]
    notes = [Note(0.1, 0.4, 62), Note(0.5, 0.5, 64)]
    assert techniques.marks(notes, choices, pitch, frames) == ["", "s" if slid else ""]


def test_silence_has_no_pitch():
    assert np.isnan(audio.contour(np.zeros(16000))).all()


STRIKES = [render.Strike(0, 4, {3: 7}), render.Strike(4, 4, {3: 9}, {3: "h"}), render.Strike(8, 4, {3: 7}, {3: "p"}),
           render.Strike(12, 4, {3: 5}, {3: "s"}), render.Strike(16, 4, {3: 7}, {3: "b2"}), render.Strike(20, 4, {3: 7}, {3: "r1"})]


def test_techniques_in_text():
    row = next(x for x in render.ascii_tab(STRIKES).splitlines() if x.startswith("G"))
    assert [x for x in row[1:].replace("|", "-").split("-") if x] == ["7", "h9", "p7", "\\5", "7b9", "7b8r7"]


def test_techniques_in_guitar_pro(tmp_path):
    import guitarpro
    render.write_guitar_pro(tmp_path / "a.gp5", STRIKES, 90, "a")
    song = guitarpro.parse(str(tmp_path / "a.gp5"))
    effects = [n.effect for m in song.tracks[0].measures for b in m.voices[0].beats for n in b.notes]
    assert [e.hammer for e in effects] == [True, True, False, False, False, False]
    assert [s.name for s in effects[2].slides] == ["shiftSlideTo"]
    assert [max(p.value for p in e.bend.points) if e.bend else 0 for e in effects] == [0, 0, 0, 0, 4, 2]
    assert effects[5].bend.points[-1].value == 0


def test_corrections_keep_their_technique():
    heard = [{"time": 1.0, "string": 3, "fret": 9, "midi": 64, "how": "s"}]
    old = {"time": 1.0, "string": 3, "fret": 9, "midi": 64}  # checked before techniques were known
    def how(label):
        return [n["how"] for n in merge(heard, {"notes": [label], "removed": [], "reviewed_until": 0.0})]
    assert how(old) == ["s"] and how({**old, "how": ""}) == [""] and how({**old, "how": "h"}) == ["h"]


def test_slow_bend_with_a_note_heard_at_the_top():
    notes = [Note(0.2, 0.35, 62), Note(0.55, 0.45, 64), Note(1.1, 0.5, 62)]
    smooth = line((0, 62), (0.4, 62), (0.65, 64), (1.0, 64), (1.25, 62), (2, 62))
    assert [(n.midi, n.bend) for n in techniques.bends(notes, smooth, STILL)] == [(62, "r2")]
    # The same notes with a quick step up are fretted, and with a moving hand they are a slide.
    step = line((0, 62), (0.53, 62), (0.57, 64), (1.08, 64), (1.12, 62), (2, 62))
    assert techniques.bends(notes, step, STILL) == notes
    assert "" == techniques.bends(notes, smooth, hand((0, 7), (0.4, 7), (0.6, 9), (2, 9)))[0].bend


def test_faint_note_counts_only_if_it_is_bent():
    faint = [Note(0.3, 0.1, 62, attack=0.2)]
    bent = line((0, 62), (0.34, 62), (0.5, 64), (2, 64))
    assert [(n.midi, n.bend) for n in techniques.bends([], bent, STILL, faint)] == [(62, "b2")]
    assert techniques.bends([], line((0, 62), (2, 62)), STILL, faint) == []
    ringing = [Note(0.1, 1.0, 62)]
    assert len(techniques.bends(ringing, bent, STILL, faint)) == 1


def test_dying_note_that_drifts_sharp_is_not_bent():
    assert techniques.bends([Note(0.1, 1.8, 62)], line((0, 62), (0.8, 62), (1.7, 63), (2, 63)), STILL)[0].bend == ""


def test_a_string_picked_again_is_not_a_bend_coming_down():
    pitch = line((0, 62), (0.5, 62), (0.65, 64), (1.0, 64), (1.1, 62), (2, 62))
    notes, pick = [Note(0.3, 0.3, 62), Note(1.1, 0.5, 62)], np.zeros(200)
    assert [n.bend for n in techniques.bends(notes, pitch, STILL, pick=pick)] == ["r2"]
    pick[107] = 9
    assert [(n.onset, n.bend) for n in techniques.bends(notes, pitch, STILL, pick=pick)] == [(0.3, "b2"), (1.1, "")]


def test_harmonics_are_written_and_read_back(tmp_path):
    strikes = [render.Strike(4 * i, 4, {i: 12}, {i: "n"} if i < 2 else {}) for i in range(4)]
    text = render.ascii_tab(strikes)
    assert text.count("<12>") == 2
    assert [n["how"] for n in tabfile.read(text.encode(), "x.txt")[0].notes] == ["n", "n", "", ""]
    render.write_guitar_pro(tmp_path / "x.gp5", strikes, 100, "x")
    assert [n["how"] for n in tabfile.read((tmp_path / "x.gp5").read_bytes(), "x.gp5")[0].notes] == ["n", "n", "", ""]
    assert techniques.kind("n") == 0  # learned from like any picked note
