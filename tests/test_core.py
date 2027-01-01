import numpy as np

from guitarvision import audio, fusion, metronome, render, rhythm, theory
from guitarvision.evaluate import score
from guitarvision.theory import Position


def test_e4_has_every_position():
    found = theory.candidates(64)
    assert [(p.string, p.fret) for p in found] == [(0, 24), (1, 19), (2, 14), (3, 9), (4, 5), (5, 0)]
    assert all(p.midi() == 64 for p in found)


def test_out_of_range_pitch_has_no_candidates():
    assert theory.candidates(30) == []


def test_evidence_moves_the_whole_phrase_up_the_neck():
    pitches = [64, 65, 67]
    options = [theory.candidates(m) for m in pitches]
    times = [0.0, 0.5, 1.0]
    low = fusion.decode(times, options)
    assert all(c.position.fret <= 3 for c in low)

    # Video says the first note was at fret 9; the neighbours should follow it.
    seen = np.array([4.0 if p.fret == 9 else 0.0 for p in options[0]])
    high = fusion.decode(times, options, [seen, None, None])
    assert high[0].position == Position(3, 9)
    assert all(7 <= c.position.fret <= 12 for c in high)
    assert all(0 <= c.confidence <= 1 for c in high)


def test_open_string_does_not_move_the_hand():
    # A note high up, an open string, then a note that exists both high and low.
    last = [Position(2, 12), Position(1, 17), Position(3, 7), Position(0, 22)]  # all D4
    options = [[Position(1, 12)], [Position(5, 0)], last]
    result = fusion.decode([0.0, 0.3, 0.6], options)
    assert result[2].position == Position(2, 12)


def test_confidence_is_certain_with_one_candidate():
    result = fusion.decode([0.0], [[Position(0, 0)]])
    assert result[0].confidence == 1.0


def pluck(midi: int, seconds: float = 0.5, rate: int = 16000) -> np.ndarray:
    """A decaying tone with a few harmonics, roughly like a plucked string."""
    t = np.arange(int(seconds * rate)) / rate
    f = 440.0 * 2 ** ((midi - 69) / 12)
    wave = sum(np.sin(2 * np.pi * f * k * t) / k**1.5 for k in range(1, 6))
    attack = np.minimum(t / 0.005, 1.0)
    return (0.3 * wave * attack * np.exp(-4 * t)).astype(np.float32)


def test_detects_synthetic_notes():
    pitches = [40, 52, 57, 64, 64, 76]
    silence = np.zeros(3200, dtype=np.float32)
    signal = np.concatenate([x for m in pitches for x in (pluck(m), silence)])
    notes = audio.detect_notes(signal)
    assert [n.midi for n in notes] == pitches
    for i, note in enumerate(notes):
        assert abs(note.onset - i * 0.7) < 0.08


def test_detection_is_repeatable():
    signal = pluck(57)
    assert np.array_equal(audio.measure(signal)["notes"], audio.measure(signal)["notes"])


def test_hears_a_new_note_over_ringing_ones():
    # An arpeggio in which every note rings to the end.
    signal = np.zeros(3 * 16000, dtype=np.float32)
    pitches = [45, 52, 59, 61]
    for i, midi in enumerate(pitches):
        start = 8000 + i * 6000
        signal[start:] += pluck(midi, (len(signal) - start) / 16000)[: len(signal) - start]
    assert [n.midi for n in audio.detect_notes(signal)] == pitches


def test_notes_struck_together_get_their_own_strings():
    chord = [40, 47, 52, 56, 59, 64]  # open E major
    placed = fusion.decode([1.0] * 6, [theory.candidates(m) for m in chord])
    assert [(c.position.string, c.position.fret) for c in placed] == [(0, 0), (1, 2), (2, 2), (3, 1), (4, 0), (5, 0)]


def test_ringing_note_keeps_its_string():
    # A2 rings while E3 is played: alone, E3 may go anywhere; the ringing string is taken.
    options = [[Position(1, 7)], [Position(1, 9), Position(2, 4)]]
    seen = [None, np.array([0.5, 0.0])]
    assert fusion.decode([0.0, 0.3], options, seen, ends=[0.2, 0.6])[1].position == Position(1, 9)
    assert fusion.decode([0.0, 0.3], options, seen, ends=[2.0, 2.0])[1].position == Position(2, 4)


def strummed(rows):
    """Detector output: (onset, midi, attack), all ringing for 2 s."""
    return {"notes": np.array([(t, 2.0, m, a, 0.5, 0.5) for t, m, a in rows])}


def test_slow_strum_is_one_chord_with_its_faint_strings():
    chord = [(1.0, 45, 0.5), (1.08, 52, 0.4), (1.16, 55, 0.2), (1.24, 60, 0.18), (1.3, 64, 0.5)]
    notes = audio.find_notes(strummed(chord))
    assert [n.midi for n in notes] == [45, 52, 55, 60, 64]
    ends = [n.onset + n.duration for n in notes]
    assert fusion.strikes([n.onset for n in notes], [n.midi for n in notes], ends) == [[0, 1, 2, 3, 4]]


def test_last_string_of_a_chord_may_trail():
    times = [0.0, 0.06, 0.1, 0.15, 0.33]
    assert fusion.strikes(times, [43, 50, 55, 59, 67], [2.0] * 5) == [[0, 1, 2, 3, 4]]


def test_faint_string_counts_if_the_chord_is_repeated():
    clear = [(t, m, 0.6) for t in (1.0, 2.0, 3.0) for m in (50, 57, 62)]
    rows = sorted(clear + [(1.0, 66, 0.5), (2.0, 66, 0.07), (3.0, 66, 0.07), (3.0, 71, 0.07)])
    notes = audio.find_notes(strummed(rows))
    assert [n.onset for n in notes if n.midi == 66] == [1.0, 2.0, 3.0]
    assert not [n for n in notes if n.midi == 71]  # never clearly heard


def test_faint_notes_outside_a_strum_are_ignored():
    alone = [(1.0, 45, 0.5), (1.5, 52, 0.2), (2.0, 55, 0.5)]
    assert [n.midi for n in audio.find_notes(strummed(alone))] == [45, 55]


def test_fast_single_notes_are_not_a_strum():
    times, midis = [0.0, 0.1, 0.2, 0.3], [57, 59, 60, 62]
    assert fusion.strikes(times, midis, [t + 0.1 for t in times]) == [[0], [1], [2], [3]]


def test_faint_note_the_hand_cannot_reach_is_dropped():
    chord = [48, 52, 55, 58, 63, 67]  # Cm7 at fret 3, plus an E nobody played
    options = [theory.candidates(m) for m in chord]
    hand = [np.array([-1.0 * abs(p.fret - 4) for p in o]) for o in options]
    assert fusion.misfits(list(range(6)), {1, 3, 4, 5}, options, hand) == [1]


def test_impossible_chord_still_gets_an_answer():
    placed = fusion.decode([0.0, 0.0], [theory.candidates(40), theory.candidates(41)])  # both only on low E
    assert [c.position.fret for c in placed] == [0, 1]


def test_repeat_without_a_pick_is_one_ringing_note():
    rows = np.array([(1.0, 0.5, 60, 0.9, 0.9, 0.5), (1.5, 0.5, 60, 0.9, 0.9, 0.5)])
    quiet, picked = np.zeros(300), np.zeros(300)
    picked[150] = 8.0
    joined = audio.find_notes({"notes": rows, "pick": quiet})
    assert len(joined) == 1 and abs(joined[0].duration - 1.0) < 1e-6
    assert len(audio.find_notes({"notes": rows, "pick": picked})) == 2


def played(gaps, tempo, loose=0.0):
    rng = np.random.default_rng(3)
    steps = np.concatenate([[0], np.cumsum(gaps)])
    return sorted(1 + steps * 15 / tempo + rng.normal(0, loose, len(steps)))


def test_rhythm_of_loosely_played_notes():
    gaps = [4, 2, 2, 4, 4, 2, 2, 2, 2, 8] * 3
    found = rhythm.find(played(gaps, 100, loose=0.015))
    assert np.diff(found.steps).tolist() == gaps and abs(found.tempo - 100) < 4 and found.steps[0] == 0


def test_tempo_and_bar_can_be_given():
    times = played([2] * 16, 100)
    assert set(np.diff(rhythm.find(times, tempo=200).steps)) == {4}
    assert rhythm.find(times, bar_at=times[2]).steps[2] % 16 == 0


def test_a_hesitation_does_not_shift_the_beat():
    gaps = [4, 4, 8] * 8
    times = np.array(played(gaps, 135))
    times[12:] += 0.11
    assert set(np.array(rhythm.find(times).steps) % 4) == {0}


def test_fast_even_notes_are_sixteenths_not_double_speed():
    found = rhythm.find(played([1] * 48, 89, loose=0.01))
    assert abs(found.tempo - 89) < 3 and set(np.diff(found.steps)) == {1}


def with_clicks(tempo: float, seconds: float = 10.0) -> tuple[np.ndarray, np.ndarray]:
    """Plucked sixteenths with a metronome over them, and the click times."""
    signal = np.random.default_rng(1).normal(0, 0.002, int(seconds * 16000)).astype(np.float32)
    for i, at in enumerate(np.arange(0.5, seconds - 0.6, 15 / tempo)):
        note, start = pluck([45, 52, 57][i % 3], 0.4), int(at * 16000)
        signal[start:start + len(note)] += note
    times = np.arange(0.5, seconds - 0.1, 60 / tempo)
    burst = np.random.default_rng(0).normal(0, 0.5, 480) * np.exp(-np.arange(480) / 100)
    for at in times:
        signal[int(at * 16000):int(at * 16000) + 480] += burst.astype(np.float32)
    return signal, times


def test_metronome_is_found_and_only_when_there_is_one():
    signal, times = with_clicks(89)
    clicks = metronome.find(signal)
    assert len(clicks) == len(times) and np.abs(clicks - times).max() < 0.02
    alone = np.concatenate([pluck(m, 0.3) for m in [45, 52, 57] * 10])
    alone += np.random.default_rng(1).normal(0, 0.002, len(alone)).astype(np.float32)
    assert len(metronome.find(alone)) == 0


def test_strikes_follow_the_metronome():
    clicks = 0.5 + np.arange(16) * 60 / 89
    gaps = [2, 1, 1, 1, 1, 2, 4, 4, 1, 1, 2, 4]
    late = np.array(played(gaps, 89, loose=0.012)) - 0.5 + 0.02
    found = rhythm.find(late, clicks=clicks)
    assert found.metronome and abs(found.tempo - 89) < 0.2
    assert np.diff(found.steps).tolist() == gaps and found.steps[0] == 0
    assert np.abs(np.array(found.beats[:8]) - clicks[:8]).max() < 0.01
    assert abs(rhythm.find(late, tempo=178, clicks=clicks).tempo - 178) < 0.5


def test_two_strikes_never_share_a_sixteenth():
    clicks = 0.5 + np.arange(12) * 0.6
    steps = rhythm.find([0.5, 0.65, 0.68, 0.8, 0.95, 0.96, 1.1], clicks=clicks).steps
    assert all(b > a for a, b in zip(steps, steps[1:]))


def test_rhythm_of_almost_nothing():
    assert rhythm.find([]).steps == [] and rhythm.find([1.0]).steps == [0]


def test_tab_shows_chords_and_time():
    strikes = [render.Strike(0, 4, {1: 12, 2: 2}), render.Strike(4, 12, {3: 2}), render.Strike(16, 4, {0: 3})]
    rows = {line[0]: line for line in render.ascii_tab(strikes).splitlines()}
    assert rows["A"].index("12") == rows["D"].index("2") < rows["G"].index("2")
    assert rows["E"].split("|")[1].strip("-") == "" and "3" in rows["E"].split("|")[2]


def test_guitar_pro_keeps_lengths_ties_and_rests(tmp_path):
    import guitarpro
    # A quarter, a note held over the bar line, then a rest and an eighth.
    strikes = [render.Strike(0, 4, {4: 5}), render.Strike(12, 8, {1: 3, 2: 2}), render.Strike(30, 2, {5: 0})]
    render.write_guitar_pro(tmp_path / "a.gp5", strikes, 93.4, "a")
    song = guitarpro.parse(str(tmp_path / "a.gp5"))
    assert song.tempo == 93 and len(song.tracks[0].measures) == 2
    bars = [[(b.duration.value, b.duration.isDotted, [(n.string, n.value, n.type.name) for n in b.notes])
             for b in m.voices[0].beats] for m in song.tracks[0].measures]
    assert bars[0][0] == (4, False, [(2, 5, "normal")])
    assert bars[0][-1] == (4, False, [(4, 2, "normal"), (5, 3, "normal")])
    assert [t for *_, t in bars[1][0][2]] == ["tie", "tie"] and bars[1][-1] == (8, False, [(1, 0, "normal")])
    for bar in bars:
        assert sum(16 / v * (1.5 if dotted else 1) for v, dotted, _ in bar) == 16


def test_score():
    truth = [{"time": 0.0, "string": 4, "fret": 5}, {"time": 1.0, "string": 5, "fret": 0}]
    predicted = [{"time": 0.02, "string": 5, "fret": 0}, {"time": 1.01, "string": 5, "fret": 0}]
    result = score(predicted, truth)
    assert result["note_f1"] == 1.0
    assert result["position_accuracy"] == 0.5


def test_four_finger_pattern_is_not_swapped_for_open_strings():
    # B string open, 5, 8 over and over, with the camera mildly preferring the right places.
    played = [Position(4, 0), Position(4, 5), Position(4, 8)] * 5
    options = [theory.candidates(p.midi()) for p in played]
    evidence = [np.array([-1.5 if o.fret == 0 else -0.1 if o == p else -5.0 for o in row]) for p, row in zip(played, options)]
    times = [0.25 * i for i in range(len(played))]
    assert [c.position for c in fusion.decode(times, options, evidence, ends=[t + 0.27 for t in times])] == played
