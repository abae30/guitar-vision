import json
import threading
import urllib.error
import urllib.request

import numpy as np
import pytest

from guitarvision import app, cache, evaluate, library, model
from guitarvision.library import Library
from guitarvision.theory import Position, candidates


def note(time, string, fret, **more):
    return {"time": time, "string": string, "fret": fret, "midi": Position(string, fret).midi(), **more}


def empty(**more):
    return {"revision": 0, "reviewed_until": 0.0, "notes": [], "removed": [], **more}


# --- corrections and new transcriptions living together

def test_checked_and_deleted_notes_survive_a_new_transcription():
    predicted = [note(1.0, 4, 5), note(2.0, 4, 0), note(3.0, 3, 7)]
    labels = empty(notes=[note(1.0, 5, 0, origin={"time": 1.0, "midi": 64})], removed=[{"time": 2.0, "midi": 59}])
    merged = library.merge(predicted, labels)
    assert [(n["time"], n["string"], n["checked"]) for n in merged] == [(1.0, 5, True), (3.0, 3, False)]


def test_other_notes_of_a_chord_are_not_hidden():
    labels = empty(notes=[note(1.0, 0, 0)], removed=[{"time": 1.0, "midi": 64}])
    merged = library.merge([note(1.01, 0, 0), note(1.01, 1, 2), note(1.01, 5, 0)], labels)
    assert [(n["string"], n["checked"]) for n in merged] == [(0, True), (1, False)]


def test_corrected_pitch_heard_right_next_time_is_not_doubled():
    labels = empty(notes=[note(1.0, 2, 4, origin={"time": 1.0, "midi": 42})])
    assert len(library.merge([note(1.0, 2, 4)], labels)) == 1


def test_corrected_pitch_wins_over_the_old_wrong_one():
    labels = [note(1.0, 2, 4, origin={"time": 1.0, "midi": 42})]
    assert library.match(labels, [note(1.0, 0, 2), note(1.03, 2, 4)]) == {1: 0}


def test_moved_note_does_not_come_back():
    labels = empty(notes=[note(1.6, 4, 5, origin={"time": 1.0, "midi": 64})])
    assert len(library.merge([note(1.0, 4, 5)], labels)) == 1


def test_octave_keeps_both_notes_and_the_next_fast_one():
    predicted = [note(1.0, 0, 3), note(1.07, 0, 5)]
    labels = empty(notes=[note(1.0, 0, 3, origin={"time": 1.0, "midi": 43}), note(1.0, 2, 5)])
    assert [(n["time"], n["string"]) for n in library.merge(predicted, labels)] == [(1.0, 0), (1.0, 2), (1.07, 0)]


def test_new_guesses_do_not_appear_in_a_finished_part():
    assert library.merge([note(1.0, 4, 5), note(9.0, 4, 5)], empty(reviewed_until=5.0))[0]["time"] == 9.0


def test_note_at_the_very_start_is_shown():
    assert len(library.merge([note(0.0, 4, 5)], empty())) == 1


@pytest.fixture
def clips(tmp_path):
    lib = Library(tmp_path)
    (lib.recordings / "a.mov").write_bytes(b"a video")
    return lib


def test_out_of_date_window_cannot_overwrite(clips):
    data = empty(notes=[note(1.0, 4, 5)])
    assert clips.save_labels("a", data) == 1
    with pytest.raises(RuntimeError):
        clips.save_labels("a", data)
    assert clips.save_labels("a", {**data, "revision": 1}) == 2


def test_old_label_files_still_count(clips):
    clips.label_path("a").write_text(json.dumps([{"time": 1.0, "string": 4, "fret": 5}]))
    assert clips.state("a")["notes"][0]["checked"]


def test_same_file_is_recognised_and_names_do_not_clash(clips, tmp_path, monkeypatch):
    monkeypatch.setattr(library.media, "probe", lambda p: {"duration": 1, "video": True, "audio": True})
    for content, filename, expected in ((b"a video", "b.mov", ("a", False)), (b"another", "a.MOV", ("a-2", True)),
                                        (b"third", "../../x/é.mp4", ("clip", True))):
        upload = tmp_path / "up.part"
        upload.write_bytes(content)
        assert clips.add(upload, filename) == expected


def test_rename_keeps_everything_and_never_overwrites(clips):
    clips.save_labels("a", empty(notes=[note(1.0, 4, 5)]))
    clips.proxy("a").write_bytes(b"p")
    (clips.recordings / "b.mov").write_bytes(b"other")
    assert clips.rename("a", " Fast lick 1 ") == "Fast lick 1"
    assert sorted(clips.names()) == ["Fast lick 1", "b"]
    assert len(clips.read_labels("Fast lick 1")["notes"]) == 1 and clips.proxy("Fast lick 1").exists()
    assert clips.rename("Fast lick 1", "fast lick 1") == "fast lick 1"
    for bad in ("B", "", "../x", "x/y"):
        with pytest.raises(ValueError):
            clips.rename("fast lick 1", bad)
    assert (clips.recordings / "b.mov").read_bytes() == b"other"


def test_removed_clip_can_be_put_back(clips):
    clips.save_labels("a", empty(notes=[note(1.0, 4, 5)]))
    clips.proxy("a").write_bytes(b"old")
    target = clips.remove("a")
    assert not clips.proxy("a").exists()
    assert clips.names() == []
    assert {p.name for p in target.iterdir()} == {"a.mov", "a.labels.json"}


# --- the server

@pytest.fixture
def server(clips):
    clips.proxy("a").write_bytes(bytes(range(100)))
    running = app.make_server(clips)
    threading.Thread(target=running.serve_forever, daemon=True).start()
    yield clips, f"http://127.0.0.1:{running.server_port}"
    running.shutdown()
    running.server_close()


def fetch(url, data=None, headers={}, method=None):
    with urllib.request.urlopen(urllib.request.Request(url, data=data, headers=headers, method=method)) as response:
        return response.status, response.read()


def refused(code, *args, **kwargs):
    with pytest.raises(urllib.error.HTTPError) as error:
        fetch(*args, **kwargs)
    assert error.value.code == code


def test_video_can_be_downloaded(server):
    url = server[1]
    with urllib.request.urlopen(url + "/api/download/a") as response:
        assert response.headers["Content-Disposition"] == 'attachment; filename="a.mov"'
        assert response.read() == b"a video"  # the recording, not the small copy
    refused(404, url + "/api/download/nothing")


def test_video_can_be_seeked(server):
    _, url = server
    assert fetch(url + "/api/video/a", headers={"Range": "bytes=10-19"}) == (206, bytes(range(10, 20)))
    assert fetch(url + "/api/video/a", headers={"Range": "bytes=90-"}) == (206, bytes(range(90, 100)))
    assert fetch(url + "/api/video/a", headers={"Range": "bytes=-5"}) == (206, bytes(range(95, 100)))


def test_page_and_library_load(server):
    _, url = server
    assert b"Guitar Vision" in fetch(url + "/")[1]
    assert json.loads(fetch(url + "/api/library")[1])["clips"][0]["name"] == "a"


@pytest.mark.parametrize("headers", [{"Origin": "http://example.com"}, {"Host": "example.com"}])
def test_other_websites_are_refused(server, headers):
    clips, url = server
    refused(403, url + "/api/save/a", json.dumps(empty()).encode(), headers)
    refused(403, url + "/api/upload?name=x.mov", b"x", headers, "PUT")
    assert not clips.label_path("a").exists()


def test_bad_requests_change_nothing(server):
    clips, url = server
    refused(400, url + "/api/save/a", json.dumps(empty(notes=[{"time": 0, "string": 9, "fret": 1}])).encode())
    refused(404, url + "/api/save/..%2Fa", json.dumps(empty()).encode())
    refused(400, url + "/api/upload?name=x.txt", b"x", method="PUT")
    refused(400, url + "/api/upload?name=x.mov", b"not a video", method="PUT")
    assert not clips.label_path("a").exists()
    assert [p.name for p in clips.recordings.iterdir()] == ["a.mov"]


# --- scoring, cache

def test_only_the_checked_part_is_scored(tmp_path):
    found = [{"time": t, "string": 4, "fret": 5} for t in (1.0, 2.0, 9.0)]
    (tmp_path / "p.json").write_text(json.dumps(found))
    (tmp_path / "l.json").write_text(json.dumps({"reviewed_until": 3.0, "notes": found[:2]}))
    result = evaluate.score_files(tmp_path / "p.json", tmp_path / "l.json")
    assert result["note_f1"] == 1.0 and result["labelled"] == 2


def test_cache_is_reused_until_inputs_change(tmp_path, monkeypatch):
    monkeypatch.setattr(cache, "FOLDER", tmp_path / "c")
    video = tmp_path / "v.mov"
    video.write_bytes(b"x")
    calls = []

    def compute():
        calls.append(1)
        return {"a": np.arange(3)}

    for inputs in ("one", "one", "two"):
        assert cache.cached(video, "k", inputs, compute)["a"].tolist() == [0, 1, 2]
    assert len(calls) == 2


# --- learning

def lesson(name, rng, misleading: bool, count=40):
    """Notes where the hand score is right, or favours open strings wrongly."""
    times, features, truth = [], [], []
    for i in range(count):
        options = [p for p in candidates(int(rng.choice([55, 59, 64])))]
        right = min((k for k, p in enumerate(options) if p.fret), key=lambda k: abs(options[k].fret - 5))
        rows = np.zeros((len(options), len(model.POSITION_FEATURES)))
        for k, p in enumerate(options):
            rows[k, 0] = -4.0
            rows[k, 1] = p.fret == 0
            if k == right:
                rows[k, 0] = -2.0 if misleading else -0.1
            elif p.fret == 0:
                rows[k, 0] = -1.0 if misleading else -1.5
        times.append(i * 2.0)
        features.append((options, rows))
        truth.append(options[right])
    real = np.array([1] * 30 + [0] * 10)
    sounds = rng.normal(size=(40, len(model.FILTER_FEATURES)))
    sounds[:, 1] += real * 6
    return model.Example(name, times, features, truth, sounds, np.arange(40) * 2.0, real)


def test_training_fixes_a_consistent_mistake():
    rng = np.random.default_rng(0)
    trained = model.train([lesson(n, rng, True) for n in "abc"])
    r = trained.report
    assert r["use_position"] and r["after"] > r["before"] and r["after"] >= 0.9 * r["checked"]
    assert trained.position[1] < 0  # learned to distrust open strings
    assert r["use_filter"] and r["false_caught"] >= 25 and r["real_lost"] <= 3


def test_training_that_does_not_help_is_not_used():
    rng = np.random.default_rng(1)
    trained = model.train([lesson(n, rng, False) for n in "abc"])
    assert not trained.report["use_position"]
    assert np.array_equal(trained.position, model.HAND_SET)


def test_training_needs_enough_notes():
    with pytest.raises(ValueError):
        model.train([lesson("a", np.random.default_rng(0), True, count=5)])


def test_model_survives_saving(tmp_path):
    before = model.Model(position=np.arange(9.0), report={"checked": 1})
    before.save(tmp_path / "t" / "model.json")
    assert np.array_equal(model.Model.load(tmp_path / "t" / "model.json").position, before.position)


def test_string_training_survives_a_change_to_the_filter(tmp_path):
    path = tmp_path / "model.json"
    model.Model(position=np.arange(9.0), filter=None).save(path)
    path.write_text(json.dumps({**json.loads(path.read_text()), "filter_features": ["old"], "filter": {"old": 1}}))
    loaded = model.Model.load(path)
    assert np.array_equal(loaded.position, np.arange(9.0)) and loaded.filter is None


def test_page_says_when_the_program_has_changed(server, monkeypatch):
    _, url = server
    assert not json.loads(fetch(url + "/api/library")[1])["outdated"]
    monkeypatch.setattr(app, "code_time", lambda: 0)
    assert json.loads(fetch(url + "/api/library")[1])["outdated"]


def test_untrained_model_matches_the_hand_set_rules():
    from guitarvision import fretboard, vision
    tips = np.array([fretboard.press_point(2, 5)] * 4)
    frames = [vision.Frame(i / 30, np.eye(3), tips) for i in range(60)]
    sound = {"brightness": np.full(200, 1000.0)}
    options, rows = model.position_features(1.0, 55, sound, frames)
    assert np.allclose(rows @ model.HAND_SET, [vision.score_fingers(tips, p) for p in options])


def test_rhythm_can_be_set_and_follows_its_clip(server, monkeypatch):
    from guitarvision import audio
    clips, url = server
    monkeypatch.setattr(audio, "listen", lambda video: {"notes": np.zeros((0, 6))})
    (clips.output / "a.json").write_text(json.dumps([note(1 + i * 0.3, 4, 5) for i in range(12)]))
    found = json.loads(fetch(url + "/api/rhythm/a")[1])
    assert abs(found["tempo"] - 100) < 3 and "5" in found["text"]
    slower = json.loads(fetch(url + "/api/rhythm/a", b'{"tempo": 50, "bar_at": 1.3}')[1])
    assert abs(slower["tempo"] - 50) < 2 and slower["set"] == {"tempo": 50, "bar_at": 1.3, "full_chords": False, "beat": None}
    refused(400, url + "/api/rhythm/a", b'{"tempo": 5}')
    assert fetch(url + "/api/guitar-pro/a")[1] and b"4/4" in fetch(url + "/api/text/a")[1]
    clips.rename("a", "b2")
    assert clips.rhythm_settings("b2")["tempo"] == 50
    assert (clips.remove("b2") / "b2.rhythm.json").exists()


def test_bars_start_where_the_chord_changes(clips, monkeypatch):
    from guitarvision import audio
    monkeypatch.setattr(audio, "listen", lambda video: {"notes": np.zeros((0, 6))})
    chords = [[(1, 3), (2, 2), (3, 0)], [(2, 0), (3, 2), (4, 3)], [(0, 0), (1, 2), (2, 2)]]
    # A pick-up strum of the first chord, then four quarter strums of each.
    beats = [chords[0]] + [c for c in chords for _ in range(4)]
    clips.prediction("a").write_text(json.dumps([note(1 + i * 0.5, *p) for i, c in enumerate(beats) for p in c]))
    strikes, _ = clips.sheet("a")
    assert [s.step % 16 for s in strikes[5:]] == [0, 4, 8, 12] * 2


def test_full_chords_are_only_shown_never_saved(server, monkeypatch):
    from guitarvision import audio
    clips, url = server
    monkeypatch.setattr(audio, "listen", lambda video: {"notes": np.zeros((0, 6))})
    clips.prediction("a").write_text(json.dumps([note(1 + i * 0.5, *p) for i in range(4) for p in ((1, 3), (2, 2), (3, 0), (4, 1))]))
    before = clips.state("a")
    high_e = lambda reply: next(x for x in reply["text"].splitlines() if x.startswith("e|"))
    plain = json.loads(fetch(url + "/api/rhythm/a")[1])
    full = json.loads(fetch(url + "/api/rhythm/a", b'{"full_chords": true}')[1])
    assert "0" not in high_e(plain) and high_e(full).count("0") == 4 and full["chords"] == ["C"]
    assert b"C" in fetch(url + "/api/text/a")[1].splitlines()[3] and clips.state("a") == before
    assert "0" not in high_e(json.loads(fetch(url + "/api/rhythm/a", b'{"full_chords": false}')[1]))


# --- the model that comes with the program, and the person's own

def test_own_model_goes_before_the_shipped_one(tmp_path):
    lib = Library(tmp_path)
    assert lib.model_path == model.SHIPPED and model.Model.load(lib.model_path).report["use_position"]
    model.Model(model.HAND_SET * 2).save(lib.own_model)
    assert lib.model_path == lib.own_model


def test_training_starts_from_the_shipped_model_unless_it_was_made_here(tmp_path):
    lib, shipped = Library(tmp_path), model.Model.load(model.SHIPPED)
    assert np.array_equal(lib._start().position, shipped.position)
    shipped.save(lib.trained / "history" / "001.json")
    model.Model(model.HAND_SET * 2).save(lib.own_model)
    assert np.array_equal(lib._start().position, model.HAND_SET)


def test_training_that_does_not_help_keeps_what_it_started_from():
    rng, start = np.random.default_rng(1), model.Model.load(model.SHIPPED).position
    trained = model.train([lesson(n, rng, False) for n in "abc"], start)
    assert trained.report["use_position"] or np.array_equal(trained.position, start)


# --- telling an open string from the same note fretted

def pluck(midi, falloff, seconds=1.0):
    t = np.arange(int(16000 * seconds)) / 16000
    f = 440 * 2 ** ((midi - 69) / 12)
    return sum(10 ** (-falloff * (k - 1) / 20) * np.sin(2 * np.pi * f * k * t) for k in range(1, 10)) * 0.1


def test_overtones_tell_an_open_string():
    from guitarvision import audio
    rows = np.array([[0.0, 1.0, 59, 0.9, 0.9, 0.5], [1.0, 1.0, 59, 0.9, 0.9, 0.5]])
    samples = np.concatenate([pluck(59, 2), pluck(59, 7)])
    bright, dull = audio.ring(samples, rows)
    assert bright > 0.5 and dull < -0.5
    # Live, only part of the sound is kept, and the newest note has hardly begun.
    late = audio.ring(samples[14400:17600], rows[1:], 0.9)
    assert late[0] == 0
    assert np.isclose(audio.ring(samples[14400:], rows[1:], 0.9)[0], dull)

    sound = {"brightness": np.full(300, 1000.0), "notes": rows, "ring": np.array([bright, dull])}
    options, features = model.position_features(0.0, 59, sound, [], True)
    assert [f[-1] != 0 for f in features] == [p.fret == 0 for p in options]
    assert not model.position_features(0.0, 59, sound, [])[1][:, -1].any()  # among other notes it says nothing


def test_alone_means_no_other_note_is_sounding():
    assert model.alone([0.0, 1.0, 1.01, 3.0], [0.9, 2.0, 2.0, 4.0]) == [True, False, False, True]
    assert model.alone([0.0, 0.5], [1.0, 1.5]) == [True, False]


def test_model_from_before_a_new_input_still_works(tmp_path):
    path = tmp_path / "model.json"
    model.Model(np.arange(1.0, len(model.POSITION_FEATURES) + 1)).save(path)
    data = json.loads(path.read_text())
    data["position_features"], data["position"] = data["position_features"][:-1], data["position"][:-1]
    path.write_text(json.dumps(data))
    assert model.Model.load(path).position.tolist() == [*range(1, len(model.POSITION_FEATURES)), 0]
