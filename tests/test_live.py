"""Playing live: the transcriber on made-up activations, and whole takes from a made-up camera."""

import json
import struct
import subprocess
import threading
import time
import urllib.request

import numpy as np
import pytest

from guitarvision import app, audio, live, media, microphone, model, polynet, sheets, transcriber
from guitarvision.audio import Note
from guitarvision.library import Library

RATE = 16000


def test_growing_track_keeps_what_was_written():
    track = transcriber.Track(fill=np.nan)
    track.write(0, np.arange(5000))
    track.write(4998, np.array([1.0, 2.0, 3.0]))
    assert track.length == 5001 and track[4997] == 4997 and list(track[4998:]) == [1, 2, 3]
    track.write(-2, np.array([7.0, 8.0, 9.0]))  # what would lie before the start is cut off
    assert track[0] == 9 and track[1] == 1


def test_quick_network_gives_the_same_answers():
    import torch
    torch.manual_seed(0)
    net = polynet.PolyNet().eval()
    net.mel.copy_(torch.rand(1025, 229) / 100)
    sound = np.random.default_rng(0).normal(0, 0.1, RATE).astype(np.float32)
    with torch.no_grad():
        slow = [a[0].numpy() for a in net(torch.from_numpy(sound)[None])]
    for a, b in zip(slow, polynet.Quick([net])(sound)):
        assert np.abs(a - b).max() < 1e-3


def strum(at, strong, weak=()):
    return [Note(at, 0.5, m, attack=0.7, held=0.9) for m in strong] + [Note(at, 0.5, m, attack=0.25, held=0.6) for m in weak]


def test_overtones_of_a_power_chord_are_dropped_live():
    notes = [n for k in range(3) for n in strum(k * 0.5, (47, 54, 59), weak=(66, 71))]
    assert {n.midi for n in audio._without_ghosts(notes, live=True)} == {47, 54, 59}


def test_soft_top_string_of_an_open_chord_is_kept_live():
    notes = [n for k in range(3) for n in strum(k * 0.5, (45, 52, 57, 61), weak=(64,))]  # A major
    assert {n.midi for n in audio._without_ghosts(notes, live=True)} == {45, 52, 57, 61, 64}


def test_real_octave_on_a_power_chord_is_kept_live():
    notes = [n for k in range(3) for n in strum(k * 0.5, (47, 54, 59, 66))]
    assert len(audio._without_ghosts(notes, live=True)) == 12


class FakeEars:
    """Hears a note wherever the made-up sound has a spike; its height says which."""

    def __call__(self, samples):
        count = len(samples) // audio.HOP
        onset, frame = np.zeros((count + 1, polynet.KEYS), np.float32), np.zeros((count + 1, polynet.KEYS), np.float32)
        for at in np.flatnonzero(samples > 0.3):
            n, key = at // audio.HOP, int(round(samples[at] * 100)) - polynet.LOWEST
            for k, height in ((-2, 0.2), (-1, 0.5), (0, 0.9), (1, 0.5), (2, 0.2)):
                if 0 <= n + k <= count:
                    onset[n + k, key] = height
            frame[n:n + 20, key] = 0.9
        return onset, frame, np.full_like(onset, 0.5)


def test_every_note_is_written_once_and_old_ones_stay(monkeypatch):
    monkeypatch.setattr(audio, "pick_sound", lambda piece: np.full(len(piece) // audio.HOP + 1, 9.0))
    times = np.arange(0.5, 24, 0.31)
    sound = np.zeros(RATE * 25, np.float32)
    pitches = [52 + i % 7 for i in range(len(times))]
    for t, m in zip(times, pitches):
        sound[int(t * RATE)] = m / 100
    listener, kept = transcriber.Transcriber(FakeEars(), model.Model()), []
    for start in range(0, len(sound), 1700):
        listener.hear(sound[start:start + 1700])
        listener.listen()
        notes = listener.notes()
        assert notes[:len(kept)] == kept  # what was settled is never changed
        kept = list(listener.kept)
    assert len(kept) > 50
    assert [n["midi"] for n in notes] == pitches
    assert np.allclose([n["time"] for n in notes], times, atol=0.02)


# --- whole takes

@pytest.fixture(scope="session")
def film(tmp_path_factory):
    path = tmp_path_factory.mktemp("film") / "film.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=1280x720:rate=30", "-f", "lavfi", "-i",
                    "sine=frequency=220", "-t", "20", "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", str(path)], check=True)
    return path


@pytest.fixture
def studio(tmp_path, film, monkeypatch):
    monkeypatch.setattr(live, "devices", lambda: {"cameras": ["Cam"], "microphones": ["Mic"]})
    monkeypatch.setattr(live, "ready_ears", FakeEars)
    library = Library(tmp_path)
    server = app.make_server(library, film=film)
    server.worker.add = lambda name: None  # these takes show no guitar
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield library, f"http://127.0.0.1:{server.server_port}/api/live/"
    server.shutdown()
    server.server_close()


def post(url, **data):
    with urllib.request.urlopen(url, json.dumps(data).encode()) as response:
        return response.read()


def pieces(response):
    while head := response.read(8):
        text, jpeg = struct.unpack(">II", head)
        yield json.loads(response.read(text)), response.read(jpeg)


def take(url, seconds, keep, **settings):
    """Play for a while, then stop. Returns everything the page was sent."""
    post(url + "start", **{"camera": "Cam", "microphone": "Mic", "name": "My take", **settings})
    began, seen, stopped = time.time(), [], False
    with urllib.request.urlopen(url + "stream") as response:
        for piece in pieces(response):
            seen.append(piece)
            if not stopped and time.time() - began > seconds:
                stopped = bool(post(url + "stop", keep=keep))
    return seen


def until(true, seconds=20):
    end = time.time() + seconds
    while not true() and time.time() < end:
        time.sleep(0.1)
    assert true()


def test_a_take_is_shown_and_becomes_a_clip(studio):
    library, url = studio
    seen = take(url, 3, True)
    assert seen[-1][0]["state"] == "saved"
    assert sheets.read(library, seen[-1][0]["clip"])["notes"] == []  # the tab is there at once
    until(library.names)
    assert sum(jpeg[:2] == b"\xff\xd8" for _, jpeg in seen) > 30
    assert library.names() == [seen[-1][0]["clip"]]
    assert [p.suffix for p in library.recordings.iterdir()] == [".mov"]


def test_a_take_from_the_workshop_is_analysed(tmp_path, film, monkeypatch):
    monkeypatch.setattr(live, "devices", lambda: {"cameras": ["Cam"], "microphones": ["Mic"]})
    monkeypatch.setattr(live, "ready_ears", FakeEars)
    release, make = threading.Event(), live.Take._make_video
    monkeypatch.setattr(live.Take, "_make_video", lambda self, cuts: (release.wait(20), make(self, cuts)))
    server, added = app.make_server(Library(tmp_path), film=film), []
    server.worker.add = added.append
    threading.Thread(target=server.serve_forever, daemon=True).start()
    root = f"http://127.0.0.1:{server.server_port}/api/"
    clips = lambda: json.loads(urllib.request.urlopen(root + "library").read())["clips"]
    try:
        assert take(root + "live/", 2, True, analyse=True)[-1][0]["state"] == "saved"
        # It is listed at once, though its video is still being made.
        assert [(c["name"], c["ready"], c["job"]["stage"]) for c in clips()] == [("My take", False, "Finishing the video")] and not added
        release.set()
        until(lambda: added == ["My take"])
        assert [c["job"] for c in clips()] == [None]
        take(root + "live/", 1, True, name="Other")
        until(lambda: server.takes[-1].finished.is_set())
        time.sleep(0.2)
        assert added == ["My take"]  # one from the main page is not
    finally:
        release.set()
        server.shutdown()
        server.server_close()


def test_a_take_can_be_thrown_away(studio):
    library, url = studio
    assert take(url, 2, False)[-1][0]["state"] == "dropped"
    assert list(library.recordings.iterdir()) == []


def test_neck_can_be_marked_while_playing(studio):
    library, url = studio
    post(url + "start", camera="Cam", microphone="Mic", name="My take")
    marks = [{"fret": f, "side": s, "x": x, "y": y} for f, s, x, y in
             ((1, "low", 200, 300), (1, "high", 200, 360), (12, "low", 900, 290), (12, "high", 900, 370))]
    marked = False
    with urllib.request.urlopen(url + "stream") as response:
        for info, jpeg in pieces(response):
            if jpeg and not marked:
                assert post(url + "freeze")[:2] == b"\xff\xd8"  # a picture
                post(url + "mark", marks=marks)
                marked = True
            elif info["state"] == "playing" and info.get("neck"):
                post(url + "stop", keep=True)
                break
        *_, (last, _) = pieces(response)
    assert last["state"] == "saved"
    until(lambda: library.neck(last["clip"]).exists())


def test_camera_does_not_stay_on_when_nobody_watches(studio, monkeypatch):
    monkeypatch.setattr(live, "UNWATCHED", 1)
    library, url = studio
    post(url + "start", camera="Cam", microphone="Mic", name="My take")
    end = time.time() + 15
    while not library.names() and time.time() < end:
        time.sleep(0.2)
    assert len(library.names()) == 1


def test_bad_requests_start_nothing(studio):
    library, url = studio
    for path, data, headers, code in (("start", {"camera": "Other", "microphone": "Mic", "name": "A"}, {}, 400), ("stop", {}, {}, 409),
                                      ("start", {"camera": "Cam", "microphone": "Mic"}, {}, 400), ("start", {"camera": "Cam", "microphone": "Mic", "name": "../x"}, {}, 400),
                                      ("start", {"camera": "Cam", "microphone": "Mic"}, {"Origin": "http://example.com"}, 403)):
        with pytest.raises(urllib.error.HTTPError) as error:
            urllib.request.urlopen(urllib.request.Request(url + path, json.dumps(data).encode(), headers))
        assert error.value.code == code
    assert list(library.recordings.iterdir()) == []


def test_a_missing_camera_is_explained(tmp_path):
    played = live.Take(Library(tmp_path), live.file_input(tmp_path / "nothing.mov"))
    assert played.finished.wait(30)
    assert played.state == "failed" and "camera" in played.error.lower()
    assert list((tmp_path / "recordings").iterdir()) == []


MARKS = [{"fret": f, "side": s, "x": x, "y": y} for f, s, x, y in
         ((1, "low", 200, 300), (1, "high", 200, 360), (12, "low", 900, 290), (12, "high", 900, 370))]


@pytest.fixture(scope="session")
def counting(tmp_path_factory):
    """A film whose brightness says how old it is, with a click every half second."""
    path = tmp_path_factory.mktemp("film") / "counting.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "nullsrc=size=1280x720:rate=30,geq=lum='30+N/4+50*mod(floor(X/24)+floor(Y/14),2)':cb=128:cr=128", "-f", "lavfi",
                    "-i", "aevalsrc='0.8*lt(mod(t,0.5),0.004)':s=48000", "-t", "20", "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", str(path)], check=True)
    return path


def playing(library, source, tempo=None, sound=None):
    """A take whose neck is known from the start."""
    played = live.Take(library, live.file_input(source), sound, tempo)
    until(lambda: played.shown)
    played.freeze()
    played.mark(MARKS)
    until(lambda: played.state == "playing")
    return played


def test_a_pause_is_cut_out_of_picture_sound_and_tab(tmp_path, counting, monkeypatch):
    monkeypatch.setattr(live, "ready_ears", FakeEars)
    library = Library(tmp_path)
    played = playing(library, counting)
    time.sleep(1.5)
    played.pause()
    assert played.paused
    time.sleep(2)
    during = len(played.frames)
    played.resume()
    time.sleep(2)
    played.stop()
    assert played.finished.wait(30) and played.state == "saved", played.error
    (first, end), = played.cuts
    assert 45 <= end - first <= 90 and during <= first + 1
    clip = library.video(played.clip)
    length = sheets.read(library, played.clip)["length"]
    assert media.probe(clip)["duration"] == pytest.approx(length, abs=0.3)
    # The picture jumps exactly where the sound does: the clicks after the pause sit where the film had them.
    size = 1280 * 720
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(clip), "-f", "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True).stdout
    light = np.array([np.frombuffer(raw[i:i + size], np.uint8).mean() for i in range(0, len(raw) - size + 1, size)])
    jump = int(np.abs(np.diff(light)).argmax()) + 1
    assert abs(jump - first) <= 1
    sound = np.abs(media.load_audio(clip))
    clicks = np.flatnonzero((sound[1:] > 0.2) & (sound[:-1] <= 0.2)) / RATE
    # The film's own sound track is a little late throughout; the pause must not add to that.
    late = np.median(clicks[clicks < first / 30 - 0.1] % 0.5)
    later = clicks[clicks > first / 30 + 0.1] + (end - first) / 30 - late
    assert late < 0.1 and len(later) >= 2 and np.abs((later + 0.25) % 0.5 - 0.25).max() < 0.005


def ticking_capture(name, pipe):
    """Like fake_capture, with a click every half second by the computer's clock."""
    pipe.send(48000)
    began, sent = time.monotonic(), 0
    while not pipe.poll():
        while began + (sent + 480) / 48000 > time.monotonic():
            time.sleep(0.002)
        at = began + (sent + np.arange(480)) / 48000
        pipe.send((began + sent / 48000, (0.8 * (at % 0.5 < 0.004)).astype(np.float32).tobytes()))
        sent += 480


def test_a_pause_is_cut_out_of_the_microphone(tmp_path, counting, monkeypatch):
    monkeypatch.setattr(live, "ready_ears", FakeEars)
    monkeypatch.setattr(microphone, "_capture", ticking_capture)
    library = Library(tmp_path)
    played = playing(library, counting, sound="Mic")
    time.sleep(1.5)
    played.pause()
    time.sleep(1.2)
    played.resume()
    time.sleep(1.5)
    played.stop()
    assert played.finished.wait(30) and played.state == "saved", played.error
    (first, end), = played.cuts
    sound = np.abs(media.load_audio(library.video(played.clip)))
    clicks = np.flatnonzero((sound[1:] > 0.2) & (sound[:-1] <= 0.2)) / RATE
    real = clicks + np.where(clicks > first / 30, (end - first) / 30, 0) + played.zero
    assert len(clicks) >= 5 and np.abs((real + 0.25) % 0.5 - 0.25).max() < 0.005


def test_a_beat_is_counted_in_again_after_a_pause(tmp_path, film, monkeypatch):
    monkeypatch.setattr(live, "ready_ears", FakeEars)
    played = playing(Library(tmp_path), film, tempo=240)  # a bar a second
    start = played.grid["starts"][0]
    assert start["step"] == 0 and start["at"] - played._elapsed() == pytest.approx(1.5, abs=0.4)
    time.sleep(3)
    played.pause()
    time.sleep(0.5)
    played.resume()
    assert played.paused  # until the count-in is over
    with pytest.raises(RuntimeError):
        played.resume()
    time.sleep(1.6)
    assert not played.paused
    again = played.grid["starts"][1]
    assert again["step"] % 16 == 0 and again["step"] in (16, 32, 48)
    assert again["at"] - played.cuts[0][0] / 30 == pytest.approx(live.EARLY, abs=0.05)
    played.stop(keep=False)
    assert played.finished.wait(20)


def test_cut_sound_is_faded_at_the_edges():
    kept = np.ones(4000, np.float32)
    live.silence(kept, 1000, 2000)
    assert (kept[1000:2000] == -1).all() and kept[999] < 0.02 and kept[2000] < 0.02
    assert kept[500] == 1 and kept[2500] == 1 and (kept >= 0).sum() == 3000


# --- the microphone

def test_sound_is_lined_up_with_the_picture():
    line = microphone.Aligner(1000, start=10.0)
    sound = [line.place(9.95, np.ones(20)), line.place(9.97, np.ones(100)), line.place(10.07, np.ones(100))]
    assert [len(s) for s in sound] == [0, 70, 100]  # what was heard before the picture is cut off
    late = microphone.Aligner(1000, start=10.0).place(10.05, np.ones(100, np.float32))
    assert len(late) == 150 and not late[:50].any() and late[50:].all()


def test_small_clock_errors_do_not_cut_the_sound():
    line = microphone.Aligner(1000, start=0.0)
    wobble = np.random.default_rng(0).uniform(-0.15, 0.15, 200)
    whole = np.concatenate([line.place(k * 0.02 + wobble[k] * (k > 0), np.ones(20, np.float32)) for k in range(200)])
    assert whole.all() and len(whole) == 4000 and line.missing == 0


def test_lost_sound_does_not_shift_what_follows():
    line = microphone.Aligner(1000, start=0.0)
    times = [k * 0.1 + (0.2 if k >= 10 else 0) for k in range(40)]  # 0.2 s is lost after one second
    whole = np.concatenate([line.place(at, np.full(100, k + 1, np.float32)) for k, at in enumerate(times)])
    assert line.missing == pytest.approx(0.2) and whole.all()  # no silence
    assert whole[int(times[-1] * 1000)] == 40  # back in step


def fake_capture(name, pipe):
    """A steady tone in real time, stamped like a sound card does. Runs in the other process."""
    pipe.send(48000)
    began, sent = time.monotonic(), 0
    while not pipe.poll():
        while began + (sent + 480) / 48000 > time.monotonic():
            time.sleep(0.002)
        block = 0.3 * np.sin(2 * np.pi * 220 * np.arange(sent, sent + 480) / 48000).astype(np.float32)
        pipe.send((began + sent / 48000, block.tobytes()))
        sent += 480


def test_microphone_take_has_whole_sound(tmp_path, film, monkeypatch):
    monkeypatch.setattr(live, "ready_ears", FakeEars)
    monkeypatch.setattr(microphone, "_capture", fake_capture)
    library = Library(tmp_path)
    played = live.Take(library, live.file_input(film), "Mic")
    time.sleep(4)
    played.stop()
    assert played.finished.wait(20) and played.state == "saved", played.error
    sound = media.load_audio(library.video(played.clip))
    assert len(sound) > 2 * RATE and played.missing == 0
    level = np.sqrt((sound[RATE // 2:len(sound) // 160 * 160 - RATE // 2].reshape(-1, 160) ** 2).mean(axis=1))
    assert level.min() > 0.8 * level.max()  # no holes
    assert [p.suffix for p in library.recordings.iterdir()] == [".mov"]


def test_unknown_microphone_is_reported(tmp_path, film):
    played = live.Take(Library(tmp_path), live.file_input(film), "No such microphone")
    assert played.finished.wait(30)
    assert played.state == "failed" and "not connected" in played.error
    assert list((tmp_path / "recordings").iterdir()) == []


def test_the_frozen_picture_says_where_the_neck_is(tmp_path, counting, monkeypatch):
    monkeypatch.setattr(live, "ready_ears", FakeEars)
    played = playing(Library(tmp_path), counting)
    until(lambda: played.seen is not None)
    picture, neck = played.freeze()
    assert picture[:2] == b"\xff\xd8" and len(neck) == 9 and neck[8] == 1
    played.stop(keep=False)


def test_a_take_stopped_before_the_ears_are_ready_is_still_heard(tmp_path, counting, monkeypatch):
    heard = []

    def slow():
        time.sleep(4)
        ears = FakeEars()
        return lambda sound: heard.append(len(sound)) or ears(sound)

    monkeypatch.setattr(live, "ready_ears", slow)
    played = playing(Library(tmp_path), counting)
    time.sleep(1)
    played.stop()
    assert played.finished.wait(30) and played.state == "saved", played.error
    assert heard
