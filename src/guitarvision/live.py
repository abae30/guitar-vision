"""Play in front of the camera and see the tab as you go.

ffmpeg reads the camera, writes the take to a file and hands small pictures to this
program. The microphone is read directly (microphone.py). Both say when, on the
computer's clock, they began, which lines them up. The parts work side by side:

    eyes      follow the neck and the hand in every picture
    ears      find the notes, about ten times a second (transcriber.py)
    pitch     trace the pitch for bends and slides, in a process of its own
    finder    look for the neck at the start, and again whenever it is lost

When the take is stopped, the tab as it then stands is saved at once and is the result.
The video is finished after that.

Pictures and sound are counted from the first picture on. Stretches in which the player
paused are cut out of both, and all times in the tab are times in what is left. The
recording itself runs on through a pause, and is cut when it is over.
"""

import multiprocessing
import os
import re
import subprocess
import threading
import time
import traceback
import wave
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from datetime import datetime
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from guitarvision import audio, capture, downloads, fretboard, hand, media, model, polynet, score, sheets, vision
from guitarvision.hand import HandTracker
from guitarvision.library import Library
from guitarvision.microphone import Microphone
from guitarvision.media import PROXY_FPS as FPS, SAMPLE_RATE
from guitarvision.transcriber import FRESH, WIDE, Transcriber

WIDTH, HEIGHT = 1280, 720
LONGEST = 15 * 60  # seconds in one take
EVERY = 0.1  # seconds between looks at the sound
CERTAIN = 80  # details that agree when a neck is found beyond doubt
LOOK_AGAIN, LOOKS = 3.0, 12  # seconds between looks for a better view of the neck, and how many
LOST = 20  # pictures without the neck before it is searched for again
UNWATCHED = 15  # seconds until a take stops by itself once the page is closed
COUNT_IN = 4  # beats counted before a bar starts
EARLY = 0.25  # seconds before that bar at which listening resumes after a pause
JOIN = 0.08  # seconds after a pause in which a note that still rings would look picked
REFERENCES = 4  # earlier clips to compare with when looking for the neck
FLIP = np.array([[-1.0, 0, WIDTH - 1], [0, 1, 0], [0, 0, 1]])


def devices() -> dict[str, list[str]]:
    """Names of the cameras and microphones."""
    found, kind = {"cameras": [], "microphones": []}, "cameras"
    for line in capture.list_devices().splitlines():
        if "audio devices" in line:
            kind = "microphones"
        elif line.startswith("[") and "Capture screen" not in line and "Desk View" not in line:
            found[kind].append(line.split("] ", 1)[1].strip())
    # A phone sees and hears a guitar better than the laptop does.
    return {k: sorted(v, key=lambda name: "iPhone" not in name) for k, v in found.items()}


def camera_input(camera: str) -> list[str]:
    return ["-f", "avfoundation", "-thread_queue_size", "512", "-framerate", str(FPS), "-video_size", "1920x1080",
            "-pixel_format", "nv12", "-i", f"{camera}:none"]


def file_input(path: Path) -> list[str]:
    """A saved clip, played at normal speed as if it were a camera. Its own sound is used."""
    return ["-re", "-i", str(path)]


_loading = threading.Lock()


@lru_cache(maxsize=1)
def _loaded() -> polynet.Quick:
    ears = polynet.Quick([polynet.load(polynet.weights_path(name)) for name in polynet.WEIGHTS])
    for frames in (FRESH, WIDE):  # the first answers are slow
        ears(np.zeros(frames * audio.HOP, dtype=np.float32))
    return ears


def ready_ears() -> polynet.Quick:
    """The listening networks, loaded once. Call it early: it takes a few seconds."""
    with _loading:
        return _loaded()


def get_ready() -> None:
    """Fetch and load all models. The first time ever this takes minutes, afterwards seconds."""
    try:
        hand.model_path()
        ready_ears()
    except Exception as error:
        traceback.print_exc()
        downloads.now["error"] = downloads.now["error"] or f"The listening model could not be loaded: {error}"


def waiting_for() -> dict[str, str]:
    """What is still being done, so that nobody starts to play before anything can listen."""
    here = all((downloads.FOLDER / name).exists() for name in (*polynet.WEIGHTS, "hand_landmarker.task"))
    if here and _loaded.cache_info().currsize:
        return {"text": "", "error": ""}
    loading = downloads.now["text"]
    return {"error": downloads.now["error"], "text": f"Getting ready for the first time. Downloading {loading}..." if loading else "Getting ready to listen..."}


class Take:
    """One live recording, from pressing Start until it is saved."""

    def __init__(self, library: Library, source: list[str], microphone: str | None = None, tempo: float | None = None,
                 name: str | None = None):
        """Without a microphone, the sound comes from the source itself. Without a name, the date is used."""
        if tempo is not None and not 30 <= tempo <= 300:
            raise ValueError("the tempo must be between 30 and 300 beats per minute")
        self.library, self.source, self.microphone = library, source, microphone
        self.name = name
        self.state = "starting"  # then "finding", "playing", "saving", and "saved", "dropped" or "failed"
        self.error = ""
        self.clip: str | None = None
        self.file = library.recordings / f".live-{os.getpid()}-{time.time_ns()}.mov"
        self.sound_file = self.file.with_suffix(".wav")
        self.began: float | None = None  # when the first picture was taken, on the clock of time.monotonic()
        self.missing = 0.0  # seconds of sound the microphone lost
        self.changed = threading.Condition()
        self.stopped = threading.Event()  # camera and microphone are free again
        self.finished = threading.Event()  # and the video is ready too
        self.stopping = False  # asked to stop, or the camera went away
        self.keep = True
        self.picture: tuple[int, np.ndarray] | None = None  # newest camera picture
        self.shown: dict | None = None  # newest picture that has been worked on
        self.notes: list[dict] = []
        self.version = 0  # of the notes
        self.level = 0.0
        self.delay = 0.0  # seconds from sound arriving to its notes being shown
        self.heard_from = 0.0  # when the neck was first found
        self.neck: np.ndarray | None = None  # the first homography found
        self.seen: np.ndarray | None = None  # the latest one
        self.calibration: tuple[int, np.ndarray] | None = None  # kept picture number and homography, for the saved clip
        self.grid = {"tempo": tempo, "starts": []} if tempo else None  # see score.on_beat
        self.zero = 0.0  # when the first picture was taken, even if the camera did not say
        self.cuts: list[list] = []  # paused stretches, as [first picture, first picture after or None]
        self.taken = 0  # samples of sound that have arrived
        self.settled = 0.0  # notes before this will not change any more
        self.tracker: fretboard.NeckTracker | None = None
        self.frozen: tuple[int, np.ndarray] | None = None  # the picture being marked
        self.viewers, self.left = 0, time.monotonic()  # who is watching, and since when nobody is
        self.reference: tuple[np.ndarray, np.ndarray] | None = None
        self.gone = 0  # pictures in a row without the neck
        self.sure = 0.0  # how many details agreed when the neck was found
        self.frames: list[vision.Frame] = []
        self.sound: list[np.ndarray] = []
        self.sound_lock = threading.Lock()
        self.process: subprocess.Popen | None = None
        threading.Thread(target=self._run, daemon=True).start()

    # --- control
    def stop(self, keep: bool = True) -> None:
        with self.changed:
            if self.stopping:
                return
            self.stopping, self.keep = True, keep
            if self.state in ("starting", "finding", "playing"):
                self.state = "saving"
            self.changed.notify_all()

    def _elapsed(self) -> float:
        """Seconds since the first picture."""
        return time.monotonic() - self.zero

    def _next_edge(self, at: float) -> int:
        """A picture number no earlier than `at` seconds, that neither eyes nor ears have reached."""
        return max(int(np.ceil(at * FPS)), self.picture[0] + 1, int(np.ceil(self.taken * FPS / SAMPLE_RATE)))

    def _kept(self, index: int) -> int | None:
        """The number of a picture once the pauses are cut out, or None if it is cut out itself."""
        gone = 0
        for first, end in self.cuts:
            if index < first:
                break
            if end is None or index < end:
                return None
            gone += end - first
        return index - gone

    @property
    def paused(self) -> bool:
        return bool(self.cuts) and (self.cuts[-1][1] is None or self.cuts[-1][1] > self._elapsed() * FPS)

    def pause(self) -> None:
        with self.changed:
            if self.state != "playing" or self.paused:
                raise RuntimeError("there is nothing to pause")
            self.cuts.append([self._next_edge(self._elapsed()), None])
            self.changed.notify_all()

    def resume(self) -> None:
        with self.changed:
            if self.state != "playing" or not self.cuts or self.cuts[-1][1] is not None:
                raise RuntimeError("it is not paused")
            first, now = self.cuts[-1][0], self._elapsed()
            if not self.grid:
                self.cuts[-1][1] = max(self._next_edge(now), first + 1)
            else:
                # Count in, and go on at the start of the next bar.
                beat = 60 / self.grid["tempo"]
                bar = now + 0.3 + COUNT_IN * beat
                self.cuts[-1][1] = end = max(self._next_edge(bar - EARLY), first + 1)
                kept, before = self._kept(end) / FPS, self.grid["starts"][-1]
                step = before["step"] + (kept - before["at"]) / beat * 4
                self.grid["starts"].append({"at": round(kept + bar - end / FPS, 3), "step": max(int(np.ceil(step / 16 - 0.01)), 0) * 16,
                                            "real": bar})
            self.changed.notify_all()

    def _start_beat(self) -> None:
        if self.grid and not self.grid["starts"]:
            bar = self._elapsed() + 0.5 + COUNT_IN * 60 / self.grid["tempo"]
            self.grid["starts"].append({"at": round(bar, 3), "step": 0, "real": bar})

    def freeze(self) -> tuple[bytes, list[float] | None]:
        """Hold on to the picture shown now, so that the neck can be marked on it. Also says where it was last seen."""
        with self.changed:
            if not self.shown:
                raise ValueError("there is no picture yet")
            self.frozen = self.shown["index"], self.shown["gray"]
            return self.shown["jpeg"], numbers(self.shown["neck"] if self.shown["neck"] is not None else self.seen)

    def mark(self, points: list[dict]) -> None:
        """Set the neck from points clicked on the frozen picture."""
        if not self.frozen:
            raise ValueError("there is no picture to mark")
        self.reference = None  # what was found before was wrong or missing
        self.neck = self.calibration = None
        self.sure = 0.0
        self._found(*self.frozen, fretboard.fit(points), np.inf)

    def _advance(self, state: str) -> None:
        with self.changed:
            self.state = state
            self.changed.notify_all()

    def _guard(self, work) -> None:
        """Run a part; if it breaks, end the take but keep the recording."""
        try:
            work()
        except Exception as error:
            traceback.print_exc()
            self.error = self.error or f"{type(error).__name__}: {error}"
            self.stop()

    # --- the camera
    def _run(self) -> None:
        try:
            self._record()
        except Exception as error:
            traceback.print_exc()
            self.error = self.error or str(error) or type(error).__name__
            self._advance("failed")
        finally:
            self.stopped.set()
            self.finished.set()

    def _recorded(self) -> bool:
        return self.file.exists() and self.file.stat().st_size > 100_000

    def _record(self) -> None:
        pictures, picture_end = os.pipe()
        sounds, sound_end = os.pipe()
        encoder = ["-c:v", "h264_videotoolbox", "-b:v", "14M"]
        own_sound = self.microphone is None
        # Opened first, so that no sound is missing when the first picture comes.
        microphone = None if own_sound else Microphone(self.microphone)
        command = [
            # At this level ffmpeg says when the first picture was taken.
            "ffmpeg", "-v", "info", "-nostats", "-y", *self.source[:-2], "-t", str(LONGEST), *self.source[-2:], "-filter_complex",
            f"[0:v]fps={FPS}:start_time=0,split[a][b];[a]scale={WIDTH}:{HEIGHT}:force_original_aspect_ratio=decrease,"
            f"pad={WIDTH}:{HEIGHT},format=bgr24[small];[b]format=yuv420p[full]"
            + (";[0:a:0]aresample=async=1:first_pts=0,asplit[c][d]" if own_sound else ""),
            "-map", "[small]", "-f", "rawvideo", "-flush_packets", "1", f"pipe:{picture_end}",
            *(["-map", "[c]", "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "f32le", "-flush_packets", "1", f"pipe:{sound_end}"]
              if own_sound else []),
            # Written in pieces, so a crash does not cost the take.
            "-map", "[full]", *encoder, "-g", "15", *(["-map", "[d]", "-c:a", "aac", "-b:a", "192k"] if own_sound else []),
            "-movflags", "+hybrid_fragmented", str(self.file),
        ]
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=subprocess.PIPE,
                                        pass_fds=(picture_end, sound_end))
        os.close(picture_end)
        os.close(sound_end)
        complaints: list[str] = []
        parts = [threading.Thread(target=self._guard, args=(work,), daemon=True) for work in (
            lambda: self._read_pictures(pictures),
            (lambda: self._read_sound(sounds)) if own_sound else (lambda: self._read_microphone(microphone)),
            lambda: self._read_messages(complaints), self._eyes, self._finder, self._listen)]
        for part in parts:
            part.start()
        with self.changed:
            while not self.changed.wait_for(lambda: self.stopping, timeout=1):
                # Never leave a camera running that nobody is looking at.
                if not self.viewers and time.monotonic() - self.left > UNWATCHED:
                    break
        self.stop(self.keep)
        try:
            self.process.stdin.write(b"q")  # ffmpeg then finishes the file properly
            self.process.stdin.close()
        except BrokenPipeError:
            pass  # it had already ended
        try:
            self.process.wait(20)
        except subprocess.TimeoutExpired:
            self.process.terminate()
            self.process.wait(10)
        for part in parts:
            part.join(10)
        os.close(sounds) if microphone else None
        self.stopped.set()
        self._finish(" ".join(complaints))

    def _finish(self, complaint: str) -> None:
        if not self.keep:
            self._forget()
            return self._advance("dropped")
        if not self.frames or not self._recorded():
            self._forget()
            self.error = self.error or explain(complaint)
            return self._advance("failed")
        cuts = [(a, b if b is not None else 1 << 40) for a, b in self.cuts]
        name = self.name or f"Live {datetime.now():%Y-%m-%d %H-%M-%S}"
        if name.lower() in self.library.taken():  # someone took it in the meantime
            name = self.library.free_name(f"{name}.mov")
        grid = self.grid and {"tempo": self.grid["tempo"], "starts": [{k: s[k] for k in ("at", "step")} for s in self.grid["starts"]]}
        if grid and not grid["starts"]:
            grid = None
        sheets.save(self.library, name, self.notes, len(self.frames) / FPS, grid)
        self.clip = name
        # The page can show the tab now. The video follows.
        self._advance("saved")
        try:
            self._make_video(cuts)
            self.library.add(self.file, f"{name}.mov", name)
            if self.calibration:
                index, homography = self.calibration
                fretboard.save_calibration(self.library.neck(name), homography, WIDTH, index / FPS)
        except Exception as error:  # the tab is safe, and the raw recording stays where it is
            traceback.print_exc()
            self.error = f"The video could not be finished: {error}"
        else:
            self.sound_file.unlink(missing_ok=True)

    def _forget(self) -> None:
        self.file.unlink(missing_ok=True)
        self.sound_file.unlink(missing_ok=True)

    def _make_video(self, cuts: list[tuple[int, int]]) -> None:
        """Put picture and sound together, without the pauses."""
        whole = self.file.with_name(self.file.stem + "-whole.mov")

        def ffmpeg(*arguments: str) -> None:
            result = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-y", *arguments], capture_output=True, text=True)
            if result.returncode:
                whole.unlink(missing_ok=True)
                raise RuntimeError(result.stderr.strip()[-200:])

        if cuts and not self.microphone:
            ffmpeg("-i", str(self.file), "-map", "0:a:0", "-ac", "1", "-af", "aresample=async=1:first_pts=0", str(self.sound_file))
        sound = ["-i", str(self.sound_file)] if self.sound_file.exists() else []
        picture = ["-c:v", "copy"]
        if cuts:
            cut_sound(self.sound_file, cuts)
            gone = "+".join(f"between(n,{a},{b - 1})" for a, b in cuts)
            picture = ["-vf", f"select='not({gone})',setpts=N/{FPS}/TB", "-fps_mode", "passthrough", "-c:v", "h264_videotoolbox", "-b:v", "14M", "-g", "15"]
        ffmpeg("-i", str(self.file), *sound, "-map", "0:v:0", "-map", "1:a:0" if sound else "0:a:0", *picture,
               *(["-c:a", "aac", "-b:a", "192k"] if sound else ["-c:a", "copy"]), # The camera runs on for a moment after Stop.
               "-t", f"{len(self.frames) / FPS:.3f}", "-movflags", "+faststart", str(whole))
        os.replace(whole, self.file)

    def _read_messages(self, complaints: list[str]) -> None:
        for line in self.process.stderr:
            text = line.decode(errors="replace").strip()
            start = re.search(r"Duration: .*start: (-?[\d.]+)", text)
            if start and self.began is None:
                with self.changed:
                    self.began = float(start[1])
                    self.changed.notify_all()
            elif re.search(r"error|not |fail|denied|invalid", text, re.IGNORECASE):
                complaints.append(text)

    def _read_microphone(self, microphone: Microphone) -> None:
        try:
            with self.changed:
                self.changed.wait_for(lambda: self.stopping or self.began is not None and self.zero)
                if self.began is None or not self.zero:
                    return
            microphone.begin(self.zero, self.sound_file)
            while not self.stopping:
                sound = microphone.read()
                if len(sound):
                    self._hear(sound)
            self.missing = microphone.aligner.missing
        finally:
            microphone.close()

    def _read_pictures(self, pipe: int) -> None:
        size, index = WIDTH * HEIGHT * 3, 0
        with os.fdopen(pipe, "rb", buffering=0) as handle:
            while True:
                data = np.empty(size, np.uint8)
                view, have = memoryview(data), 0
                while have < size:
                    count = handle.readinto(view[have:])
                    if not count:
                        return self.stop()  # the camera has gone, or the file is over
                    have += count
                with self.changed:
                    if not self.zero:
                        # The camera stamps pictures with the computer's clock. Should it not, use when one arrived.
                        now = time.monotonic()
                        self.changed.wait_for(lambda: self.began is not None or self.stopping, timeout=1)
                        stamped = self.began is not None and 0 <= now - self.began < 10
                        self.zero = self.began if stamped else now - 1 / FPS
                    self.picture = (index, data.reshape(HEIGHT, WIDTH, 3))
                    self.changed.notify_all()
                index += 1

    def _read_sound(self, pipe: int) -> None:
        rest = b""
        with os.fdopen(pipe, "rb", buffering=0) as handle:
            while data := handle.read(1 << 14):
                data = rest + data
                whole = len(data) // 4 * 4
                rest = data[whole:]
                self._hear(np.frombuffer(data[:whole], dtype=np.float32))

    def _hear(self, sound: np.ndarray) -> None:
        """Pass new sound on, except what was played during a pause."""
        with self.changed:
            first, self.taken = self.taken, self.taken + len(sound)
            cuts = [(a * SAMPLE_RATE // FPS, None if b is None else b * SAMPLE_RATE // FPS) for a, b in self.cuts]
        self.level = float(np.abs(sound).max())
        kept = np.ones(len(sound), dtype=np.float32)
        for a, b in cuts:
            silence(kept, a - first, len(kept) if b is None else b - first)
        with self.sound_lock:
            self.sound.append((sound * kept)[kept >= 0])

    # --- neck and hand
    def _next_picture(self, after: int) -> tuple[int, np.ndarray] | None:
        with self.changed:
            self.changed.wait_for(lambda: self.stopping or self.picture and self.picture[0] > after)
            return None if self.stopping else self.picture

    def _eyes(self) -> None:
        last, nothing = -1, np.eye(3)
        placed = 0  # pictures in self.frames
        with HandTracker() as hands, ThreadPoolExecutor(1) as side:
            while picture := self._next_picture(last):
                index, image = picture
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                tracker = self.tracker
                following = side.submit(self._follow, tracker, gray)
                found = hands.detect(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), round(index * 1000 / FPS))
                homography = following.result()
                fingers = None if homography is None else vision.fretting_hand(found, homography)
                kept = self._kept(index)
                if kept is not None:
                    # Pictures that were skipped still need a place, so that number n is at n/30 s.
                    for k in range(placed, kept):
                        self.frames.append(vision.Frame(k / FPS, nothing, None))
                    self.frames.append(vision.Frame(kept / FPS, nothing if homography is None else homography, fingers))
                    placed = kept + 1
                    if homography is not None and self.calibration is None:
                        self.calibration = kept, homography
                last = index
                jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
                with self.changed:
                    self.seen = self.seen if homography is None else homography
                    self.shown = {"index": index, "gray": gray, "jpeg": jpeg, "neck": homography, "fingers": fingers}
                    if self.state == "starting":
                        self.state = "finding"
                    self.changed.notify_all()

    def _follow(self, tracker: fretboard.NeckTracker | None, gray: np.ndarray) -> np.ndarray | None:
        if tracker is None:
            return None
        lost = tracker.lost
        homography = tracker.update(gray)
        self.gone = self.gone + 1 if tracker.lost > lost else 0
        if self.gone >= LOST:
            self.tracker = None  # the finder takes over
        return homography if self.gone < 5 else None

    def _found(self, index: int, gray: np.ndarray, homography: np.ndarray, sure: float) -> None:
        if sure < np.inf:  # what a person marked is left as it is
            homography = fretboard.snap(gray, homography)
        tracker = fretboard.NeckTracker(gray, homography)
        with self.changed:
            if sure < self.sure and self.tracker is not None:
                return  # marked by hand in the meantime
            if sure > self.sure:  # the best view so far is what the clip will be followed from
                self.reference, self.sure, self.calibration = (gray, homography), sure, None
            self.neck = homography if self.neck is None else self.neck
            self.gone, self.tracker = 0, tracker
            if self.state in ("starting", "finding"):
                self.state = "playing"
                self.heard_from = index / FPS
                self._start_beat()
            self.changed.notify_all()

    def _known(self) -> list[tuple[np.ndarray, np.ndarray]]:
        """Pictures of the neck from earlier clips, as they are and mirrored.

        The front camera's videos are mirrored and the live picture is not.
        """
        plain = []
        # Recordings that were never analysed have no small copy, but will do.
        copies = [(name, p if (p := self.library.proxy(name)).exists() else self.library.video(name)) for name in self.library.names()]
        for name, film in sorted(copies, key=lambda c: c[1] != self.library.proxy(c[0])):
            if self.library.neck(name).exists() and len(plain) < REFERENCES:
                at = 0.0
                try:
                    at, homography = fretboard.load_calibration(self.library.neck(name), WIDTH)
                    image = fretboard.read_frame(film, at)
                except (RuntimeError, ValueError, KeyError):
                    continue
                plain.append((cv2.cvtColor(cv2.resize(image, (WIDTH, HEIGHT)), cv2.COLOR_BGR2GRAY), homography))
        return plain + [(cv2.flip(gray, 1), FLIP @ homography) for gray, homography in plain]

    def _finder(self) -> None:
        known, last = self._known(), -1
        source, again, looks = None, 0.0, 0
        while picture := self._next_picture(last):
            better = self.tracker is not None
            if better and (source is None or self.sure >= CERTAIN or looks >= LOOKS or time.monotonic() < again):
                time.sleep(0.1)
                continue
            last, image = picture
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            if better:
                # The first view is often a poor one, with an arm still in front of the neck.
                looks, again = looks + 1, time.monotonic() + LOOK_AGAIN
                found = fretboard.transfer(*source, gray)
                if found and found[1] > 1.2 * self.sure and not self.stopping:
                    try:
                        self._found(last, gray, found[0], found[1])
                    except RuntimeError:
                        pass
                continue
            best = None
            for view in [self.reference] if self.reference else known:
                found = fretboard.transfer(*view, gray)
                if found and (best is None or found[1] > best[1]):
                    best = found
                    if not self.reference:
                        source = view
                if self.stopping or self.tracker is not None or best and best[1] >= CERTAIN:
                    break
            if best and self.tracker is None:
                try:
                    # Seen from the reference itself, many details agree without the reference being good.
                    self._found(last, gray, best[0], 0 if self.reference else best[1])
                    again = time.monotonic() + LOOK_AGAIN
                except RuntimeError:
                    pass  # too blurred to follow; try the next picture

    # --- notes
    def _listen(self) -> None:
        transcriber = Transcriber(ready_ears(), model.Model.load(self.library.model_path))
        transcriber.frames = self.frames
        waiting = None
        with ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn")) as other:
            while not self.stopping:
                began = time.perf_counter()
                if not self._take_in(transcriber):
                    time.sleep(0.01)
                    continue
                if waiting and waiting[1].done():
                    transcriber.set_pitch(waiting[0], waiting[1].result())
                    waiting = None
                if waiting is None and transcriber.samples.length > SAMPLE_RATE // 2:
                    start, samples = transcriber.pitch_piece()
                    waiting = start, other.submit(audio.contour, samples)
                self._write(transcriber)
                self.delay = time.perf_counter() - began
                time.sleep(max(EVERY - (time.perf_counter() - began), 0.001))
            if not self.keep:
                return
            self._take_in(transcriber)  # if it took long to get ready, that may be everything
            if not transcriber.samples.length:
                return
            # The last notes are still waiting for the sound after them.
            if waiting:
                transcriber.set_pitch(waiting[0], waiting[1].result(10))
            self._take_in(transcriber)
            start, samples = transcriber.pitch_piece()
            line = other.submit(audio.contour, samples)
            transcriber.hear(np.zeros(SAMPLE_RATE // 5, dtype=np.float32))
            transcriber.listen()
            transcriber.set_pitch(start, line.result(10))
            self._write(transcriber)

    def _take_in(self, transcriber: Transcriber) -> bool:
        with self.sound_lock:
            pieces, self.sound = self.sound, []
        new = np.concatenate(pieces) if pieces else np.zeros(0)
        if not len(new):
            return False
        transcriber.hear(new)
        transcriber.listen()
        return True

    def _write(self, transcriber: Transcriber) -> None:
        if self.neck is None:
            return  # without the neck there is no telling where a note was played
        if not transcriber.kept:
            transcriber.settled = max(transcriber.settled, self.heard_from)
        with self.changed:
            joins = [self._kept(end) / FPS for _, end in self.cuts if end is not None]
        notes = [n for n in transcriber.notes() if not any(0 <= n["time"] - j < JOIN for j in joins)]
        with self.changed:
            if notes != self.notes or transcriber.settled != self.settled:
                self.notes, self.settled, self.version = notes, transcriber.settled, self.version + 1

    def score(self) -> dict:
        if self.grid:
            return score.bars(score.on_beat(score.timed(self.notes), self.grid), self.grid["tempo"], playing=True,
                              beats=score.beat_times(self.grid))
        return score.free(score.timed(self.notes))

    # --- what the page sees
    def stream(self):
        """Yield (information, jpeg) for every picture until the take is over."""
        with self.changed:
            self.viewers += 1
        try:
            yield from self._stream()
        finally:
            with self.changed:
                self.viewers, self.left = self.viewers - 1, time.monotonic()

    def _stream(self):
        seen, version, sent, started = -1, -1, [], 0
        over = ("saved", "dropped", "failed")
        while True:
            with self.changed:
                before = self.state, len(self.cuts)
                # A new beat after a pause changes where the line goes, even before anything is played.
                self.version += self.grid is not None and len(self.grid["starts"]) != started
                started = len(self.grid["starts"]) if self.grid else 0
                self.changed.wait_for(lambda: (self.state, len(self.cuts)) != before or self.state in over
                                      or self.shown and self.shown["index"] > seen, timeout=0.5)
                shown = self.shown if self.shown and self.shown["index"] > seen else None
                state, new = self.state, self.version != version
                version = self.version
                info = {"state": state, "error": self.error, "clip": self.clip, "level": round(self.level, 3),
                        "paused": self.paused, "resuming": self.paused and self.cuts[-1][1] is not None,
                        "length": round(len(self.frames) / FPS, 2), "now": round(self._elapsed(), 3) if self.zero else 0,
                        "gone": round(sum((b if b is not None else self._elapsed() * FPS) - a for a, b in self.cuts) / FPS, 3),
                        "beat": self.grid and {"tempo": self.grid["tempo"], **({"bar": self.grid["starts"][-1]["real"], "at": self.grid["starts"][-1]["at"]} if self.grid["starts"] else {})}}
            if new:
                # Only what is different from last time is sent.
                drawn = self.score()
                kind = "bars" if "bars" in drawn else "columns"
                now = drawn[kind]
                same = next((i for i, (a, b) in enumerate(zip(sent, now)) if a != b), min(len(sent), len(now)))
                info["score"] = {"kind": kind, "from": same, "new": now[same:], "fresh": round(self.settled, 3), "tempo": drawn.get("tempo"),
                                 "beats": drawn.get("beats")}
                info["recent"] = [{k: n[k] for k in ("time", "duration", "string", "fret")} for n in self.notes[-12:]]
                sent = now
            if shown:
                seen, neck, fingers = shown["index"], shown["neck"], shown["fingers"]
                info |= {"width": WIDTH, "height": HEIGHT, "at": len(self.frames) / FPS,
                         "neck": numbers(neck),
                         "fingers": None if fingers is None else np.round(fingers, 1).ravel().tolist()}
            yield info, shown["jpeg"] if shown else b""
            if state in over:
                return


def numbers(neck: np.ndarray | None) -> list[float] | None:
    return None if neck is None else [float(f"{v:.6g}") for v in (neck / neck[2, 2]).ravel()]


def silence(kept: np.ndarray, start: int, end: int, fade: int = SAMPLE_RATE // 100) -> None:
    """Mark samples from start to end as cut out (-1), with the sound around them faded, so no edge is heard."""
    size = len(kept)
    slope = np.linspace(1, 0, fade, dtype=np.float32)
    for first, values in ((start - fade, slope), (end, slope[::-1])):
        a, b = np.clip([first, first + fade], 0, size)
        kept[a:b] = np.where(kept[a:b] < 0, -1, np.minimum(kept[a:b], values[a - first:b - first]))
    kept[np.clip(start, 0, size):np.clip(end, 0, size)] = -1


def cut_sound(path: Path, cuts: list[tuple[int, int]]) -> None:
    """Take the paused stretches, given in pictures, out of a sound file."""
    with wave.open(str(path)) as file:
        settings, sound = file.getparams(), np.frombuffer(file.readframes(file.getnframes()), dtype="<i2")
    kept = np.ones(len(sound), dtype=np.float32)
    for a, b in cuts:
        silence(kept, a * settings.framerate // FPS, b * settings.framerate // FPS, settings.framerate // 100)
    with wave.open(str(path), "wb") as file:
        file.setparams(settings)
        file.writeframes((sound * kept)[kept >= 0].astype("<i2").tobytes())


def explain(complaint: str) -> str:
    """What to do about a camera that did not start."""
    if "not found" in complaint or "Could not find" in complaint:
        return "The camera or microphone is not connected. Unlock your iPhone, keep it near the Mac, and try again."
    return ("No picture came from the camera. In System Settings > Privacy & Security, allow your terminal to use the "
            "Camera and the Microphone, then restart the app." + (f" (ffmpeg said: {complaint[-200:]})" if complaint else ""))
