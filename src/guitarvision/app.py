"""The local web app: play live and keep the tab, and the workshop to correct clips and train."""

import base64
import hashlib
import json
import queue
import re
import shutil
import struct
import sys
import threading
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

import numpy as np

from guitarvision import audio, fretboard, live, media, model, render, score, sheets, vision
from guitarvision.library import Library, NeedsNeck

WEB = Path(__file__).with_name("web")
KINDS = {".html": "text/html", ".js": "text/javascript", ".css": "text/css"}
PAGES = {"/": "studio.html", "/workshop": "app.html"} | {
    f"/{name}": name for name in ("studio.js", "studio.css", "score.js", "score.css", "sound.js", "board.js", "app.js", "app.css")}
PORT = 8770


class Worker:
    """Does slow jobs one at a time in the background."""

    def __init__(self, library: Library):
        self.library = library
        self.jobs: queue.Queue = queue.Queue()
        self.status: dict[str, dict] = {}  # clip -> {"stage", "fraction"} or {"error"}
        self.training: dict = {}
        self.checking: set[str] = set()  # clips to propose a new tab for
        self.version = 0  # goes up whenever transcriptions change
        self.free = threading.Event()  # cleared while a live take needs the whole computer
        self.free.set()
        threading.Thread(target=self._run, daemon=True).start()

    def add(self, name: str) -> None:
        if "stage" not in self.status.get(name, {}):
            self.status[name] = {"stage": "Waiting", "fraction": 0}
            self.jobs.put(name)

    def check(self, name: str) -> None:
        """Analyse a live recording in full and offer the result as its new tab."""
        self.checking.add(name)
        self.add(name)

    def train(self) -> None:
        if "stage" not in self.training:
            self.training = {"stage": "Waiting", "fraction": 0}
            self.jobs.put(None)

    def _run(self) -> None:
        while True:
            name = self.jobs.get()
            self.free.wait()
            if name is None:
                self._train()
            else:
                self._process(name)

    def _process(self, name: str) -> None:
        def report(stage, fraction):
            self.status[name] = {"stage": stage, "fraction": round(fraction, 3)}
        try:
            self.library.process(name, report)
            if name in self.checking:
                sheets.propose(self.library, name)
            self.status.pop(name, None)
        except NeedsNeck:
            self.status.pop(name, None)  # the page shows it as waiting for neck marks
            if name in self.checking:
                self.status[name] = {"error": "The neck was not found. Press Fix fret lines and show where it is."}
        except Exception as error:
            traceback.print_exc()
            self.status[name] = {"error": str(error) or type(error).__name__}
        self.checking.discard(name)
        self.version += 1

    def _train(self) -> None:
        def report(stage, fraction):
            self.training = {"stage": stage, "fraction": round(fraction, 3)}
        try:
            self.library.train(report)
            self.training = {"done": True}
        except Exception as error:
            if not isinstance(error, ValueError):
                traceback.print_exc()
            self.training = {"error": str(error) or type(error).__name__}
        self.version += 1


def make_server(library: Library, port: int = 0, film: Path | None = None) -> ThreadingHTTPServer:
    """`film` is a video to play instead of the camera and microphone, for tests."""
    worker = Worker(library)
    takes: list[live.Take] = []  # the current or last live take
    starting = threading.Lock()
    # Read once: a running app must not serve a page newer than itself.
    pages = {url: ((WEB / file).read_bytes(), KINDS[Path(file).suffix]) for url, file in PAGES.items()}
    started = code_time()
    build = hashlib.sha1(b"".join(body for body, _ in pages.values())).hexdigest()[:12]

    def start_take(camera: str, microphone: str, tempo: float | None, name: str, analyse: bool) -> None:
        """`analyse` gets the recording ready for the workshop once it is over."""
        name = library.new_name(name)
        known = live.devices()
        if camera not in known["cameras"] or microphone not in known["microphones"]:
            raise ValueError("that camera or microphone is not connected")
        with starting:
            if takes and not takes[-1].stopped.is_set():
                raise RuntimeError("a live take is already running")
            worker.free.clear()
            try:
                source, sound = (live.file_input(film), None) if film else (live.camera_input(camera), microphone)
                takes[:] = [*(t for t in takes if not t.finished.is_set()), live.Take(library, source, sound, tempo, name)]
            except BaseException:
                worker.free.set()
                raise
        threading.Thread(target=finish_take, args=(takes[-1], analyse), daemon=True).start()

    def finish_take(take: live.Take, analyse: bool) -> None:
        take.stopped.wait()
        with starting:
            if takes[-1] is take:
                worker.free.set()
        take.finished.wait()
        if analyse and take.clip in library.names():
            worker.add(take.clip)
        worker.version += 1  # its video can be shown now

    def current_take() -> live.Take:
        if not takes:
            raise RuntimeError("nothing is being played live")
        return takes[-1]

    def finishing() -> set[str]:
        """Recordings whose video is still being put together."""
        return {t.clip for t in takes if t.clip and not t.finished.is_set()}

    def recordings() -> dict:
        videos, busy = set(library.names()), finishing()
        found = []
        for name in sheets.names(library):
            job = worker.status.get(name)
            found.append({**sheets.summary(library, name), "job": job, "finishing": name in busy, "video": name in videos,
                          "traced": name in videos and library.ready(name)})  # whether neck and hand are known
        return {"build": build, "outdated": code_time() != started, "version": worker.version, "recordings": found}

    def settled(name: str) -> None:
        """Refuse to touch a recording that something is still working on."""
        if name in finishing():
            raise RuntimeError("its video is still being finished. Try again in a moment")
        if "stage" in worker.status.get(name, {}) or "stage" in worker.training:
            raise RuntimeError("wait until processing has finished")

    def overview() -> dict:
        names, busy = library.names(), finishing()
        clips = [{"name": n, "ready": False, "neck": True, "proxy": False, "notes": 0, "checked": 0, "removed": 0, "asked": 0,
                  "job": {"stage": "Finishing the video", "fraction": 0}} for n in sorted(busy)]
        clips += [{**library.summary(n), "job": worker.status.get(n)} for n in names if n not in busy]
        fitted = model.Model.load(library.model_path)
        return {
            "build": build, "outdated": code_time() != started, "clips": clips, "version": worker.version, "training": worker.training,
            "report": fitted.report, "needed": model.MIN_NOTES,
        }

    def clip(name: str) -> dict:
        info = library.summary(name)
        if not info["ready"]:
            return info
        sound = audio.listen(library.video(name))
        return {**info, **library.state(name), "version": worker.version,
                "duration": round(len(sound["peaks"]) / 100, 2), "peaks": np.round(sound["peaks"], 3).tolist()}

    def neck(name: str) -> dict:
        """Where the neck was marked or found, for a picture 1280 wide."""
        if not library.neck(name).exists():
            return {"time": 0, "neck": None}
        time, found = fretboard.load_calibration(library.neck(name), live.WIDTH)
        return {"time": time, "neck": (found / found[2, 2]).ravel().tolist()}

    def frames(name: str) -> dict:
        found, _ = vision.analyse(library.proxy(name), library.neck(name))
        return {
            "fps": media.PROXY_FPS,
            "width": fretboard.read_frame(library.proxy(name)).shape[1],  # what the neck's pixels refer to
            "neck": [[float(f"{v:.6g}") for v in (f.homography / f.homography[2, 2]).ravel()] for f in found],
            "fingers": [None if f.fingers is None else np.round(f.fingers, 1).ravel().tolist() for f in found],
        }

    def tab(name: str) -> dict:
        strikes, found, names = library.shown(name)
        beats = [[at, 4 * i] for i, at in enumerate(found.beats)]
        return {"tempo": found.tempo, "fit": found.fit, "beats": found.beats, "metronome": found.metronome, "text": render.ascii_tab(strikes, names), "chords": list(names.values()),
                "score": score.bars(strikes, found.tempo, beats=beats),
                "set": library.rhythm_settings(name)}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def local(self) -> bool:
            """Refuse requests made by other websites open in the same browser."""
            hosts = {f"{h}:{self.server.server_port}" for h in ("127.0.0.1", "localhost")}
            host, origin = self.headers.get("Host"), self.headers.get("Origin")
            return host in hosts and origin in (None, f"http://{host}")

        def reply(self, body, kind="application/json", status=200, extra=None):
            if not isinstance(body, bytes):
                body = json.dumps(body).encode()
            try:
                self.send_response(status)
                for key, value in {"Content-Type": kind, "Content-Length": str(len(body)),
                                   "Cache-Control": "no-store", **(extra or {})}.items():
                    self.send_header(key, value)
                self.end_headers()
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass  # the browser moved on, usually because of a seek

        def handle_safely(self, action):
            if not self.local():
                return self.reply({"error": "refused"}, status=403)
            try:
                action(urlsplit(self.path))
            except FileNotFoundError as error:
                self.reply({"error": str(error)}, status=404)
            except (ValueError, KeyError, TypeError) as error:
                self.reply({"error": str(error)}, status=400)
            except RuntimeError as error:
                self.reply({"error": str(error)}, status=409)

        def do_GET(self):
            self.handle_safely(self.get)

        def do_POST(self):
            self.handle_safely(self.post)

        def do_PUT(self):
            self.handle_safely(self.put)

        def get(self, url):
            if url.path in PAGES:
                body, kind = pages[url.path]
                return self.reply(body, f"{kind}; charset=utf-8")
            if url.path == "/api/library":
                return self.reply(overview())
            if url.path == "/api/recordings":
                return self.reply(recordings())
            if url.path == "/api/live/devices":
                live.downloads.now["error"] = ""  # try again
                threading.Thread(target=live.get_ready, daemon=True).start()  # needed in a moment
                return self.reply({**live.devices(), "waiting": live.waiting_for(),
                                   "first": not any(library.neck(n).exists() for n in library.names())})
            if url.path == "/api/live/waiting":
                return self.reply(live.waiting_for())
            if url.path == "/api/live/stream":
                return self.send_live(current_take())
            what, name = self.target(url.path)
            if what == "tab":
                return self.reply(sheets.view(library, name, "new" in parse_qs(url.query)))
            library.video(name)
            if what == "neck":
                self.reply(neck(name))
            elif what == "clip":
                self.reply(clip(name))
            elif what == "frames":
                self.reply(frames(name))
            elif what == "rhythm":
                self.reply(tab(name))
            elif what in ("text", "guitar-pro"):
                library.write_files(name)
                end = {"text": ".txt", "guitar-pro": ".gp5"}[what]
                self.reply(library.prediction(name).with_suffix(end).read_bytes(), "application/octet-stream",
                           extra={"Content-Disposition": f'attachment; filename="{name}{end}"'})
            elif what == "download":
                # The recording itself, picture and sound, as a file to keep.
                if name in finishing():
                    raise RuntimeError("its video is still being finished. Try again in a moment")
                video = library.video(name)
                self.send_video(video, {"Content-Type": "application/octet-stream",
                                        "Content-Disposition": f'attachment; filename="{video.name}"'})
            elif what == "video":
                # A live recording can be played as it is; it has a small copy only once it was analysed.
                self.send_video(library.proxy(name) if library.proxy(name).exists() else library.video(name))
            else:
                self.reply({"error": "not found"}, status=404)

        def target(self, path) -> tuple[str, str]:
            parts = re.match(r"/api/([a-z-]+)/([^/]+)$", path)
            if not parts:
                raise FileNotFoundError("not found")
            return parts[1], unquote(parts[2])

        def post(self, url):
            data = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            if url.path == "/api/train":
                worker.train()
                return self.reply({})
            if url.path == "/api/live/start":
                tempo = data.get("tempo")
                start_take(str(data["camera"]), str(data["microphone"]), None if tempo is None else float(tempo), str(data.get("name", "")),
                           bool(data.get("analyse")))
                return self.reply({})
            if url.path == "/api/live/stop":
                current_take().stop(bool(data.get("keep", True)))
                return self.reply({})
            if url.path in ("/api/live/pause", "/api/live/resume"):
                getattr(current_take(), url.path.rsplit("/", 1)[1])()
                return self.reply({})
            if url.path == "/api/live/freeze":
                picture, neck = current_take().freeze()
                return self.reply(picture, "image/jpeg", extra={"X-Neck": json.dumps(neck)})
            if url.path == "/api/live/mark":
                current_take().mark(data["marks"])
                return self.reply({})
            what, name = self.target(url.path)
            if name not in sheets.names(library):
                raise FileNotFoundError(f"no clip called {name}")
            if what == "beat":
                now = library.rhythm_settings(name)
                library.set_rhythm(name, data.get("tempo", now["tempo"]), now["bar_at"], now["full_chords"], data.get("beat", now["beat"]))
                return self.reply(sheets.view(library, name))
            if what in ("check", "check-keep", "check-drop", "go-back"):
                settled(name)
                if what == "check":
                    worker.check(name)
                else:
                    {"check-keep": sheets.keep, "check-drop": sheets.drop, "go-back": sheets.go_back}[what](library, name)
                return self.reply({})
            if what in ("rename", "remove", "neck"):
                settled(name)
            library.video(name)
            if what == "fill":
                settled(name)
                if not library.ready(name):
                    raise RuntimeError("wait until the clip has been processed")
                track = data.get("track")
                self.reply(library.fill(name, base64.b64decode(data["file"]), str(data.get("filename", "")), None if track is None else int(track)))
            elif what == "unfill":
                settled(name)
                library.unfill(name)
                self.reply({})
            elif what == "save":
                self.reply({"revision": library.save_labels(name, data)})
            elif what == "rhythm":
                library.set_rhythm(name, data.get("tempo"), data.get("bar_at"), data.get("full_chords", False),
                                   library.rhythm_settings(name)["beat"])
                self.reply(tab(name))
            elif what == "process":
                worker.add(name)
                self.reply({})
            elif what == "neck-preview":
                homography = fretboard.fit(data["marks"])
                self.reply({"neck": (homography / homography[2, 2]).ravel().tolist()})
            elif what == "neck":
                fretboard.save_calibration(library.neck(name), fretboard.fit(data["marks"]),
                                           int(data["width"]), float(data["time"]))
                # The tab of a live recording only changes if the person agrees.
                worker.check(name) if sheets.read(library, name) else worker.add(name)
                self.reply({})
            elif what == "rename":
                new = library.rename(name, str(data["to"]))
                if name in worker.status:
                    worker.status[new] = worker.status.pop(name)
                self.reply({"name": new})
            elif what == "remove":
                self.reply({"moved_to": str(library.remove(name))})
            else:
                self.reply({"error": "not found"}, status=404)

        def put(self, url):
            if url.path != "/api/upload":
                return self.reply({"error": "not found"}, status=404)
            filename = Path(parse_qs(url.query)["name"][0]).name
            size = int(self.headers["Content-Length"])
            if Path(filename).suffix.lower() not in media.VIDEO_SUFFIXES:
                raise ValueError("only .mov, .mp4 and .m4v videos work")
            if shutil.disk_usage(library.recordings).free < size * 1.5 + 2e9:
                raise ValueError("not enough free disk space")
            partial = library.recordings / f".upload-{threading.get_ident()}.part"
            try:
                with partial.open("wb") as handle:
                    left = size
                    while left:
                        block = self.rfile.read(min(left, 1 << 20))
                        if not block:
                            raise ValueError("the upload was interrupted")
                        handle.write(block)
                        left -= len(block)
                try:
                    name, new = library.add(partial, filename)
                except RuntimeError as error:
                    raise ValueError(str(error)) from None
            finally:
                partial.unlink(missing_ok=True)
            if new or not library.ready(name):
                worker.add(name)
            self.reply({"name": name, "new": new})

        def send_live(self, take: live.Take):
            """Pictures with what was seen and heard in them: two lengths, JSON, JPEG, and again."""
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            pieces = take.stream()
            try:
                for info, jpeg in pieces:
                    text = json.dumps(info).encode()
                    self.wfile.write(struct.pack(">II", len(text), len(jpeg)) + text + jpeg)
            except (BrokenPipeError, ConnectionResetError):
                pass
            finally:
                pieces.close()

        def send_video(self, path: Path, headers: dict | None = None):
            """Browsers can only seek if the server answers byte ranges."""
            size = path.stat().st_size
            wanted = re.match(r"bytes=(\d*)-(\d*)$", self.headers.get("Range", ""))
            start, end, status = 0, size - 1, 200
            extra = {"Accept-Ranges": "bytes"}
            if wanted and any(wanted.groups()):
                first, last = wanted.groups()
                start = int(first) if first else max(size - int(last), 0)
                end = min(int(last), size - 1) if first and last else size - 1
                if start > end:
                    return self.reply(b"", "video/mp4", 416, {"Content-Range": f"bytes */{size}"})
                status, extra["Content-Range"] = 206, f"bytes {start}-{end}/{size}"
            try:
                self.send_response(status)
                for key, value in {"Content-Type": "video/mp4", "Content-Length": str(end - start + 1),
                                   "Cache-Control": "no-cache", **extra, **(headers or {})}.items():
                    self.send_header(key, value)
                self.end_headers()
                with path.open("rb") as handle:
                    handle.seek(start)
                    left = end - start + 1
                    while left > 0:
                        block = handle.read(min(left, 1 << 18))
                        if not block:
                            break
                        self.wfile.write(block)
                        left -= len(block)
            except (BrokenPipeError, ConnectionResetError):
                pass

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.daemon_threads = True
    server.worker, server.takes = worker, takes
    return server


def code_time() -> float:
    """When the program was last changed."""
    return max(p.stat().st_mtime for p in Path(__file__).parent.rglob("*") if p.suffix in (".py", ".js", ".html", ".css"))


def refresh_old(library: Library, worker) -> None:
    """Transcribe clips again that an older version of the program did."""
    for name in library.names():
        if library.ready(name) and library.prediction(name).stat().st_mtime < code_time():
            worker.add(name)


def open_server(port: int) -> ThreadingHTTPServer:
    """The app on the user's own library, at this port or one of the next."""
    if sys.platform != "darwin":
        raise RuntimeError("Guitar Vision only runs on a Mac")
    if not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg is missing. Install it with `brew install ffmpeg` (see brew.sh), then try again")
    library = Library()
    for attempt in range(port, port + 10):
        try:
            server = make_server(library, attempt)
            break
        except OSError:
            continue
    else:
        raise RuntimeError(f"ports {port} to {port + 9} are all busy")
    refresh_old(library, server.worker)
    return server


def serve(clip: str | None = None, port: int = PORT, open_browser: bool = True) -> None:
    server = open_server(port)
    url = f"http://127.0.0.1:{server.server_port}/" + (f"workshop#{clip}" if clip else "")
    print(f"Guitar Vision is running at {url}\nLeave this window open while you use it. Press Ctrl+C to stop.")
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped. Your corrections are saved.")
    finally:
        server.server_close()
