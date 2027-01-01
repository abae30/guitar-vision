"""The clips, their transcriptions and a person's corrections, as files.

    recordings/NAME.mov        the video as uploaded
    recordings/NAME.neck.json  where the neck is
    recordings/NAME.rhythm.json  tempo, bar line and chord view, if a person set them
    output/NAME.web.mp4        small copy for watching and analysis
    output/NAME.json           the program's transcription (rewritten freely)
    labels/NAME.json           what a person has checked (never rewritten by the program)
    sheets/NAME.json           the tab of a live recording, see sheets.py
"""

import hashlib
import json
import os
import re
import threading
from pathlib import Path

import cv2
import numpy as np

from guitarvision import align, audio, chords, fretboard, fusion, media, model, render, rhythm, score, tabfile, techniques, theory, vision
from guitarvision.theory import Position

ROOT = Path(__file__).resolve().parents[2]
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9 _.-]{0,79}$")
WHY = {"unheard", "extra", "differs", "place"}  # what a tab left open, see align.py
MATCH = 0.1  # seconds within which a correction and a detection are the same note


class NeedsNeck(Exception):
    """The neck could not be found automatically."""


def good_name(name: str) -> str:
    name = name.strip()
    if not NAME.match(name) or name.endswith((".previous", ".proposal")):
        raise ValueError("use letters, numbers, spaces, - _ and . and start with a letter or number")
    return name


def match(corrections: list[dict], detections: list[dict]) -> dict[int, int]:
    """Pair each correction with at most one detection: {detection: correction}.

    Pitches must agree, since different pitches at one moment are different notes.
    A corrected note is first looked for as what it is now, then as what was
    originally detected.
    """
    pairs = []
    for i, c in enumerate(corrections):
        for j, d in enumerate(detections):
            for rank, known in enumerate((c, c.get("origin"))):
                if known and known["midi"] == d["midi"] and abs(known["time"] - d["time"]) <= MATCH:
                    pairs.append((rank, abs(known["time"] - d["time"]), i, j))
    used, result = set(), {}
    for _, _, i, j in sorted(pairs):
        if i not in used and j not in result:
            used.add(i)
            result[j] = i
    return result


def merge(predicted: list[dict], labels: dict) -> list[dict]:
    """The person's notes, open questions, and predictions they have not dealt with yet."""
    asked = labels.get("asked", [])
    done = labels["notes"] + labels["removed"] + asked
    dealt_with = match(done, predicted)
    # Notes checked before techniques were known get the one now detected.
    how = {i: predicted[j].get("how", "") for j, i in dealt_with.items()}
    fresh = [
        {**p, "checked": False, "origin": {"time": p["time"], "midi": p["midi"]}}
        for j, p in enumerate(predicted)
        if j not in dealt_with and p["time"] >= labels["reviewed_until"]
    ]
    checked = [{"how": how.get(i, ""), **n, "checked": True} for i, n in enumerate(labels["notes"])]
    return sorted(checked + fresh + [{**n, "checked": False} for n in asked], key=lambda n: (n["time"], n["string"]))


def _place(value: dict) -> dict:
    p, how = Position(int(value["string"]), int(value["fret"])), value.get("how") or ""
    if not (0 <= p.string < 6 and 0 <= p.fret <= theory.MAX_FRET):
        raise ValueError("a note has an impossible string, fret or time")
    if how not in techniques.CODES or how == "n" and p.fret not in techniques.HARMONICS:
        raise ValueError("unknown technique")
    return {"string": p.string, "fret": p.fret, "how": how}


def _origin(value) -> dict | None:
    return {"time": round(float(value["time"]), 3), "midi": int(value["midi"])} if value else None


class Library:
    def __init__(self, root: Path = ROOT):
        self.root = Path(root)
        self.recordings, self.output, self.labels, self.trained, self.sheets = (
            self.root / n for n in ("recordings", "output", "labels", "trained", "sheets"))
        for folder in (self.recordings, self.output, self.labels, self.sheets):
            folder.mkdir(parents=True, exist_ok=True)
        self.own_model = self.trained / "model.json"
        self.lock = threading.Lock()

    # --- clips
    def names(self) -> list[str]:
        clips = [p for p in self.recordings.iterdir() if p.suffix.lower() in media.VIDEO_SUFFIXES and NAME.match(p.stem)]
        return [p.stem for p in sorted(clips, key=lambda p: p.stat().st_birthtime
                                       if hasattr(p.stat(), "st_birthtime") else p.stat().st_mtime, reverse=True)]

    def video(self, name: str) -> Path:
        if NAME.match(name):
            for path in self.recordings.glob("*"):
                if path.stem == name and path.suffix.lower() in media.VIDEO_SUFFIXES:
                    return path
        raise FileNotFoundError(f"no clip called {name}")

    def proxy(self, name: str) -> Path:
        return self.output / f"{name}.web.mp4"

    def neck(self, name: str) -> Path:
        return self.recordings / f"{name}.neck.json"

    def rhythm_path(self, name: str) -> Path:
        return self.recordings / f"{name}.rhythm.json"

    def prediction(self, name: str) -> Path:
        return self.output / f"{name}.json"

    def sheet_paths(self, name: str) -> list[Path]:
        """The tab of a live recording, the one before it, and a proposed new one."""
        return [self.sheets / f"{name}{end}" for end in (".json", ".previous.json", ".proposal.json")]

    def made(self, name: str) -> list[Path]:
        """Files the program can always make again."""
        return [self.output / f"{name}{end}" for end in (".web.mp4", ".json", ".txt", ".gp5", ".overlay.mp4")]

    def ready(self, name: str) -> bool:
        return self.proxy(name).exists() and self.neck(name).exists() and self.prediction(name).exists()

    def free_name(self, filename: str) -> str:
        stem = re.sub(r"[^A-Za-z0-9 _-]+", "-", Path(filename).stem).strip(" -_")[:60] or "clip"
        taken, name, count = self.taken(), stem, 2
        while name.lower() in taken:
            name, count = f"{stem}-{count}", count + 1
        return name

    def twin(self, path: Path) -> str | None:
        """An existing clip with the same content, if this file was added before."""
        def print_of(p):
            with p.open("rb") as handle:
                start = handle.read(2_000_000)
                handle.seek(max(p.stat().st_size - 2_000_000, 0))
                return hashlib.sha1(start + handle.read()).digest()
        for name in self.names():
            other = self.video(name)
            if other.stat().st_size == path.stat().st_size and print_of(other) == print_of(path):
                return name
        return None

    def add(self, uploaded: Path, filename: str, name: str | None = None) -> tuple[str, bool]:
        """Take over a file. Returns the clip name and whether it is new. `name` is one that was already set aside."""
        found = media.probe(uploaded)
        if not found["video"] or not found["audio"]:
            raise ValueError("the video needs both picture and sound")
        with self.lock:
            twin = None if name else self.twin(uploaded)
            if twin:
                uploaded.unlink()
                return twin, False
            name = name or self.free_name(filename)
            os.replace(uploaded, self.recordings / f"{name}{Path(filename).suffix.lower()}")
        return name, True

    def new_name(self, wanted: str) -> str:
        """The name for a recording still to be made, if it can have it."""
        wanted = good_name(wanted)
        if wanted.lower() in self.taken():
            raise ValueError(f"there is already a recording called {wanted}")
        return wanted

    def taken(self) -> set[str]:
        return {n.lower() for n in self.names()} | {p.name[:-5].lower() for p in self.sheets.glob("*.json")}

    def rename(self, old: str, new: str) -> str:
        """Rename a clip and everything that belongs to it."""
        video, new = self.video(old), good_name(new)
        if new == old:
            return new
        with self.lock:
            if new.lower() in {n.lower() for n in self.names() if n != old} or new.lower() != old.lower() and self.sheet_paths(new)[0].exists():
                raise ValueError(f"there is already a clip called {new}")
            os.replace(video, video.with_name(new + video.suffix))
            for path in (self.neck, self.rhythm_path, self.label_path):
                if path(old).exists():
                    os.replace(path(old), path(new))
            for made, target in zip(self.made(old) + self.sheet_paths(old), self.made(new) + self.sheet_paths(new)):
                if made.exists():
                    os.replace(made, target)
        return new

    def remove(self, name: str) -> Path:
        """Move a clip and everything about it to removed/, so it can be put back."""
        video = self.video(name)
        target = self.root / "removed" / name
        count = 2
        while target.exists():
            target, count = target.with_name(f"{name}-{count}"), count + 1
        target.mkdir(parents=True)
        os.replace(video, target / video.name)
        if self.neck(name).exists():
            os.replace(self.neck(name), target / f"{name}.neck.json")
        if self.rhythm_path(name).exists():
            os.replace(self.rhythm_path(name), target / f"{name}.rhythm.json")
        if self.label_path(name).exists():
            os.replace(self.label_path(name), target / f"{name}.labels.json")
        for path in self.sheet_paths(name):
            if path.exists():
                os.replace(path, target / path.name.replace(name, f"{name}.sheet", 1))
        for made in self.made(name):  # or a later clip with this name would inherit them
            made.unlink(missing_ok=True)
        return target

    # --- corrections
    def label_path(self, name: str) -> Path:
        return self.labels / f"{name}.json"

    def read_labels(self, name: str) -> dict:
        path = self.label_path(name)
        if not path.exists():
            return {"revision": 0, "reviewed_until": 0.0, "notes": [], "removed": [], "asked": []}
        data = json.loads(path.read_text())
        if isinstance(data, list):  # written before the app existed
            data = {"notes": data, "reviewed_until": 0.0}
        data = {"revision": 0, "removed": [], "asked": [], **data}
        for n in data["notes"] + data["asked"]:
            n["midi"] = Position(n["string"], n["fret"]).midi()
        return data

    def save_labels(self, name: str, data: dict) -> int:
        """Store checked and deleted notes and open questions. Refuses a page that is out of date."""
        self.video(name)
        notes, asked = [], []
        for n in data.get("asked", []):
            if n.get("why") not in WHY or float(n["time"]) < 0:
                raise ValueError("unknown question")
            asked.append({"time": round(float(n["time"]), 3), **_place(n), "why": n["why"], "origin": _origin(n.get("origin")),
                          **({"tab": _place(n["tab"])} if n.get("tab") else {})})
        for n in data["notes"]:
            p = Position(int(n["string"]), int(n["fret"]))
            if not (0 <= p.string < 6 and 0 <= p.fret <= theory.MAX_FRET and float(n["time"]) >= 0):
                raise ValueError("a note has an impossible string, fret or time")
            note = {"time": round(float(n["time"]), 3), "string": p.string, "fret": p.fret}
            if n.get("how") is not None:
                if n["how"] not in techniques.CODES or n["how"] == "n" and p.fret not in techniques.HARMONICS:
                    raise ValueError("unknown technique")
                note["how"] = n["how"]
            if n.get("origin"):
                note["origin"] = _origin(n["origin"])
            if n.get("by") == "tab":  # settled by a tab, not by looking
                note["by"] = "tab"
            notes.append(note)
        removed = [_origin(r) for r in data["removed"]]
        with self.lock:
            before = self.read_labels(name)
            current = before["revision"]
            if int(data["revision"]) != current:
                raise RuntimeError("these notes were changed in another window")
            path = self.label_path(name)
            partial = path.with_suffix(".part")
            # How far the person had got by themselves, in case what the tab filled in is taken out.
            own = data.get("own_until", before.get("own_until")) if asked or any("by" in n for n in notes) else None
            partial.write_text(json.dumps({
                "revision": current + 1, "reviewed_until": round(max(float(data["reviewed_until"]), 0.0), 3),
                "notes": sorted(notes, key=lambda n: n["time"]), "removed": sorted(removed, key=lambda r: r["time"]),
                "asked": sorted(asked, key=lambda n: n["time"]), **({} if own is None else {"own_until": own}),
            }, indent=1))
            partial.replace(path)
        return current + 1

    def read_prediction(self, name: str) -> list[dict]:
        path = self.prediction(name)
        return json.loads(path.read_text()) if path.exists() else []

    def state(self, name: str) -> dict:
        labels = self.read_labels(name)
        return {
            "name": name, "revision": labels["revision"], "removed": labels["removed"],
            "from_tab": sum(n.get("by") == "tab" for n in labels["notes"]) + len(labels["asked"]),
            "reviewed_until": labels["reviewed_until"],
            "notes": merge(self.read_prediction(name), labels),
        }

    def summary(self, name: str) -> dict:
        labels = self.read_labels(name)
        ready = self.ready(name)
        total = len(merge(self.read_prediction(name), labels)) if ready else 0
        return {"name": name, "ready": ready, "neck": self.neck(name).exists(), "proxy": self.proxy(name).exists(),
                "notes": total, "checked": len(labels["notes"]), "removed": len(labels["removed"]), "asked": len(labels["asked"])}

    # --- processing
    def find_neck(self, name: str) -> None:
        """Copy the neck position from a clip that already has one."""
        proxy = self.proxy(name)
        length = media.probe(proxy)["duration"]
        for time in (0.0, round(length / 2, 2)):
            target = cv2.cvtColor(fretboard.read_frame(proxy, time), cv2.COLOR_BGR2GRAY)
            best = None
            for other in self.names():
                if other == name or not self.neck(other).exists() or not self.proxy(other).exists():
                    continue
                width = target.shape[1]
                source = cv2.cvtColor(fretboard.read_frame(
                    self.proxy(other), json.loads(self.neck(other).read_text()).get("time", 0.0)), cv2.COLOR_BGR2GRAY)
                _, known = fretboard.load_calibration(self.neck(other), source.shape[1])
                found = fretboard.transfer(source, known, target)
                if found and (best is None or found[1] > best[1]):
                    best = found
                if best and best[1] >= 80:
                    break
            if best:
                fretboard.save_calibration(self.neck(name), best[0], width, time)
                return
        raise NeedsNeck

    def process(self, name: str, report=lambda stage, fraction: None) -> None:
        video, proxy = self.video(name), self.proxy(name)
        if not proxy.exists():
            media.make_proxy(video, proxy, lambda f: report("Converting", f))
        if not self.neck(name).exists():
            report("Finding the neck", 0)
            self.find_neck(name)
        report("Listening", 0)
        audio.listen(video)
        vision.analyse(proxy, self.neck(name), lambda f: report("Watching your hand", f))
        report("Writing tab", 0)
        self.write_tab(name)

    def evidence(self, name: str):
        sound = audio.listen(self.video(name))
        frames, lost = vision.analyse(self.proxy(name), self.neck(name))
        return sound, frames, lost

    def heard(self, name: str) -> list[audio.Note]:
        """The notes in the sound, each bend as one note."""
        sound = audio.listen(self.video(name))
        notes = audio.find_notes(sound)
        if "pitch" not in sound:
            return notes
        frames, _ = vision.analyse(self.proxy(name), self.neck(name))
        return techniques.bends(notes, sound["pitch"], frames, audio.faint_notes(sound), sound["pick"])

    def write_tab(self, name: str):
        """Decode with the current model. Quick once the clip has been processed."""
        sound, frames, _ = self.evidence(name)
        fitted = model.Model.load(self.model_path)
        notes, choices = model.transcribe(self.heard(name), sound, frames, fitted)
        partial = self.prediction(name).with_suffix(".part")
        render.write_json(partial, notes, choices, techniques.marks(notes, choices, sound["pitch"], frames, sound, fitted.technique))
        partial.replace(self.prediction(name))
        self.write_files(name)
        return notes, choices

    # --- rhythm and finished tab
    def rhythm_settings(self, name: str) -> dict:
        path = self.rhythm_path(name)
        return {"tempo": None, "bar_at": None, "full_chords": False, "beat": None, **(json.loads(path.read_text()) if path.exists() else {})}

    def set_rhythm(self, name: str, tempo: float | None, bar_at: float | None, full_chords: bool = False,
                   beat: str | None = None) -> None:
        """`beat` is whether to show "bars" or none ("free"); None leaves it to the program."""
        if tempo is not None and not 20 <= float(tempo) <= 320:
            raise ValueError("the tempo must be between 20 and 320 beats per minute")
        if bar_at is not None and not 0 <= float(bar_at) < 1e5:
            raise ValueError("the bar must start inside the clip")
        if beat not in (None, "bars", "free"):
            raise ValueError("the beat is either bars or free")
        if not self.sheet_paths(name)[0].exists():
            self.video(name)
        partial = self.rhythm_path(name).with_suffix(".part")
        partial.write_text(json.dumps({"tempo": tempo and float(tempo), "bar_at": None if bar_at is None else float(bar_at),
                                       "full_chords": bool(full_chords), "beat": beat}))
        partial.replace(self.rhythm_path(name))

    def sheet(self, name: str) -> tuple[list[render.Strike], rhythm.Rhythm]:
        """The tab as it now stands, corrections included, with its rhythm."""
        sound = audio.listen(self.video(name))
        heard = self.heard(name)
        shown = self.state(name)["notes"]
        # Heard start times are more exact than ones placed by hand.
        same = {i: heard[j] for j, i in match(
            [{"time": n["time"], "midi": n["midi"]} for n in shown], [{"time": h.onset, "midi": h.midi} for h in heard]).items()}
        notes = sorted(((same[i].onset, same[i].onset + same[i].duration, n) if i in same
                        else (n["time"], n["time"] + 0.5, n) for i, n in enumerate(shown)), key=lambda x: x[0])
        settings = self.rhythm_settings(name)
        return score.arrange(notes, settings["tempo"], settings["bar_at"], sound.get("clicks"))

    def shown(self, name: str) -> tuple[list[render.Strike], rhythm.Rhythm, dict[int, str]]:
        """The tab the way this clip is set to be shown, with chord names if they are filled in."""
        strikes, found = self.sheet(name)
        names: dict[int, str] = {}
        if self.rhythm_settings(name)["full_chords"]:
            strikes, names = chords.fill(strikes)
        return strikes, found, names

    def write_files(self, name: str) -> tuple[list[render.Strike], rhythm.Rhythm]:
        strikes, found, names = self.shown(name)
        text = f"{name}\nTempo {found.tempo:.0f}, 4/4, standard tuning\n\n{render.ascii_tab(strikes, names)}\n"
        self.prediction(name).with_suffix(".txt").write_text(text)
        render.write_guitar_pro(self.prediction(name).with_suffix(".gp5"), strikes, found.tempo, name)
        return strikes, found

    # --- filling in corrections from a tab
    def fill(self, name: str, data: bytes, filename: str = "", track: int | None = None) -> dict:
        """Settle whatever a tab and the recording agree on, and note down the rest as questions.

        What a person has checked or deleted stays as it is. Without `track`, the one that fits best is used.
        """
        tracks = tabfile.read(data, filename)
        if track is not None and not 0 <= track < len(tracks):
            raise ValueError("there is no such track in that tab")
        sound, frames, _ = self.evidence(name)
        heard = [n for n in self.heard(name) if theory.candidates(n.midi)]
        found = {i: align.align(t.notes, heard, sound["notes"], sound["pitch"], frames)
                 for i, t in enumerate(tracks) if track in (None, i)}
        found = {i: r for i, r in found.items() if r}
        if not found:
            raise ValueError("that tab does not match what was played here")
        best = max(found, key=lambda i: len(found[i].agreed) - len(found[i].questions) - len(found[i].extra))
        result = found[best]

        labels = self.read_labels(name)
        # Only what a person did counts as theirs: an earlier tab is replaced.
        own = [n for n in labels["notes"] if n.get("by") != "tab"]
        guess = {j: p for p in self.read_prediction(name) for j, n in enumerate(result.extra)
                 if p["midi"] == n.midi and abs(p["time"] - n.onset) <= MATCH}
        extra = []
        for j, n in enumerate(result.extra):
            p = guess.get(j)
            if p:  # what the program would not write anyway is no question
                extra.append({"time": p["time"], "string": p["string"], "fret": p["fret"], "how": p.get("how", ""), "why": "extra",
                              "origin": {"time": p["time"], "midi": p["midi"]}})

        def free(n: dict) -> bool:
            """Whether nobody has said anything about this note yet."""
            midis = {Position(x["string"], x["fret"]).midi() for x in (n, n.get("tab")) if x}
            return not any(abs(o["time"] - n["time"]) <= MATCH and (o["midi"] in midis or o["string"] == n["string"] and abs(o["time"] - n["time"]) < 0.05) for o in own) \
                and not any(abs(o["time"] - n["time"]) <= MATCH and o["midi"] in midis for o in labels["removed"])

        agreed = [{**n, "by": "tab"} for n in result.agreed if free(n)]
        asked = [n for n in [*result.questions, *extra] if free(n)]
        for n in agreed + asked:
            n["midi"] = Position(n["string"], n["fret"]).midi()
        until = labels.get("own_until", labels["reviewed_until"])
        merged = {**labels, "notes": own + agreed, "asked": asked, "reviewed_until": until, "own_until": until}
        first = next((n["time"] for n in merge(self.read_prediction(name), merged) if not n["checked"]), None)
        merged["reviewed_until"] = len(sound["peaks"]) * audio.FRAME if first is None else max(first - 0.05, 0.0)
        self.save_labels(name, merged)
        return {"tracks": [t.name for t in tracks], "track": best, "agreed": len(agreed), "asked": len(asked), "warning": tracks[best].warning,
                "start": round(result.start, 2), "end": round(result.end, 2)}

    def unfill(self, name: str) -> None:
        """Take out everything a tab put in, except what a person has dealt with since."""
        labels = self.read_labels(name)
        self.save_labels(name, {**labels, "notes": [n for n in labels["notes"] if n.get("by") != "tab"], "asked": [],
                                "reviewed_until": labels.get("own_until", labels["reviewed_until"])})

    # --- learning
    def example(self, name: str) -> model.Example | None:
        labels = self.read_labels(name)
        if not self.ready(name) or not (labels["notes"] or labels["removed"]):
            return None
        sound, frames, _ = self.evidence(name)
        notes = merge(self.read_prediction(name), labels)
        found = [n for n in self.heard(name) if theory.candidates(n.midi)]
        kept = labels["notes"]
        judged = match(kept + labels["removed"], [{"time": n.onset, "midi": n.midi} for n in found])
        order = sorted(judged)
        rows = model.filter_features(found, sound)[order]

        # Sounds that were passed over: a real note if a person added it there. This can only be
        # told where everything has been checked.
        faint, faint_rows = model.rescued(found, sound) if found else ([], np.zeros((0, len(model.FILTER_FEATURES))))
        known = [i for i, n in enumerate(faint) if n.onset <= labels["reviewed_until"]]
        added = match(kept, [{"time": n.onset, "midi": n.midi} for n in faint])

        # How notes were played, where a person has said so.
        placed = sorted((j, kept[i]) for j, i in judged.items() if i < len(kept) and found[j].midi == kept[i]["midi"])
        moves, possible, _ = techniques.features(
            [found[j] for j, _ in placed], [fusion.Choice(Position(n["string"], n["fret"]), 1.0) for _, n in placed], sound, sound["pitch"], frames)
        kinds = [techniques.kind(n.get("how", "")) for _, n in placed]
        told = [i for i, (_, n) in enumerate(placed) if "how" in n and possible[i, kinds[i]]]

        def end(note: dict) -> float:
            same = [f for f in found if f.midi == note["midi"] and abs(f.onset - note["time"]) <= MATCH]
            return max((f.onset + f.duration for f in same), default=note["time"])

        times, ends = [n["time"] for n in notes], [end(n) for n in notes]
        return model.Example(
            name, times,
            [model.position_features(n["time"], n["midi"], sound, frames, by_itself) for n, by_itself in zip(notes, model.alone(times, ends))],
            [Position(n["string"], n["fret"]) if n["checked"] else None for n in notes],
            rows, np.array([found[j].onset for j in order]), np.array([int(judged[j] < len(kept)) for j in order]),
            ends,
            faint_rows[known], np.array([faint[i].onset for i in known]), np.array([int(i in added) for i in known], dtype=int),
            moves[told], possible[told], np.array([found[placed[i][0]].onset for i in told]), np.array([kinds[i] for i in told], dtype=int),
        )

    @property
    def model_path(self) -> Path:
        """The model trained here, or else the one that comes with the program."""
        return self.own_model if self.own_model.exists() else model.SHIPPED

    def _start(self) -> model.Model:
        """What training starts from, and has to beat.

        That is the model that comes with the program, unless it was trained here: it has
        then seen these very clips, and testing against it would not be fair.
        """
        shipped = model.Model.load(model.SHIPPED)
        here = [self.own_model, *(self.trained / "history").glob("*.json")]
        if any(p.exists() and np.array_equal(model.Model.load(p).position, shipped.position) for p in here):
            return model.Model()
        return shipped

    def train(self, report=lambda stage, fraction: None) -> dict:
        ready = [n for n in self.names() if self.ready(n)]
        examples = []
        for i, name in enumerate(ready):
            report("Reading your corrections", i / max(len(ready), 1))
            examples.append(self.example(name))
        report("Learning", 0)
        start = self._start()
        fitted = model.train([e for e in examples if e], start.position, start.string_change)
        if self.own_model.exists():
            history = self.trained / "history"
            history.mkdir(exist_ok=True)
            os.replace(self.own_model, history / f"{len(list(history.iterdir())) + 1:03d}.json")
        fitted.save(self.own_model)
        for i, name in enumerate(ready):
            report("Updating every clip", i / len(ready))
            self.write_tab(name)
        return fitted.report
