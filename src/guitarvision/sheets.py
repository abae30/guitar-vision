"""Finished tabs, as the app shows them.

A live recording keeps the tab that was written while it was played, in sheets/NAME.json:

    {"notes": [...], "length": seconds, "recorded": when, "grid": the beat that was followed, or null}

Training and new analyses never touch that file. A second look at a recording is stored
beside it as a proposal until a person keeps or drops it. A clip that was uploaded has no
such file: its tab is the one in the workshop. Corrections made there always come first.
"""

import json
import os
from datetime import datetime
from pathlib import Path

from guitarvision import media, score
from guitarvision.library import Library, match, merge

STEADY = 0.7  # share of notes on the beat above which a tab is shown in bars unasked


def _write(path: Path, data: dict) -> None:
    partial = path.with_suffix(".part")
    partial.write_text(json.dumps(data))
    partial.replace(path)


def save(library: Library, name: str, notes: list[dict], length: float, grid: dict | None) -> None:
    _write(library.sheet_paths(name)[0], {
        "notes": notes, "length": round(length, 2), "recorded": datetime.now().isoformat(timespec="seconds"), "grid": grid})


def read(library: Library, name: str) -> dict | None:
    path = library.sheet_paths(name)[0]
    return json.loads(path.read_text()) if path.exists() else None


def names(library: Library) -> list[str]:
    """Everything with a tab or a video, newest first."""
    videos = library.names()
    waiting = [p.stem for p in library.sheets.glob("*.json") if not p.stem.endswith((".previous", ".proposal")) and p.stem not in videos]
    return sorted(waiting, key=lambda n: library.sheet_paths(n)[0].stat().st_mtime, reverse=True) + videos


def _notes(library: Library, name: str, notes: list[dict] | None) -> list[dict]:
    """With corrections from the workshop."""
    if notes is None:
        return library.state(name)["notes"]
    labels = library.read_labels(name)
    return merge(notes, labels) if labels["notes"] or labels["removed"] else notes


# --- a second look
def propose(library: Library, name: str) -> None:
    """Offer the full analysis as the new tab."""
    _write(library.sheet_paths(name)[2], {"notes": library.read_prediction(name)})


def keep(library: Library, name: str) -> None:
    now, before, new = library.sheet_paths(name)
    if not new.exists():
        raise ValueError("there is no new version")
    data = {**json.loads(now.read_text()), "notes": json.loads(new.read_text())["notes"]}
    _write(before, json.loads(now.read_text()))
    _write(now, data)
    new.unlink()


def drop(library: Library, name: str) -> None:
    library.sheet_paths(name)[2].unlink(missing_ok=True)


def go_back(library: Library, name: str) -> None:
    """Swap with the version before."""
    now, before, _ = library.sheet_paths(name)
    if not before.exists():
        raise ValueError("there is no earlier version")
    swap = now.with_suffix(".swap")
    os.replace(now, swap)
    os.replace(before, now)
    os.replace(swap, before)


def compare(old: list[dict], new: list[dict]) -> tuple[list[dict], dict[str, int]]:
    """Both versions in one tab, every difference marked "added", "moved" or "gone"."""
    pairs = match(old, new)  # new -> old
    result, count = [], {"added": 0, "moved": 0, "gone": 0}
    lost = [n for i, n in enumerate(old) if i not in set(pairs.values())]
    for j, n in enumerate(new):
        mark = ""
        if j in pairs:
            was = old[pairs[j]]
            if (was["string"], was["fret"], was.get("how") or "") != (n["string"], n["fret"], n.get("how") or ""):
                mark = "moved"
        else:
            # Another pitch at the same moment on the same string took its place.
            was = next((o for o in lost if o["string"] == n["string"] and abs(o["time"] - n["time"]) < 0.08), None)
            mark = "moved" if was else "added"
            if was:
                lost.remove(was)
        if mark:
            count[mark] += 1
        result.append({**n, "mark": mark} if mark else n)
    count["gone"] = len(lost)
    return sorted(result + [{**n, "mark": "gone"} for n in lost], key=lambda n: n["time"]), count


# --- what the page shows
def view(library: Library, name: str, proposal: bool = False) -> dict:
    now, before, new = library.sheet_paths(name)
    data = read(library, name)
    if data is None and not library.ready(name):
        library.video(name)  # complains if there is no such clip
        return {"name": name, "ready": False}
    notes = _notes(library, name, data and data["notes"])
    changes = None
    if new.exists():
        offered, changes = compare(notes, _notes(library, name, json.loads(new.read_text())["notes"]))
        if proposal:
            notes = offered
    settings = library.rhythm_settings(name)
    grid = data and data.get("grid")
    if grid and settings["tempo"] is None and settings["bar_at"] is None:
        strikes, tempo, steady = score.on_beat(score.timed(notes), grid), grid["tempo"], True
        beats = score.beat_times(grid)
    elif data is None:
        strikes, found = library.sheet(name)
        beats = [[at, 4 * i] for i, at in enumerate(found.beats)]
        tempo, steady = found.tempo, found.metronome or found.fit >= STEADY
    else:
        strikes, found = score.arrange(score.timed(notes), settings["tempo"], settings["bar_at"])
        beats = [[at, 4 * i] for i, at in enumerate(found.beats)]
        tempo, steady = found.tempo, found.fit >= STEADY
    beat = settings["beat"] or ("bars" if steady or settings["tempo"] else "free")
    drawn = score.bars(strikes, tempo, beats=beats) if beat == "bars" else score.free(score.timed(notes))
    return {"name": name, "ready": True, "beat": beat, "tempo": round(tempo), "set": settings["tempo"], "score": drawn, "notes": len(notes),
            "live": data is not None, "changes": changes, "earlier": before.exists()}


_known: dict[tuple, dict] = {}


def summary(library: Library, name: str) -> dict:
    """What the list of recordings says about one of them. Remembered until its files change."""
    files = [*library.sheet_paths(name), library.prediction(name), library.label_path(name), library.neck(name), library.proxy(name)]
    key = (library.root, name, *(p.stat().st_mtime_ns if p.exists() else 0 for p in files))
    if key not in _known:
        data = read(library, name)
        ready = data is not None or library.ready(name)
        notes = _notes(library, name, data and data["notes"]) if ready else []
        if data:
            length, when = data["length"], data["recorded"]
        else:
            video = library.video(name)
            made = video.stat()
            when = datetime.fromtimestamp(getattr(made, "st_birthtime", made.st_mtime)).isoformat(timespec="seconds")
            try:
                length = media.probe(video)["duration"]
            except RuntimeError:
                length = 0
        found = [c["chord"] for c in score.free(score.timed(notes))["columns"] if "chord" in c]
        _known[key] = {"name": name, "ready": ready, "live": data is not None, "length": round(length, 1), "recorded": when,
                       "notes": len(notes), "chords": list(dict.fromkeys(found))}
    return _known[key]
