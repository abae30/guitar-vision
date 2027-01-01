"""Compare predicted notes with hand-checked labels.

Notes are {"time", "string", "fret"} with string 0 = low E. A labels file is a list
of them, or {"notes": [...], "reviewed_until": seconds} as saved by the review
page, in which case only the reviewed part of the clip is scored.
"""

import json
from pathlib import Path

from guitarvision.theory import Position


def score(predicted: list[dict], truth: list[dict], tolerance: float = 0.1) -> dict:
    """A note is detected if pitch matches within `tolerance` seconds.

    Position accuracy is measured over detected notes only.
    """
    unused = list(predicted)
    detected = correct = 0
    for label in truth:
        pitch = Position(label["string"], label["fret"]).midi()
        near = [
            p for p in unused
            if abs(p["time"] - label["time"]) <= tolerance
            and Position(p["string"], p["fret"]).midi() == pitch
        ]
        if not near:
            continue
        match = min(near, key=lambda p: abs(p["time"] - label["time"]))
        unused.remove(match)
        detected += 1
        correct += (match["string"], match["fret"]) == (label["string"], label["fret"])
    precision = detected / len(predicted) if predicted else 0.0
    recall = detected / len(truth) if truth else 0.0
    return {
        "labelled": len(truth),
        "predicted": len(predicted),
        "note_f1": 2 * precision * recall / (precision + recall) if detected else 0.0,
        "position_accuracy": correct / detected if detected else 0.0,
    }


def score_files(predicted: Path, truth: Path) -> dict:
    found, labels = json.loads(predicted.read_text()), json.loads(truth.read_text())
    if isinstance(labels, dict):
        end = labels["reviewed_until"]
        if end <= 0:
            raise ValueError("nothing marked as checked yet: press `c` in the review page")
        labels = [n for n in labels["notes"] if n["time"] <= end]
        found = [n for n in found if n["time"] <= end]
    return score(found, labels)
