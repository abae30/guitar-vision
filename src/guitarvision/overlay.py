"""Draw the tracked neck, fingertips and current note onto the video."""

import subprocess
from pathlib import Path

import cv2
import numpy as np

from guitarvision import fretboard
from guitarvision.audio import Note
from guitarvision.fusion import Choice
from guitarvision.render import LABELS
from guitarvision.theory import note_name
from guitarvision.media import PROXY_FPS
from guitarvision.vision import Frame

GREEN, YELLOW, RED, WHITE = (0, 220, 0), (0, 220, 255), (0, 0, 255), (255, 255, 255)


def draw(image: np.ndarray, frame: Frame, note: Note | None, choice: Choice | None) -> None:
    h = frame.homography
    for n in range(fretboard.LAST_FRET + 1):
        x = fretboard.fret_x(n)
        half = fretboard.board_width(x) / 2
        a, b = fretboard.project(h, [(x, -half), (x, half)]).astype(int)
        cv2.line(image, a, b, GREEN, 1, cv2.LINE_AA)
    for string in range(6):
        ends = [(fretboard.fret_x(n), fretboard.string_y(string, fretboard.fret_x(n))) for n in (0, fretboard.LAST_FRET)]
        a, b = fretboard.project(h, ends).astype(int)
        cv2.line(image, a, b, GREEN, 1, cv2.LINE_AA)
    if frame.fingers is not None:
        for point in fretboard.project(h, frame.fingers).astype(int):
            cv2.circle(image, point, 6, YELLOW, 2, cv2.LINE_AA)
    if note is None:
        return
    p = choice.position
    spot = fretboard.press_point(p.string, p.fret) if p.fret else (0.0, fretboard.string_y(p.string, 0.0))
    cv2.circle(image, fretboard.project(h, [spot])[0].astype(int), 11, RED, -1, cv2.LINE_AA)
    text = f"{note_name(note.midi)}  {LABELS[p.string]} string, fret {p.fret}  ({choice.confidence:.0%})"
    cv2.putText(image, text, (40, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 0, 0), 7, cv2.LINE_AA)
    cv2.putText(image, text, (40, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.6, WHITE, 3, cv2.LINE_AA)


def write_video(video: Path, out: Path, frames: list[Frame], notes: list[Note],
                choices: list[Choice]) -> None:
    capture = cv2.VideoCapture(str(video))
    silent = out.with_suffix(".silent.mp4")
    writer = None
    for frame in frames:
        ok, image = capture.read()
        if not ok:
            break
        playing = [i for i, n in enumerate(notes) if n.onset <= frame.time <= n.onset + max(n.duration, 0.25)]
        current = playing[-1] if playing else None
        draw(image, frame, None if current is None else notes[current],
             None if current is None else choices[current])
        if writer is None:
            size = (image.shape[1], image.shape[0])
            writer = cv2.VideoWriter(str(silent), cv2.VideoWriter_fourcc(*"mp4v"), PROXY_FPS, size)
        writer.write(image)
    capture.release()
    if writer is None:
        raise RuntimeError(f"no frames read from {video}")
    writer.release()
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-i", str(silent), "-i", str(video),
         "-map", "0:v", "-map", "1:a:0", "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p",
         "-c:a", "aac", "-shortest", str(out)],
        check=True,
    )
    silent.unlink()
