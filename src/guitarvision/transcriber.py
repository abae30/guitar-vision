"""Turn sound and hand positions into notes while they are still arriving.

Everything here works on what has been heard so far. A note is shown as soon as a
little sound has followed it, looked at again with more sound around it, and left
alone once it is a few seconds old. There are no threads or clocks in here, so the
same code can be run on a saved clip and scored; `live.py` feeds it from a camera.
"""

import librosa
import numpy as np

from guitarvision import audio, model, polynet, techniques
from guitarvision.audio import FRAME, HOP, PITCH_HOP
from guitarvision.media import SAMPLE_RATE

FRESH = 150  # frames of sound in a quick look
RENEW = 50  # of those, how many of the newest to believe
WIDE = 500  # frames of sound in a second look
MARGIN = 150  # frames at each end of a second look that lack context
AGAIN = 100  # frames between second looks
WAIT = 10  # frames that must follow a note before it is shown
CONTEXT = 12.0  # seconds of playing considered at once
SETTLED = 4.0  # seconds after which a note is left alone
RINGING = 0.3  # how much longer a note that sounds right now is taken to last
PITCH_PIECE = 0.9  # seconds of sound per piece of pitch line
PITCH_EDGE = 0.05  # seconds at its end that may still change


class Track:
    """An array that grows at the end and may be corrected near it."""

    def __init__(self, *shape: int, fill: float = 0.0):
        self.fill, self.length = fill, 0
        self._data = np.full((4096, *shape), fill, dtype=np.float32)

    def write(self, start: int, values: np.ndarray) -> None:
        if start < 0:
            start, values = 0, values[-start:]
        end = start + len(values)
        if end > len(self._data):
            grown = np.full((max(end, 2 * len(self._data)), *self._data.shape[1:]), self.fill, dtype=np.float32)
            grown[:self.length] = self._data[:self.length]
            self._data = grown
        self._data[start:end] = values
        self.length = max(self.length, end)

    def __getitem__(self, part) -> np.ndarray:
        return self._data[:self.length][part]


class Transcriber:
    def __init__(self, ears: polynet.Quick, fitted: model.Model, wait: int = WAIT):
        self.ears, self.model, self.wait = ears, fitted, wait
        self.samples = Track()
        self.onset, self.frame, self.velocity = (Track(polynet.KEYS) for _ in range(3))
        self.pick, self.loudness, self.brightness = Track(), Track(), Track()
        self.pitch = Track(fill=np.nan)
        self.frames: list = []  # vision.Frame, one per video frame
        self.kept: list[dict] = []  # notes that will not change any more
        self.settled = 0.0  # up to when
        self.renewed = 0

    # --- sound
    def hear(self, samples: np.ndarray) -> None:
        self.samples.write(self.samples.length, samples)

    def _window(self, end: int, size: int) -> np.ndarray:
        """The sound of `size` frames up to frame `end`, silent before the beginning."""
        piece = self.samples[max(end - size, 0) * HOP:end * HOP]
        return np.pad(piece, (size * HOP - len(piece), 0))

    def _look(self, end: int, size: int, *parts: tuple[int, int]) -> None:
        """Listen to a window and believe some stretches of it, given as (first, last) frame."""
        for track, found in zip((self.onset, self.frame, self.velocity), self.ears(self._window(end, size))):
            for first, last in parts:
                track.write(end - size + first, found[first:last])

    def listen(self) -> None:
        """Take in the sound that has arrived since the last time."""
        end = self.samples.length // HOP
        if end < 10 or end <= self.onset.length:
            return
        new = end - self.onset.length
        if end - self.renewed >= AGAIN:
            self.renewed = end
            size = max(WIDE, new + RENEW)
            self._look(end, size, (size - WIDE + MARGIN, size - MARGIN), (size - max(RENEW, new), size))
        else:
            size = max(FRESH, new + RENEW)
            self._look(end, size, (size - max(RENEW, new), size))
        self._measure(end, max(new, 10))

    def _measure(self, end: int, count: int) -> None:
        size = count + 12
        piece = self._window(end, size)
        rms = librosa.feature.rms(y=piece, frame_length=1024, hop_length=HOP)[0]
        found = (
            (self.pick, audio.pick_sound(piece)),
            (self.loudness, librosa.amplitude_to_db(rms, ref=1.0, top_db=None)),
            (self.brightness, librosa.feature.spectral_centroid(y=piece, sr=SAMPLE_RATE, n_fft=1024, hop_length=HOP)[0]),
        )
        for track, values in found:
            track.write(end - size + 6, values[6:size])

    # The pitch line is slow to compute, so it can be worked out elsewhere.
    def pitch_piece(self) -> tuple[int, np.ndarray]:
        """The next sound the pitch line needs: (its first sample, samples)."""
        length = int(PITCH_PIECE * SAMPLE_RATE)
        done = max(self.pitch.length * PITCH_HOP - length // 3, 0)
        start = max(self.samples.length - length, 0)
        start = min(start, done) // PITCH_HOP * PITCH_HOP  # never leave a gap
        return start, self.samples[start:].copy()

    def set_pitch(self, start: int, line: np.ndarray) -> None:
        first = start // PITCH_HOP
        lead = 0 if first == 0 else 20  # its first tenth of a second lacks context
        self.pitch.write(first + lead, line[lead:len(line) - int(PITCH_EDGE / audio.PITCH_STEP)])

    def _ring(self, rows: np.ndarray) -> np.ndarray:
        if not len(rows):
            return np.zeros(0)
        first = max(int((rows[0, 0] - 0.1) * SAMPLE_RATE), 0)
        return audio.ring(self.samples[first:], rows, first / SAMPLE_RATE)

    # --- notes
    def notes(self) -> list[dict]:
        """Every note so far. Those before `self.settled` never change again."""
        now = self.onset.length * FRAME
        edge = self.onset.length - self.wait
        first = max(int((min(now - CONTEXT, self.settled - 1.0)) / FRAME), 0)
        if edge - first < 8:
            return self.kept
        rows = audio.pick_notes(*(t[first:edge] for t in (self.onset, self.frame, self.velocity)))
        rows = rows[rows[:, 0] > 0.1] if first else rows  # what began before the cut looks like a start
        rows[:, 0] += first * FRAME
        rows[rows[:, 0] + rows[:, 1] > (edge - 4) * FRAME, 1] += RINGING
        sound = {"notes": rows, "pick": self.pick[:], "loudness": self.loudness[:], "brightness": self.brightness[:],
                 "ring": self._ring(rows)}
        pitch, frames = self.pitch[:], self.frames
        found = audio.find_notes(sound, live=True)
        if len(pitch):
            found = techniques.bends(found, pitch, frames, audio.faint_notes(sound), sound["pick"])
        placed, choices = model.transcribe(found, sound, frames, self.model)
        hows = techniques.marks(placed, choices, pitch, frames, sound, self.model.technique)
        recent = [
            {"time": round(n.onset, 3), "duration": round(n.duration, 2), "midi": n.midi, "string": c.position.string,
             "fret": c.position.fret, "how": how, "confidence": round(c.confidence, 2)}
            for n, c, how in zip(placed, choices, hows) if n.onset >= self.settled
        ]
        self._settle(recent, now)
        return self.kept + [n for n in recent if n["time"] >= self.settled]

    def _settle(self, recent: list[dict], now: float) -> None:
        """Fix the oldest notes, cutting in a pause so no note is lost or doubled."""
        until = now - SETTLED
        if until - self.settled < 1.0:
            return
        times = [self.settled, *(n["time"] for n in recent if n["time"] < until), until]
        gaps = [(b - a, (a + b) / 2) for a, b in zip(times, times[1:]) if (a + b) / 2 > self.settled]
        cut = max(gaps[-6:])[1]
        self.kept = self.kept + [n for n in recent if n["time"] < cut]
        self.settled = cut
