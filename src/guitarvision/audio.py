"""Find the notes in a recording: when each starts, how long it rings, its pitch."""

from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

import librosa
import numpy as np

from guitarvision import metronome, polynet
from guitarvision.cache import cached
from guitarvision.fusion import ROLL, strikes, strum_at
from guitarvision.media import SAMPLE_RATE, load_audio
from guitarvision.theory import MAX_FRET, STANDARD_TUNING

HOP = polynet.HOP
FRAME = HOP / SAMPLE_RATE  # 10 ms
FAINT = 0.05  # weakest attack worth remembering
CLEAR = 0.35  # attack needed to count as a note
IN_STRUM = 0.15  # attack needed inside a strum, where strings mask each other
SAME_CHORD = 3  # how many strums either way may be the same chord
SOUNDING = 0.1  # activation below which a note has stopped
PICKED = 2.5  # rise in treble, in dB per 10 ms, that a pick hitting a string makes at least
PITCH_HOP = 80
PITCH_STEP = PITCH_HOP / SAMPLE_RATE  # 5 ms
OVERTONES = (12, 19, 24)  # semitones above a string where it also sounds by itself
WEAK = 0.4  # a real string rings more clearly than this in at least one strum of its chord
SOFT = 0.35  # the same for how it usually starts, which says more when little sound has followed
RING = (0.04, 0.2, 0.55)  # where after its start a note's overtones are measured: from, to at least, to at most, in seconds
RANGE = (STANDARD_TUNING[0], STANDARD_TUNING[-1] + MAX_FRET)


@dataclass(frozen=True)
class Note:
    onset: float  # seconds
    duration: float
    midi: int
    attack: float = 1.0  # how sure the network is that a note starts here, 0..1
    held: float = 1.0  # how clearly the pitch sounds afterwards
    velocity: float = 0.5
    bend: str = ""  # "b2" or "r2" if the string is bent, see techniques.py


@lru_cache(maxsize=1)
def _networks() -> list[polynet.PolyNet]:
    return [polynet.load(polynet.weights_path(name)) for name in polynet.WEIGHTS]


def hear(samples: np.ndarray) -> list[np.ndarray]:
    """Onset, frame and velocity activations, averaged over the networks."""
    heard = [polynet.activations(net, samples) for net in _networks()]
    return [np.mean(same, axis=0) for same in zip(*heard)]


def pick_notes(onset: np.ndarray, frame: np.ndarray, velocity: np.ndarray) -> np.ndarray:
    """Rows of (onset s, duration s, midi, attack, held, velocity) from activations."""
    rows = []
    # Two empty frames around the clip, so a peak on its first frame counts.
    onset, frame, velocity = (np.pad(a, ((2, 2), (0, 0))) for a in (onset, frame, velocity))
    length = len(onset)
    for midi in range(RANGE[0], RANGE[1] + 1):
        x, sounding = onset[:, midi - polynet.LOWEST], frame[:, midi - polynet.LOWEST]
        starts = [n for n in (np.flatnonzero(x[2:length - 2] >= FAINT) + 2).tolist()
                  if x[n - 2] <= x[n - 1] <= x[n] >= x[n + 1] >= x[n + 2] and x[n] > x[n + 2]
                  and (sounding[n:n + 6].max() > SOUNDING if x[n] >= CLEAR else sounding[n:n + 30].max() > SOUNDING / 2)]
        for i, n in enumerate(starts):
            if i and n - starts[i - 1] <= 2:
                continue  # a flat-topped peak
            stop = starts[i + 1] if i + 1 < len(starts) else length
            end = n + 3
            while end < stop and sounding[end:end + 3].max() > SOUNDING:
                end += 1
            # The peak's lean gives the start more finely than one frame.
            left, middle, right = x[n - 1], x[n], x[n + 1]
            slope = middle - min(left, right)
            shift = (right - left) / slope / 2 if slope > 1e-6 else 0.0
            rows.append(((n - 2 + shift) * FRAME, (end - n) * FRAME, midi, middle,
                         sounding[n:min(n + 10, length - 2)].mean(), velocity[n, midi - polynet.LOWEST]))
    return np.array(sorted(rows), dtype=float).reshape(-1, 6)


def pick_sound(samples: np.ndarray) -> np.ndarray:
    """How sharply the treble rises in each frame: high when a string is picked."""
    treble = librosa.power_to_db(librosa.feature.melspectrogram(
        y=samples, sr=SAMPLE_RATE, n_fft=512, hop_length=HOP, n_mels=80, fmin=1000, fmax=7600) + 1e-8, top_db=None)
    return np.pad(np.maximum(np.diff(treble, axis=1), 0).mean(axis=0), (1, 0))


def measure(samples: np.ndarray) -> dict[str, np.ndarray]:
    """Everything later steps need to know about the sound."""
    if len(samples) < SAMPLE_RATE // 10 or not np.any(samples):
        empty = np.zeros(0)
        return {**{k: empty for k in ("loudness", "brightness", "peaks", "pick", "clicks")}, "notes": np.zeros((0, 6))}
    rms = librosa.feature.rms(y=samples, frame_length=1024, hop_length=HOP)[0]
    size = -(-len(samples) // HOP) * HOP
    return {
        "notes": pick_notes(*hear(samples)),
        "pick": pick_sound(samples),
        "clicks": metronome.find(samples),
        "loudness": librosa.amplitude_to_db(rms, ref=1.0, top_db=None),
        "brightness": librosa.feature.spectral_centroid(y=samples, sr=SAMPLE_RATE, n_fft=1024, hop_length=HOP)[0],
        "peaks": np.abs(np.pad(samples, (0, size - len(samples)))).reshape(-1, HOP).max(axis=1),
    }


def ring(samples: np.ndarray, rows: np.ndarray, start: float = 0.0) -> np.ndarray:
    """How strongly the high overtones of each note in `rows` ring, about -2 to 2. 0 also means unknown.

    A finger damps them, so an open string has far more than the same pitch fretted.
    `start` is the time of the first sample. Only means something for a note that sounds alone.
    """
    clear = np.sort(rows[rows[:, 3] >= CLEAR, 0])
    size = 16384
    window = {}
    result = np.zeros(len(rows))
    for i, (onset, duration, midi) in enumerate(rows[:, :3]):
        after = clear[clear > onset + 0.03]
        length = min(after[0] - onset if len(after) else np.inf, duration)
        first = int((onset - start + RING[0]) * SAMPLE_RATE)
        last = int((onset - start + np.clip(length, *RING[1:])) * SAMPLE_RATE)
        if first < 0 or last > len(samples):
            continue  # not all of it has been heard yet
        piece = samples[first:last]
        if len(piece) not in window:
            window[len(piece)] = np.hanning(len(piece))
        level = 20 * np.log10(np.abs(np.fft.rfft(piece * window[len(piece)], size)) + 1e-9)

        def strongest(frequency: float, cents: float) -> int | None:
            a, b = (int(frequency * 2 ** (c / 1200) * size / SAMPLE_RATE) for c in (-cents, cents))
            return a + int(level[a:b + 2].argmax()) if b + 2 < len(level) else None

        root = strongest(440 * 2 ** ((midi - 69) / 12), 60)
        if not root:
            continue
        found = [strongest(root * SAMPLE_RATE / size * k, 30) for k in range(1, 10)]
        high = [level[k] for k in found[4:] if k]
        if len(high) >= 3:
            result[i] = np.clip((np.mean(high) - max(level[k] for k in found[:3]) + 27) / 10, -2, 2)
    return result


def contour(samples: np.ndarray) -> np.ndarray:
    """Pitch (MIDI, with fractions) every 5 ms, nan where unclear. One note at a time."""
    if len(samples) < SAMPLE_RATE // 4 or not np.any(samples):
        return np.full(len(samples) // PITCH_HOP + 1, np.nan)
    pitch, _, _ = librosa.pyin(samples, fmin=78, fmax=1300, sr=SAMPLE_RATE, frame_length=640, hop_length=PITCH_HOP,
                               resolution=0.1, max_transition_rate=200)
    return 69 + 12 * np.log2(pitch / 440)


def listen(video: Path) -> dict[str, np.ndarray]:
    """`measure` for a video file, saved so it only runs once."""
    # The pitch line is stored apart, so changing one does not mean waiting for both.
    pitch = cached(video, "pitch", "1", lambda: {"pitch": contour(load_audio(video))})
    inputs = f"9|{polynet.WEIGHTS}|{FAINT}|{SOUNDING}|{RANGE}"
    sound = cached(video, "sound", inputs, lambda: measure(load_audio(video)))
    # So are the overtones, which came later.
    rings = cached(video, "ring", f"1|{RING}|{CLEAR}|{inputs}", lambda: {"ring": ring(load_audio(video), sound["notes"])})
    return {**sound, **rings, **pitch}


def faint_notes(sound: dict[str, np.ndarray]) -> list[Note]:
    """Sounds too weak to count as notes on their own."""
    return [Note(max(float(n[0]), 0.0), float(n[1]), int(n[2]), *map(float, n[3:6]))
            for n in sound["notes"] if IN_STRUM <= n[3] < CLEAR]


def overlooked(sound: dict[str, np.ndarray], found: list[Note]) -> list[Note]:
    """Every sound that was not taken for a note, however faint."""
    have = {}
    for n in found:
        have.setdefault(n.midi, []).append(n.onset)
    return [Note(max(float(r[0]), 0.0), float(r[1]), int(r[2]), *map(float, r[3:6])) for r in sound["notes"]
            if r[3] < CLEAR and not any(abs(r[0] - t) < 0.1 for t in have.get(int(r[2]), ()))]


def find_notes(sound: dict[str, np.ndarray], live: bool = False) -> list[Note]:
    """Every clear note, plus fainter ones that belong to a strum.

    `live` is for sound that is still arriving, where overtones seem to ring louder.
    """
    heard = [
        Note(max(float(onset), 0.0), float(duration), int(midi), float(attack), float(held), float(velocity))
        for onset, duration, midi, attack, held, velocity in sound["notes"] if attack >= IN_STRUM
    ]
    notes, i = [], 0
    while i < len(heard):
        strum = _strum(heard, i)
        if strum:
            notes += strum
            last = strum[-1].onset
            pitches = {n.midi for n in strum}
            i += 1
            while i < len(heard) and heard[i].onset <= last + ROLL:
                # Heard again as the strum ends: one string, not two.
                if heard[i].onset > last and heard[i].midi not in pitches:
                    break
                i += 1
        else:
            if heard[i].attack >= CLEAR:
                notes.append(heard[i])
            i += 1
    notes = _without_ghosts(_repeat_chords(notes, sound["notes"]), live)
    return _join_unpicked(notes, sound["pick"]) if "pick" in sound else notes


def _repeat_chords(notes: list[Note], rows: np.ndarray) -> list[Note]:
    """When a chord is strummed again, accept its strings even where they are faint."""
    chords = [[notes[i] for i in g] for g in strikes(
        [n.onset for n in notes], [n.midi for n in notes], [n.onset + n.duration for n in notes]) if len(g) >= 2]
    added = []
    for i, chord in enumerate(chords):
        have, start, end = {n.midi for n in chord}, chord[0].onset, chord[-1].onset
        nearby = set()
        for other in chords[max(i - SAME_CHORD, 0):i] + chords[i + 1:i + 1 + SAME_CHORD]:
            pitches = {n.midi for n in other}
            # The same chord: at least two notes in common and most of the smaller one.
            if len(have & pitches) >= max(2, 0.6 * min(len(have), len(pitches))) and abs(other[0].onset - start) < 3:
                nearby |= pitches
        for onset, duration, midi, attack, held, velocity in rows:
            if (start - 0.05 <= onset <= end + 0.05 and int(midi) in nearby - have and held >= 0.2
                    and len(have) < 6):
                have.add(int(midi))
                added.append(Note(float(onset), float(duration), int(midi), float(attack), float(held), float(velocity)))
    return sorted(notes + added, key=lambda n: (n.onset, n.midi))


def _without_ghosts(notes: list[Note], live: bool) -> list[Note]:
    """Drop overtones of a chord that were taken for one more string.

    A string an octave up can sound weak in one strum, but an overtone is weak in all.
    """
    kept = []
    for i, n in enumerate(notes):
        near = [m for m in notes[max(i - 12, 0):i + 13] if m is not n and abs(m.onset - n.onset) < 0.08]
        same = [m for m in notes if m.midi == n.midi and abs(m.onset - n.onset) < 3]
        if live:
            # Overtones ring louder while little sound has followed, so strength alone cannot
            # tell. They stand out on power chords, which are only a root and its fifth.
            clear = [m for m in near if m.attack > max(SOFT, n.attack)]
            ghost = (len(clear) >= 2 and _is_power_chord({m.midi for m in clear})
                     and any(n.midi - m.midi in (*OVERTONES, 16, 28) for m in clear)
                     and np.median([m.attack for m in same]) < SOFT)
        else:
            ghost = (len(near) >= 2 and any(n.midi - m.midi in OVERTONES for m in near)
                     and max(m.held for m in same) < WEAK)
        if not ghost:
            kept.append(n)
    return kept


def _is_power_chord(pitches: set[int]) -> bool:
    return any(all((p - root) % 12 in (0, 7) for p in pitches) for root in pitches)


def _join_unpicked(notes: list[Note], pick: np.ndarray) -> list[Note]:
    """A ringing note that seems to start again without a pick sound just goes on ringing."""
    kept: list[Note] = []
    for n in notes:
        at = int(n.onset / FRAME)
        before = next((i for i in range(len(kept) - 1, -1, -1) if kept[i].midi == n.midi), None)
        if (before is not None and kept[before].onset + kept[before].duration >= n.onset - 0.03
                and pick[max(at - 7, 0):at + 5].max(initial=0) < PICKED):
            kept[before] = replace(kept[before], duration=n.onset + n.duration - kept[before].onset)
        else:
            kept.append(n)
    return kept


def _strum(heard: list[Note], start: int) -> list[Note]:
    seen, rest = set(), []
    for n in heard[start:start + 24]:
        if n.midi not in seen:
            seen.add(n.midi)
            rest.append(n)
    group = strum_at(0, [n.onset for n in rest], [n.midi for n in rest], [n.onset + n.duration for n in rest])
    strum = [rest[i] for i in group]
    # Real chords have some clear notes; a cluster of faint ones is noise.
    return strum if len(strum) >= 4 and sum(n.attack >= CLEAR for n in strum) >= 2 and strum[0].attack >= CLEAR else []


def detect_notes(samples: np.ndarray) -> list[Note]:
    return find_notes(measure(samples))
