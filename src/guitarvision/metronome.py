"""Find a metronome in a recording."""

import librosa
import numpy as np

from guitarvision.media import SAMPLE_RATE

HOP = 160  # 10 ms
LOUD = (30.0, 36.0, 42.0, 48.0)  # dB the 3-8 kHz range must jump by; picking a string usually stays under
SLOWEST, FASTEST = 38, 245  # clicks per minute
EXACT = 0.02  # seconds a click may be off, given that a machine plays them


def find(samples: np.ndarray) -> np.ndarray:
    """Times of the clicks in seconds; empty if no metronome is heard."""
    none = np.zeros(0)
    if len(samples) < 4 * SAMPLE_RATE:
        return none
    spectrum = np.abs(librosa.stft(samples, n_fft=512, hop_length=HOP))
    treble = 20 * np.log10(spectrum[librosa.fft_frequencies(sr=SAMPLE_RATE, n_fft=512) >= 3000].mean(axis=0) + 1e-5)
    rise = np.array([treble[i:i + 3].max() - np.median(treble[max(i - 8, 0):max(i - 2, 1)]) for i in range(len(treble))])
    for loud in LOUD:  # the louder the picking, the higher the bar that leaves only clicks
        clicks = _steady(rise, loud)
        if len(clicks):
            return clicks[(clicks >= 0) & (clicks < len(samples) / SAMPLE_RATE)]
    return none


def _steady(rise: np.ndarray, loud: float) -> np.ndarray:
    """A steady pulse made of the jumps above `loud`, if they form one."""
    none = np.zeros(0)
    peaks = [i for i in range(len(rise)) if rise[i] > loud and rise[i] == rise[max(i - 9, 0):i + 10].max()]
    times = np.array([i for k, i in enumerate(peaks) if not k or i - peaks[k - 1] > 9]) * HOP / SAMPLE_RATE
    if len(times) < 6:
        return none
    # Try the gaps that occur, and keep the steady pulse that explains most clicks.
    best = None
    for start in range(len(times)):
        for other in range(start + 1, min(start + 4, len(times))):
            period = times[other] - times[start]
            if not 60 / FASTEST <= period <= 60 / SLOWEST:
                continue
            offset = times[start]
            for _ in range(4):
                beat = np.round((times - offset) / period)
                on = np.abs(times - offset - beat * period) < EXACT
                if len(set(beat[on])) < 6:
                    break
                period, offset = np.polyfit(beat[on], times[on], 1)
            else:
                hits = len(set(beat[on]))
                if best is None or hits > best[0]:
                    best = hits, period, offset, beat[on]
    if best is None:
        return none
    hits, period, offset, beat = best
    expected = beat.max() - beat.min() + 1
    covered = expected * period > 0.6 * len(rise) * HOP / SAMPLE_RATE
    # Nearly every beat must have a click, and there must be few such sounds elsewhere.
    if hits < 0.85 * expected or hits < 0.7 * len(times) or not covered:
        return none
    return offset + period * np.arange(beat.min(), beat.max() + 1)
