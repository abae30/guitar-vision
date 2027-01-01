"""Which (string, fret) pairs can produce a given pitch."""

from dataclasses import dataclass

# MIDI numbers of the open strings, low E (index 0) to high E (index 5).
STANDARD_TUNING = (40, 45, 50, 55, 59, 64)
NOTE_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
MAX_FRET = 24


@dataclass(frozen=True)
class Position:
    string: int  # 0 = low E ... 5 = high E
    fret: int  # 0 = open

    def midi(self, tuning=STANDARD_TUNING) -> int:
        return tuning[self.string] + self.fret


def candidates(midi: int, tuning=STANDARD_TUNING, max_fret: int = MAX_FRET) -> list[Position]:
    return [
        Position(string, midi - open_midi)
        for string, open_midi in enumerate(tuning)
        if 0 <= midi - open_midi <= max_fret
    ]


def note_name(midi: int) -> str:
    return f"{NOTE_NAMES[midi % 12]}{midi // 12 - 1}"
