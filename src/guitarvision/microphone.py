"""Read a microphone without losing any sound.

ffmpeg can also record microphones on a Mac, but it drops about a tenth of the sound
in short holes (https://trac.ffmpeg.org/ticket/11398), and after every hole a held
note looks as if it had been picked again. So sound is read here instead.
"""

import multiprocessing
import queue
import time
import wave
from collections import deque
from pathlib import Path

import numpy as np
import sounddevice as sd
import soxr

from guitarvision.media import SAMPLE_RATE

SLACK = 0.06  # seconds the sound may run late before it is corrected
SURE = 1.0  # seconds it must have been late for: single blocks are often stamped wrongly


def find(name: str) -> int:
    """The device number. Devices come and go, so the list is read afresh."""
    sd._terminate()
    sd._initialize()
    for number, device in enumerate(sd.query_devices()):
        if device["name"] == name and device["max_input_channels"]:
            return number
    raise RuntimeError(f"the microphone {name} is not connected")


class Aligner:
    """Puts blocks of sound on a timeline that starts at `start`.

    What came before the start is cut off. If sound went missing, so that everything since
    has been late, the last sound is played backwards into the gap once
    to bring it back in step. Silence there would make a held note seem picked again.
    """

    def __init__(self, rate: int, start: float):
        self.rate, self.start, self.written = rate, start, 0
        self.missing = 0.0  # seconds
        self.last = np.zeros(0, dtype=np.float32)  # what was placed most recently
        self.late: deque[tuple[float, int]] = deque()  # (when, samples) of the last blocks

    def place(self, at: float, block: np.ndarray) -> np.ndarray:
        """`block` was heard from time `at` on. Returns what to add to the timeline."""
        gap = round((at - self.start) * self.rate) - self.written
        if self.written == 0 and gap < 0:
            block = block[-gap:]
        elif self.written == 0:
            block = np.concatenate([np.zeros(gap, dtype=np.float32), block])
        else:
            self.late.append((at, gap))
            while self.late[-1][0] - self.late[0][0] > SURE:
                self.late.popleft()
                least = min(g for _, g in self.late)
                if least > SLACK * self.rate:
                    self.missing += least / self.rate
                    block = np.concatenate([self._bridge(least), block])
                    self.late.clear()
                    break
        self.written += len(block)
        self.last = np.concatenate([self.last, block])[-self.rate:]
        return block

    def _bridge(self, length: int) -> np.ndarray:
        mirrored = np.concatenate([self.last[::-1], self.last])
        return np.resize(mirrored, length) if len(mirrored) else np.zeros(length, dtype=np.float32)


def _capture(name: str, pipe) -> None:
    """Runs in a process of its own, where nothing can keep it from collecting the sound."""
    try:
        number = find(name)
        rate = int(sd.query_devices(number)["default_samplerate"])

        def heard(data, frames, clock, status):
            # Some devices do not say when a block was heard; then it has just ended.
            now, at = time.monotonic(), clock.inputBufferAdcTime
            waiting.put((at if 0 <= now - at < 2 else now - frames / rate, bytes(data)))

        waiting: queue.SimpleQueue = queue.SimpleQueue()
        with sd.RawInputStream(device=number, channels=1, samplerate=rate, dtype="float32",
                               blocksize=rate // 100, latency=0.1, callback=heard):
            pipe.send(rate)
            while not pipe.poll():  # anything sent back means stop
                try:
                    pipe.send(waiting.get(timeout=0.1))
                except queue.Empty:
                    pass
    except (EOFError, OSError):
        pass  # the program has gone
    except Exception as error:
        pipe.send(str(error))


class Microphone:
    """Listens from the moment it is made; `read` returns sound once `begin` has set time zero."""

    def __init__(self, name: str):
        around = multiprocessing.get_context("spawn")
        self.pipe, far = around.Pipe()
        self.process = around.Process(target=_capture, args=(name, far), daemon=True)
        self.process.start()
        far.close()
        try:
            answer = self.pipe.recv() if self.pipe.poll(15) else "the microphone did not start"
        except EOFError:
            answer = "the microphone did not start"
        if isinstance(answer, str):
            self.process.terminate()
            raise RuntimeError(answer)
        self.rate = answer
        self.aligner: Aligner | None = None
        self.file: wave.Wave_write | None = None
        self.lower = soxr.ResampleStream(self.rate, SAMPLE_RATE, 1, dtype="float32", quality="MQ")

    def begin(self, start: float, path: Path) -> None:
        """Time zero, on the clock of time.monotonic(), and where to save the sound."""
        self.file = wave.open(str(path), "wb")
        self.file.setnchannels(1)
        self.file.setsampwidth(2)
        self.file.setframerate(self.rate)
        self.aligner = Aligner(self.rate, start)

    def read(self, timeout: float = 0.2) -> np.ndarray:
        """The next sound at SAMPLE_RATE; empty if there is none yet."""
        if not self.pipe.poll(timeout):
            return np.zeros(0, dtype=np.float32)
        try:
            answer = self.pipe.recv()
        except EOFError:
            answer = "the microphone stopped"
        if isinstance(answer, str):
            raise RuntimeError(answer)
        block = self.aligner.place(answer[0], np.frombuffer(answer[1], dtype=np.float32))
        self.file.writeframes((np.clip(block, -1, 1) * 32767).astype("<i2").tobytes())
        return self.lower.resample_chunk(block)

    def close(self) -> None:
        try:
            self.pipe.send("stop")
        except OSError:
            pass  # it has ended already
        self.process.join(2)
        if self.process.is_alive():
            self.process.terminate()
        if self.file:
            self.file.close()
