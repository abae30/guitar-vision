"""Network that hears several guitar notes at once.

Architecture: Kong et al., "High-resolution Piano Transcription with Pedals by
Regressing Onsets and Offsets Times" (2020), MIT licence. Weights: Riley, Edwards
and Dixon, fine-tuned on guitar, MIT licence
(https://huggingface.co/xavriley/midi-transcription-models).
"""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from guitarvision import downloads

RATE = 16000
HOP = 160  # 10 ms
LOWEST = 21  # MIDI note of the first output
KEYS = 88
SEGMENT = 10 * RATE
SOURCE = "https://huggingface.co/xavriley/midi-transcription-models/resolve/main/"
# Two networks trained on different guitar recordings. Each is deaf to some notes
# the other hears, so their average is used.
WEIGHTS = {
    "guitar-gaps.pth": "65483e7c0e340a90415b15b520687587698c8c728f5fa470a205f13ee45c6513",
    "guitar-fl.pth": "50d93dba89bdd3401849bc735614478e83d9f46d21fa3f71d8aca5acc0a52028",
}


def weights_path(name: str) -> Path:
    """A network's weights, downloaded and verified on first use (99 MB each)."""
    return downloads.fetch(name, SOURCE + name, WEIGHTS[name])


class _Conv(nn.Module):
    def __init__(self, inside, outside):
        super().__init__()
        self.conv1 = nn.Conv2d(inside, outside, 3, padding=1, bias=False)
        self.conv2 = nn.Conv2d(outside, outside, 3, padding=1, bias=False)
        self.bn1, self.bn2 = nn.BatchNorm2d(outside), nn.BatchNorm2d(outside)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        return F.avg_pool2d(F.relu(self.bn2(self.conv2(x))), (1, 2))


class _Acoustic(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv_block1, self.conv_block2 = _Conv(1, 48), _Conv(48, 64)
        self.conv_block3, self.conv_block4 = _Conv(64, 96), _Conv(96, 128)
        self.fc5, self.bn5 = nn.Linear(1792, 768, bias=False), nn.BatchNorm1d(768)
        self.gru = nn.GRU(768, 256, num_layers=2, batch_first=True, bidirectional=True)
        self.fc = nn.Linear(512, KEYS)

    def forward(self, x):
        x = self.conv_block4(self.conv_block3(self.conv_block2(self.conv_block1(x))))
        x = self.fc5(x.transpose(1, 2).flatten(2))
        x = F.relu(self.bn5(x.transpose(1, 2)).transpose(1, 2))
        return torch.sigmoid(self.fc(self.gru(x)[0]))


class PolyNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("window", torch.hann_window(2048), persistent=False)
        self.register_buffer("mel", torch.zeros(1025, 229))
        self.bn0 = nn.BatchNorm2d(229)
        self.frame_model, self.reg_onset_model = _Acoustic(), _Acoustic()
        self.reg_offset_model, self.velocity_model = _Acoustic(), _Acoustic()
        self.reg_onset_gru = nn.GRU(KEYS * 2, 256, batch_first=True, bidirectional=True)
        self.reg_onset_fc = nn.Linear(512, KEYS)
        self.frame_gru = nn.GRU(KEYS * 3, 256, batch_first=True, bidirectional=True)
        self.frame_fc = nn.Linear(512, KEYS)

    def forward(self, audio):
        """(batch, samples) -> onset, frame and velocity activations (batch, time, keys)."""
        spectrum = torch.stft(audio, 2048, HOP, window=self.window, center=True,
                              pad_mode="reflect", return_complex=True).abs() ** 2
        x = 10 * torch.log10(torch.clamp(spectrum.transpose(1, 2) @ self.mel, min=1e-10))
        x = self.bn0(x[:, None].transpose(1, 3)).transpose(1, 3)
        frame, onset = self.frame_model(x), self.reg_onset_model(x)
        offset, velocity = self.reg_offset_model(x), self.velocity_model(x)
        onset = torch.cat((onset, onset**0.5 * velocity), dim=2)
        onset = torch.sigmoid(self.reg_onset_fc(self.reg_onset_gru(onset)[0]))
        frame = torch.cat((frame, onset, offset), dim=2)
        return onset, torch.sigmoid(self.frame_fc(self.frame_gru(frame)[0])), velocity


def load(path: Path) -> PolyNet:
    # weights_only: a downloaded file must not be able to run code. The file also
    # holds training statistics as numpy arrays, so plain arrays are allowed.
    arrays = [(np._core.multiarray._reconstruct, "numpy.core.multiarray._reconstruct"), np.ndarray, np.dtype,
              (np._core.multiarray.scalar, "numpy.core.multiarray.scalar"),
              *{type(np.dtype(t)) for t in ("f4", "f8", "i4", "i8", "bool")}]
    with torch.serialization.safe_globals(arrays):
        weights = torch.load(path, map_location="cpu", weights_only=True)["model"]
    weights["mel"] = weights.pop("logmel_extractor.melW")
    weights = {k: v for k, v in weights.items() if not k.startswith("spectrogram_extractor")}
    net = PolyNet()
    net.load_state_dict(weights)
    return net.eval()


def activations(net: PolyNet, samples: np.ndarray, device: str | None = None) -> tuple[np.ndarray, ...]:
    """Onset, frame and velocity per 10 ms and key, from half-overlapping 10 s windows."""
    device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
    net = net.to(device)
    # Silence first, or a note at the very start has nothing to stand out from.
    lead = RATE // 2
    samples = np.concatenate([np.zeros(lead, dtype=np.float32), samples])
    frames = len(samples) // HOP + 1
    half = SEGMENT // 2
    count = max(int(np.ceil(len(samples) / half)) - 1, 1)
    padded = np.zeros((count + 1) * half, dtype=np.float32)
    padded[: len(samples)] = samples
    out = [np.zeros((max(frames, (count + 1) * half // HOP), KEYS), dtype=np.float32) for _ in range(3)]
    quarter, half_frames = half // HOP // 2, half // HOP
    with torch.no_grad():
        for i in range(count):
            piece = torch.from_numpy(padded[i * half : i * half + SEGMENT])[None].to(device)
            # Keep the middle of each window, where there is context on both sides.
            a = 0 if i == 0 else quarter
            b = 2 * half_frames if i == count - 1 else half_frames + quarter
            for store, found in zip(out, net(piece)):
                store[i * half_frames + a : i * half_frames + b] = found[0, a:b].cpu().numpy()
    return tuple(o[lead // HOP:frames] for o in out)


class Quick:
    """The same networks, arranged to answer several times a second.

    Convolutions are much faster on the graphics chip and recurrent layers on the
    processor, so each runs where it is fastest and the pieces run side by side.
    """

    PARTS = ("frame_model", "reg_onset_model", "reg_offset_model", "velocity_model")

    def __init__(self, nets: list[PolyNet]):
        """Takes the networks over: do not use them for anything else afterwards."""
        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.nets = nets
        for net in nets:
            net.bn0.to(self.device)
            net.mel = net.mel.to(self.device)
            net.window = net.window.to(self.device)
            for name in self.PARTS:
                part = getattr(net, name)
                for layer in (part.conv_block1, part.conv_block2, part.conv_block3, part.conv_block4, part.fc5, part.bn5):
                    layer.to(self.device)
        self.pool = ThreadPoolExecutor(6, initializer=torch.set_num_threads, initargs=(1,))

    def _seen(self, net: PolyNet, audio: torch.Tensor) -> list[torch.Tensor]:
        spectrum = torch.stft(audio, 2048, HOP, window=net.window, center=True,
                              pad_mode="reflect", return_complex=True).abs() ** 2
        x = 10 * torch.log10(torch.clamp(spectrum.transpose(1, 2) @ net.mel, min=1e-10))
        x = net.bn0(x[:, None].transpose(1, 3)).transpose(1, 3)
        found = []
        for name in self.PARTS:
            part = getattr(net, name)
            y = part.conv_block4(part.conv_block3(part.conv_block2(part.conv_block1(x))))
            y = part.fc5(y.transpose(1, 2).flatten(2))
            found.append(F.relu(part.bn5(y.transpose(1, 2)).transpose(1, 2)))
        return found

    @staticmethod
    def _remember(part: _Acoustic, x: torch.Tensor) -> torch.Tensor:
        with torch.inference_mode():
            return torch.sigmoid(part.fc(part.gru(x)[0]))

    @staticmethod
    def _join(net: PolyNet, parts: list[torch.Tensor]) -> list[np.ndarray]:
        with torch.inference_mode():
            frame, onset, offset, velocity = parts
            onset = torch.cat((onset, onset**0.5 * velocity), dim=2)
            onset = torch.sigmoid(net.reg_onset_fc(net.reg_onset_gru(onset)[0]))
            frame = torch.cat((frame, onset, offset), dim=2)
            return [a[0].numpy() for a in (onset, torch.sigmoid(net.frame_fc(net.frame_gru(frame)[0])), velocity)]

    def __call__(self, samples: np.ndarray) -> list[np.ndarray]:
        """Onset, frame and velocity activations of a short piece, averaged over the networks."""
        with torch.inference_mode():
            audio = torch.from_numpy(np.asarray(samples, dtype=np.float32))[None].to(self.device)
            seen = [self._seen(net, audio) for net in self.nets]
            moved = torch.stack([x for found in seen for x in found]).cpu()
        jobs = [[self.pool.submit(self._remember, getattr(net, name), moved[4 * i + k])
                 for k, name in enumerate(self.PARTS)] for i, net in enumerate(self.nets)]
        joined = [self.pool.submit(self._join, net, [j.result() for j in part]) for net, part in zip(self.nets, jobs)]
        return [np.mean(same, axis=0) for same in zip(*(j.result() for j in joined))]
