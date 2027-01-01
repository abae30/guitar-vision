"""Keep slow results on disk so tuning does not mean waiting.

A cached result is reused only if everything it was computed from is unchanged.
"""

import hashlib
from pathlib import Path

import numpy as np

FOLDER = Path(__file__).resolve().parents[2] / ".cache"


def cached(video: Path, kind: str, inputs: str, compute) -> dict[str, np.ndarray]:
    """Return compute()'s dict of arrays, from disk if `video` and `inputs` match."""
    stat = video.stat()
    key = hashlib.sha1(f"{stat.st_size}|{stat.st_mtime_ns}|{inputs}".encode()).hexdigest()[:16]
    path = FOLDER / f"{kind}.{key}.npz"
    if path.exists():
        with np.load(path) as data:
            return dict(data)
    result = compute()
    FOLDER.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".part.npz")
    np.savez_compressed(partial, **result)
    partial.rename(path)
    return result
