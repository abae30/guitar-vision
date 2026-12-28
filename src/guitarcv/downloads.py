"""Fetch the ready-made models once, and say how far that is."""

import hashlib
import threading
import urllib.request
from pathlib import Path

FOLDER = Path(__file__).resolve().parents[2] / "models"
_one = threading.Lock()
now = {"text": "", "error": ""}  # what is being fetched, for the page


def fetch(name: str, url: str, sha256: str | None = None) -> Path:
    """The file, downloaded if it is not there yet, and checked if its fingerprint is known."""
    path = FOLDER / name
    with _one:
        if path.exists():
            return path
        print(f"Downloading {name}...")
        FOLDER.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(path.name + ".part")

        def report(blocks: int, size: int, total: int) -> None:
            done = f" {min(blocks * size / total, 1):.0%} of {total / 1e6:.0f} MB" if total > 0 else ""
            now["text"] = f"{name}{done}"

        try:
            now["error"] = ""
            urllib.request.urlretrieve(url, partial, report)
            if sha256 and hashlib.sha256(partial.read_bytes()).hexdigest() != sha256:
                raise RuntimeError("the file did not arrive whole")
            partial.rename(path)
        except Exception as error:
            partial.unlink(missing_ok=True)
            now["error"] = f"{name} could not be downloaded ({error})"
            raise RuntimeError(now["error"]) from error
        finally:
            now["text"] = ""
    return path
