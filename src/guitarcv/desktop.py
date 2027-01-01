"""Guitar Vision Pro as a Mac app: a window of its own, and the icon that opens it.

`build()` makes "Guitar Vision Pro.app" in the project folder. It is a small program that runs this
project's Python inside itself, so that macOS asks for the camera and microphone in the name
of Guitar Vision Pro. Nothing is copied: the project folder has to stay where it is.
"""

import os
import plistlib
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import threading
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
APP = ROOT / "Guitar Vision Pro.app"
LOG = Path.home() / "Library/Logs/Guitar Vision Pro.log"
SETTINGS = Path.home() / "Library/Application Support/Guitar CV"  # the app's first name; moving it would lose them
PORT = 8790  # always the same, so that the window remembers its settings
TOOLS = ("/opt/homebrew/bin", "/usr/local/bin")  # where ffmpeg is; apps are not told
WAITING = """<body style="margin:0;height:100vh;display:grid;place-items:center;background:#11100f;color:#aca396;
font:18px 'Avenir Next',system-ui">Tuning up...</body>"""

LAUNCHER = """
#include <mach-o/dyld.h>
#include <stdlib.h>
int Py_BytesMain(int argc, char **argv);
int main(void) {
    char *arguments[] = {"%(python)s", "-m", "guitarcv.desktop", NULL};
    return Py_BytesMain(3, arguments);
}
"""


def main() -> None:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    if not sys.stdout or not sys.stdout.isatty():
        sys.stdout = sys.stderr = open(LOG, "w", buffering=1)
    os.environ["PATH"] = os.pathsep.join([*TOOLS, os.environ.get("PATH", "")])
    os.chdir(ROOT)
    import webview

    webview.settings["ALLOW_DOWNLOADS"] = True
    window = webview.create_window("Guitar Vision Pro", html=WAITING, width=1360, height=860, min_size=(760, 520), background_color="#11100F")
    running = []

    def start() -> None:
        try:
            from guitarcv import app
            server = app.open_server(PORT)
            running.append(server)
            threading.Thread(target=server.serve_forever, daemon=True).start()
            window.load_url(f"http://127.0.0.1:{server.server_port}/")
        except Exception as error:
            traceback.print_exc()
            window.load_html(WAITING.replace("Tuning up...", f"Guitar Vision Pro could not start: {error}"))

    def finish() -> None:
        """A take that is still running when the app is closed is kept."""
        for server in running:
            for take in server.takes:
                take.stop()
                take.finished.wait(120)

    window.events.closing += finish  # Command-Q ends the program without coming back here
    webview.start(start, private_mode=False, storage_path=str(SETTINGS))
    finish()


def _icon(folder: Path) -> Path:
    import cv2
    import numpy as np

    size = 1024
    picture = np.zeros((size, size, 4), np.uint8)
    dark, amber, string = (24, 26, 28, 255), (46, 176, 255, 255), (118, 130, 140, 255)
    a, b, r = 100, 924, 185
    for x1, y1, x2, y2 in ((a + r, a, b - r, b), (a, a + r, b, b - r)):
        cv2.rectangle(picture, (x1, y1), (x2, y2), dark, -1)
    for x in (a + r, b - r):
        for y in (a + r, b - r):
            cv2.circle(picture, (x, y), r, dark, -1, cv2.LINE_AA)
    for i in range(6):
        cv2.line(picture, (a, 262 + i * 100), (b, 262 + i * 100), string, 5 + (i > 2) * 3, cv2.LINE_AA)
    for x, y in ((330, 562), (512, 462), (694, 362)):  # three notes going up
        cv2.circle(picture, (x, y), 74, dark, -1, cv2.LINE_AA)
        cv2.circle(picture, (x, y), 58, amber, -1, cv2.LINE_AA)
    folder = folder / "icon.iconset"
    folder.mkdir()
    for points in (16, 32, 128, 256, 512):
        for scale in (1, 2):
            pixels = points * scale
            name = f"icon_{points}x{points}{'@2x' if scale == 2 else ''}.png"
            cv2.imwrite(str(folder / name), cv2.resize(picture, (pixels, pixels), interpolation=cv2.INTER_AREA))
    out = folder.with_suffix(".icns")
    subprocess.run(["iconutil", "-c", "icns", str(folder), "-o", str(out)], check=True)
    return out


def build(app: Path = APP) -> Path:
    """Make the app. Doing it again replaces the old one."""
    python = ROOT / ".venv/bin/python"
    if subprocess.run(["xcrun", "--find", "clang"], capture_output=True).returncode:
        raise RuntimeError("Apple's command line tools are missing. Run `xcode-select --install` and try again, "
                           "or use `uv run guitarcv app`, which opens in the browser")
    library = Path(sysconfig.get_config_var("LIBDIR"))
    if not (library / "libpython3.11.dylib").exists():
        library = Path(sys.base_prefix) / "lib"
    with tempfile.TemporaryDirectory() as made:
        new = Path(made) / app.name
        programs, resources = new / "Contents/MacOS", new / "Contents/Resources"
        programs.mkdir(parents=True)
        resources.mkdir()
        shutil.move(_icon(Path(made)), resources / "icon.icns")
        source = Path(made) / "launcher.c"
        source.write_text(LAUNCHER % {"python": str(python)})
        subprocess.run(["clang", "-O2", str(source), "-o", str(programs / "Guitar Vision Pro"), f"-L{library}", "-lpython3.11",
                        f"-Wl,-rpath,{library}"], check=True)
        why = "Guitar Vision Pro {} to write the tab."
        (new / "Contents/Info.plist").write_bytes(plistlib.dumps({
            "CFBundleName": "Guitar Vision Pro", "CFBundleDisplayName": "Guitar Vision Pro", "CFBundleIdentifier": "local.guitarcv.app",
            "CFBundleExecutable": "Guitar Vision Pro", "CFBundleIconFile": "icon", "CFBundlePackageType": "APPL",
            "CFBundleShortVersionString": "1.0", "CFBundleVersion": "1", "LSMinimumSystemVersion": "13.0",
            "NSHighResolutionCapable": True, "NSCameraUseContinuityCameraDeviceType": True,
            "NSCameraUsageDescription": why.format("watches your fretting hand"),
            "NSMicrophoneUsageDescription": why.format("listens to your guitar"),
            "NSDesktopFolderUsageDescription": "Your recordings are kept in the Guitar Vision Pro folder.",
        }))
        subprocess.run(["codesign", "--force", "--sign", "-", str(new)], check=True, capture_output=True)
        if app.exists():
            shutil.rmtree(app)
        shutil.move(new, app)
    return app


if __name__ == "__main__":
    main()
