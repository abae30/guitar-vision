"""Command line entry point."""

import argparse
import sys
from datetime import datetime
from pathlib import Path


def transcribe(name: str, overlay: bool) -> None:
    from guitarvision import overlay as drawing
    from guitarvision.library import Library, NeedsNeck

    library = Library()
    last = [""]

    def report(stage, fraction):
        line = f"{stage} {fraction:.0%}" if fraction else stage
        if line != last[0] and sys.stdout.isatty():
            print(f"\r{line:<40}", end="", flush=True)
        last[0] = line

    try:
        library.process(name, report)
    except NeedsNeck:
        raise RuntimeError(f"could not find the neck. Run `guitarvision app {name}` and mark it there.") from None
    notes, choices = library.write_tab(name)
    print("\r" + " " * 40 + "\r" + library.prediction(name).with_suffix(".txt").read_text())
    print(f"{len(notes)} notes. Saved {library.prediction(name)}, .txt and .gp5")
    if overlay:
        _, frames, _ = library.evidence(name)
        out = library.output / f"{name}.overlay.mp4"
        drawing.write_video(library.proxy(name), out, frames, notes, choices)
        print(f"Overlay video: {out}")


def main() -> None:
    parser = argparse.ArgumentParser(prog="guitarvision", description="Video of guitar playing to tab.")
    commands = parser.add_subparsers(dest="command", required=True)

    for word in ("app", "review"):
        app = commands.add_parser(word, help="open the app in the browser")
        app.add_argument("name", nargs="?", help="clip to open first")
        app.add_argument("--port", type=int, default=8770)
        app.add_argument("--no-browser", action="store_true")

    commands.add_parser("install", help="make Guitar Vision.app, which opens the app in a window of its own")

    tra = commands.add_parser("transcribe", help="turn a clip into tab without the app")
    tra.add_argument("name", help="clip name, e.g. long")
    tra.add_argument("--overlay", action="store_true", help="also write an annotated video")

    ev = commands.add_parser("eval", help="score a clip's transcription against its corrections")
    ev.add_argument("name")

    commands.add_parser("train", help="learn from all corrections")
    commands.add_parser("share-model", help="make your trained model the one that comes with the program")
    commands.add_parser("devices", help="list cameras and microphones")

    rec = commands.add_parser("record", help="record webcam and microphone")
    rec.add_argument("name", nargs="?", help="clip name (default: timestamp)")
    rec.add_argument("--seconds", type=float, default=20)
    rec.add_argument("--camera")
    rec.add_argument("--mic")
    rec.add_argument("--size", default="1920x1080")

    chk = commands.add_parser("check", help="see whether a video is good enough")
    chk.add_argument("video", type=Path)

    args = parser.parse_args()
    try:
        if args.command in ("app", "review"):
            from guitarvision.app import serve
            serve(Path(args.name).stem if args.name else None, args.port, not args.no_browser)
        elif args.command == "install":
            from guitarvision.desktop import build
            print(f"Made {build()}\nDouble-click it, or drag it to the Dock. It needs this folder to stay where it is.")
        elif args.command == "transcribe":
            transcribe(Path(args.name).stem, args.overlay)
        elif args.command == "eval":
            from guitarvision.evaluate import score_files
            from guitarvision.library import Library
            library, name = Library(), Path(args.name).stem
            for key, value in score_files(library.prediction(name), library.label_path(name)).items():
                print(f"{key:>18}: {value}")
        elif args.command == "train":
            from guitarvision.library import Library
            for key, value in Library().train().items():
                print(f"{key:>14}: {value}")
        elif args.command == "share-model":
            import shutil

            from guitarvision import model
            from guitarvision.library import Library
            library = Library()
            if not library.own_model.exists():
                raise RuntimeError("there is no trained model yet. Run `guitarvision train` first.")
            shutil.copyfile(library.own_model, model.SHIPPED)
            print(f"Copied to {model.SHIPPED}. Commit and push it, and others get it with their next `git pull`.")
        elif args.command == "devices":
            from guitarvision import capture
            print(capture.list_devices())
        elif args.command == "record":
            from guitarvision import capture
            name = args.name or datetime.now().strftime("%Y%m%d-%H%M%S")
            capture.record(
                Path("recordings") / f"{name}.mp4", args.seconds,
                camera=args.camera or capture.CAMERA, microphone=args.mic or capture.MICROPHONE,
                size=args.size,
            )
        elif args.command == "check":
            from guitarvision.check import check
            for key, value in check(args.video, Path("output") / f"check-{args.video.stem}").items():
                print(f"{key:>18}: {value}")
    except (FileNotFoundError, FileExistsError, RuntimeError, ValueError) as error:
        sys.exit(f"error: {error}")
