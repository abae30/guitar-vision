# Guitar Vision

Play your guitar in front of your Mac or iPhone, and the tab writes itself while you play.

[![Watch the demo on YouTube](docs/demo.jpg)](https://www.youtube.com/watch?v=tUIMcEgqCv0)

**[▶ Watch the 2-minute demo on YouTube](https://www.youtube.com/watch?v=tUIMcEgqCv0)**

Any pitch can be played in several places on a guitar, so sound alone cannot say which string
and fret you used. Guitar Vision listens for the notes **and** watches your fretting hand, and puts
the two together. Everything runs on your Mac; no video or sound leaves it.

- **Live tab** with bends, slides, chord names, rhythm and a line that follows the music
- **Metronome** with count-in, pause and resume
- **Play it back:** hear the recording, or the tab itself
- **Double-check:** a slower second look that shows what it would change
- **Learns from you:** correct its mistakes in the workshop and train it on your own playing

> **Early version.** It has been trained on one person playing one electric guitar. With another
> guitar, player or room it will make more mistakes, until you correct a few clips and train it.

## Install

You need a Mac (tested on Apple silicon), a guitar with 24 or fewer frets in standard tuning, and
about 2 GB of space. The Mac's own camera and microphone are enough if the camera can film in 1080p;
an iPhone is optional, but recommended.

1. Install [Homebrew](https://brew.sh), then in Terminal:

       brew install ffmpeg uv git

2. Get the code. Put it where it can stay, because the app runs from this folder:

       git clone https://github.com/abae30/guitar-vision.git
       cd guitar-vision
       uv run guitarvision install

3. Double-click `Guitar Vision.app` in that folder, or drag it to the Dock. macOS asks for the camera
   and the microphone.

Prefer a browser? `uv run guitarvision app` opens the same thing there. The first time you press the
record button, about 200 MB of ready-made models are downloaded.

**Update** with `git pull`, then run `uv run guitarvision install` again. Your recordings, corrections
and your own trained model are never touched.

## Record

Press the red button, name the recording, pick a camera and a microphone, and press Start. The whole
neck and the headstock have to be in the picture.

- **With an iPhone (recommended):** it is easier to place where it sees the neck and hears the guitar
  well, and it is what the app was developed and tested with. Prop it up in landscape. It must be
  unlocked at first, near the Mac, and signed in to the same Apple Account.
- **With only a Mac:** pick its built-in camera and microphone. Sit back far enough for the whole neck
  to fit, in good light. This has been tested less, so expect more mistakes.

Camera and microphone are chosen separately, so you can mix them. The camera must offer 1080p at 30
frames per second, which some older Macs and webcams do not.

**The first time**, the app has not seen your guitar yet. Press **Fix fret lines** and drag the
four dots onto your frets. After that it finds the neck by itself.

- The tab is written down the page as you play. Amber notes are a few seconds old at most
  and may still change; white ones stay as they are.
- **Fix fret lines** also works later, live (it pauses first) or on a saved recording, which is
  then analysed again.
- **Metronome** counts you in and plays a cowbell, and the tab is written in bars. The bell is
  pitched above the highest fret so it is not taken for notes. Keep it quieter than the guitar.
  With it off, notes are spaced by time, and bars are added at the end if a steady beat was found.
- **Pause** leaves out what you play until you resume.
- **Stop** saves the tab as it stands. Drag the divider beside the video to resize it.
- A recording stops by itself after 15 minutes, or 15 seconds after its page is closed.

Under the video, **As played** replays the recording the way it looked while you made it: the fret
lines, your fingertips and each note's fret are drawn on the video, and the tab is written as it goes.
A recording that was never analysed is analysed first. **Whole tab** shows all of it at once.

**Download video**, in a recording's **⋯** menu, saves a copy of it with its sound, to use elsewhere.

Click a note in a saved tab to jump there. **Double-check** analyses a recording again in full. It
shows what it would change, and you decide which tab to keep.

## Workshop: teach it your playing

The link at the bottom of the list. Changes here are what the model learns from.

1. **Record or add videos.** **Record** films you right there, with the same recorder as the main page,
   and gets the clip ready to check. Or add a video you filmed yourself: film in landscape with the headstock in the picture. On an iPhone, use 4K 60 fps
   with HDR off.
   If the neck cannot be found, the app asks you to click four points on it.
2. **Have the tab?** Press **I have the tab** and give it a Guitar Pro file (.gp, .gp5, .gp4, .gp3) or
   paste tab as text. It is lined up with your recording, at any speed and also if you play only a part.
   Notes that both agree on are checked for you, bends, slides, hammer-ons and pull-offs included. You
   only answer questions where they differ. "Take the tab out again" undoes it.
3. **Or check the notes yourself.** Say whether each one is correct and played the way it says, click
   where you really played it, add missing notes, or mark it as not a real note. Harmonics can
   be marked at frets 12, 19 and 24.
4. **Train.** With at least 30 checked notes, "Train on my corrections" learns from all clips: where
   notes are played, how they are played, and which faint sounds are notes. Each part is tested on notes
   it did not learn from, and only used if it beats what it started from. A technique has to be marked
   in several clips before it can be tested; the page says what is still needed.
   Notes you checked never change, and neither do the tabs of live recordings.

Your trained model is used instead of the one that comes with the program. To go back to the latter,
delete `trained/model.json`.

## Limits

- Rhythm is 4/4 on a sixteenth-note grid; triplets are not handled.
- Slides and bends are detected for single notes, not inside chords. Hammer-ons and pull-offs are
  only detected once it has learned them from several clips of yours.
- Open strings are told from the same pitch fretted elsewhere by their sound, but only when a note rings
  by itself. In chords, or while another string still rings, they are sometimes mixed up.
- Soft high strings of open chords can be missed. A chord name is only as good as the notes heard.
- macOS only.

## For developers

    uv run pytest

| Where | What |
|---|---|
| `src/guitarvision/live.py`, `transcriber.py` | playing live |
| `polynet.py`, `audio.py` | hearing the notes |
| `fretboard.py`, `hand.py`, `vision.py` | following the neck and the hand |
| `fusion.py`, `model.py` | choosing string and fret; `model.json` holds what was learned |
| `techniques.py`, `rhythm.py`, `chords.py`, `score.py` | bends and slides, beats, names, the page |
| `tabfile.py`, `align.py` | reading a known tab and lining it up with a recording |
| `web/` | the app's pages |

What you make stays in folders git ignores: `recordings/`, `output/`, `sheets/` (live tabs), `labels/`
(corrections), `trained/` and `removed/`. After training, `uv run guitarvision share-model` turns your model
into the one the program comes with.

Other commands: `transcribe NAME`, `eval NAME`, `train`, `record`, `check FILE`.

## Credits

Notes are heard by two networks after Kong et al., "High-resolution Piano Transcription with Pedals by
Regressing Onsets and Offsets Times" (2020), fine-tuned on guitar by Riley, Edwards and Dixon
([weights](https://huggingface.co/xavriley/midi-transcription-models)). Hands are followed with Google's
[MediaPipe](https://ai.google.dev/edge/mediapipe).

[MIT licence](LICENSE).
