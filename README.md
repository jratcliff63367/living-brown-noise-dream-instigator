# Living Brown Noise / Dream Instigator

Living Brown Noise is a Windows desktop app for building long stereo soundscapes
for sleep, relaxation and meditation. Listen while you adjust the mix, or render
a session of up to eight hours to an MP3.

The starting point is the sound of brown noise. Its weight, width and position
change slowly, a little like the sound of surf from an open window. A heartbeat
can come into focus, a handpan can emerge for a few minutes, and the sound can
settle back into brown noise. The app generates that background as it plays.
Recorded performances are chosen from a curated library, so you can make a new
mix each night instead of learning what comes next in one long recording.

**The recordings are included.** Listening, editing a guided session, curating
tracks and exporting all work locally. You only need ElevenLabs if you want to
generate more source material.

## Install on Windows

Use 64-bit Windows, a stereo output and 64-bit Python 3.10 or later. The commands
below use Python 3.12 as an example. The bundled Steam Audio renderer uses
`phonon.dll`; the native setup in this repository is for Windows.

Clone the whole repository, including the audio library (about 1.46 GB of MP3s).
If you already have a checkout, open PowerShell in its root and skip the first
two commands.

```powershell
git clone https://github.com/jratcliff63367/living-brown-noise-dream-instigator.git
cd living-brown-noise-dream-instigator
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install numpy scipy sounddevice av PySide6 mutagen
.\.venv\Scripts\python.exe .\living-brown-noise-dream-instigator.py
```

Substitute your installed version for `-3.12`. If you don't have the Windows
Python launcher, use the full path to your chosen Python executable to create
the environment. The remaining commands call that environment directly, so
PowerShell activation isn't required. In VS Code, use **Python: Select Interpreter**
and choose `.venv\Scripts\python.exe` before pressing F5.

Keep the Python modules, native DLLs and `ceremonies` directory together. PyAV
(`av`) decodes the recordings and encodes exports. The app does not launch an
external FFmpeg executable. Mutagen reads track lengths for the curator.

## Choose a listening session

Start at a comfortable volume. Stereo headphones or earbuds make it easiest
to hear the motion and keep the two ears separate during tone demonstrations.

| I want to… | What to do |
| --- | --- |
| Hear the living background by itself | Turn off **Guided / long meditation mode**, **Enable automatic meditation performances** and **Dream motifs**. Leave the base on and click **Start**. Toggle heartbeat, breath and deep bass to hear their contributions. |
| Listen to a randomized mix | Leave guided mode off. Enable automatic meditation performances for ceremonies and Dream motifs for ambients. Click **Start**. The first recording may take time to arrive. |
| Check an ambient immediately | Enable stereo ambient playback and use **Trigger next ambient**. Leave **Testing — skip gaps** off for normal listening and exports. |
| Try the complete guided session | Enable **Guided / long meditation mode**, choose **Long binaural meditation**, click **Start**, then **Run selected scenario**. Use **Next section (gentle skip)** to move ahead. |
| Hear just the extended tones | In the long scenario, select the long passages event and use **Test long passages now (skip all introductions)**. |
| Make an overnight MP3 | Set the mix and mode, then use **Offline export**. The export renders its own session from the beginning; it doesn't record the live preview. |

## What you're hearing

### The living background

- **Brown noise and stereo motion.** The base blends shared and independent
  noise in the two ears. Slow changes in tone, level and stereo width keep the
  texture moving. A second layer moves two sources through 3D space using
  Steam Audio. Occasional changes of position add a different scale of motion.
- **Respiration and heartbeat.** A rise and fall in level, tone and width gives
  the noise a breathing rhythm. A synthesized two-part heartbeat adds a pulse
  with its own timing and spatial controls. You can bring either forward or
  turn it off.
- **Metabolism and evolution.** The metabolism controls coordinate changes in
  activity across layers. Brown-noise evolution moves between sound profiles;
  breath evolution varies how clearly you hear the breathing.
- **Deep bass.** A separate low rumble drifts between the ears and swells and
  recedes over time. Use its solo control to tune the frequency range, then
  turn solo off to judge it in the mix. During binaural passages the deep
  bass fades away to leave room for the tones and returns during rests.

### Ceremonies and ambients

A **ceremony** is a foreground performance. A vocal opens it. Instrumental
passages can alternate with vocals, giving the voice room to recede. The
recordings play in succession rather than stacking vocals and instruments.
The mix eases into and out of each performance. The rest interval runs from
the end of one ceremony to the start of the next.

**Ambients** fill some of the space between ceremonies. They range from a
single bell to a substantial instrumental piece. One recording plays at a time,
with its original stereo image and gradual fades. The initial rest controls the
first entrance. The minimum and maximum gap apply **after** a recording ends.
When instruments are allowed as ambients, they share that schedule.

The folder name `indian` is historical. The library also includes Latin
vocals, Nordic folk, low chants, handpan, bowls and throat singing. Throat
singing is grouped with the instruments. A recording can contain humming or
chanting even when full vocal ceremonies are disabled.

## Export a mix

Choose a duration from **5 minutes to 8 hours**, click **Export audio…** and
give the file a new name. The app renders a **192 kbps stereo MP3** and a
matching **.txt event log**. Keep the log: if you hear something at 02:08:14,
it helps you identify the track or tone passage at that point.

There are three useful ways to shape an overnight export:

| Mode | What happens |
| --- | --- |
| Standard | With guided mode and the export fade off, the enabled layers continue for the entire recording. |
| Standard with a sleep fade | **Gradually fade vocals, instruments and ambients** sets when the fade starts and how long it lasts. Leave **Start binaural beats when the fade ends** off to settle into the background, or enable it for extended tone passages without the spoken lesson. |
| Guided | The selected scenario starts at the beginning of the export. It bypasses the standard sleep fade. A short scenario leaves brown noise for the remaining time. An extended tone event can fill the rest of the export. |

For example, the checked-in [settings](settings.json) select an eight-hour
standard export. Performances play at their usual level for 90 minutes, fade
over the next 90 minutes, then give way to five hours of binaural passages and
rests. The extended section has its own ambient options. If you change this
to a one-hour fade starting at one hour, the handoff happens at 02:00:00.

### How repeat avoidance works

The mixer draws from shuffled collections, like dealing cards without putting
them back. Vocals, instruments, ambients, instruments used as ambients and
tone pairs have separate histories. Rated collections draw **High** first,
then **Medium**, then **Low and Unreviewed** together. A collection can repeat
once its supply runs out. The same instrument can also appear in two roles.

- **Preserve shuffle bags across exports** carries the remaining choices into
  the next enabled export. New or removed recordings are reconciled with the
  saved inventory. Only a successful export commits progress.
- With preservation off, the export uses fresh bags and leaves saved history
  alone. Use this for test renders.
- At the start of the sleep fade, the exporter takes a snapshot. Tracks first
  drawn during the fade remain available next time. Extended passages after
  the fade can still advance their own tone and accompaniment histories.
- **Shuffle bag statistics…** shows what's left. **Reset shuffle bags** starts
  the saved selection history over. It does not change your ratings.

## Guided meditation

The guided panel has a scenario selector, individual event controls and
preview buttons. Controls marked **LIVE** can be adjusted while listening.
Changes to timing and filenames apply on the next run.

The included **Long binaural meditation** follows this sequence:

1. **Cool down.** A recorded breathing performance slows from exertion to
   rest. The synthesized heartbeat follows its own adjustable curve.
2. **Find your rhythm.** Spoken cues accompany a more pronounced rise and
   fall in the brown noise. Five minutes of paced breathing follow with no
   spoken instructions.
3. **Chant.** Three Om recordings move from a low solo voice to male harmony
   to a female voice. One minute of breathing in the brown noise separates
   each pair of recordings.
4. **Learn the tones.** A short explanation introduces one ear, the other
   ear and then both together.
5. **Settle into longer passages.** The supplied settings use 30 minutes of
   tones followed by 10 minutes of rest. The tones move between ears and
   vary in prominence against the brown noise. A soft mantra can signal a
   change. Ambients and instruments are enabled here; vocal ceremonies are off.

The engine synthesizes **78 tone pairs** in memory as needed. You don't need
to generate WAVs, even if an older scenario contains tone filenames. Passage
length, rest, fades, motion, tone level and the brown-noise balance are
adjustable. The frequency pairs are listening options, not a promise of a
particular mental state.

### Edit a sequence

Use **Load JSON…** and **Save JSON…** in the guided panel. The active document
is also stored in `settings.json`. A loaded file supplies its own scenario
list, so save a copy before switching documents. Keep audio paths relative
to the sequence file. Events run **in order**. Use a `pause` for an initial
delay or a gap between events.

| Example | Contents |
| --- | --- |
| [Introductions and tone demonstration](ceremonies/indian/guided-meditation/guided-meditation.json) | Narration, optional mantra preludes, cooldown and ear-by-ear examples |
| [Finding your rhythm](ceremonies/indian/guided-meditation/guided-tuning.json) | Guided breathing, solo interval and chants |
| [Long binaural meditation](ceremonies/indian/guided-meditation/guided-long-meditation.json) | Combined sequence with extended passages |

## Curate the recordings

Run the separate library browser from the project root:

```powershell
.\.venv\Scripts\python.exe .\audio_curator.py
```

Double-click a track to play it. Scrub through a long recording, filter by
category or rating, and select a folder to see durations by rating. Duration
scanning happens in the background. Press **Space** to pause or resume.
Use **0** for Unreviewed, **1** for Low, **2** for Medium and **3** for High.

**S** marks or unmarks a recording for the stash. Marking alone leaves the
recording available. Review the marked list before choosing **Move all marked**:
it acts across all folders and filters. The curator moves files into `stash/`
using the original directory structure. **Restore** puts a track back with
its previous rating. Reference folders are excluded from review.

The mixer and curator share [audio-curation.json](audio-curation.json).
The curator's window state and duration cache are local. Stashed files are
also local, so keep a separate copy if you need them on another computer.

## Where things live

| Location | Purpose |
| --- | --- |
| [Main application](living-brown-noise-dream-instigator.py) | Desktop controls, synthesis, mixing, scheduling and offline export |
| [Steam Audio renderer](steam_audio_renderer.py) | Spatial processing for moving sources using the bundled native library |
| [Guided engine](guided_meditation.py) and [breathing sequence](guided_tuning.py) | Scenario editor, event timing, speech, breathing and chants |
| [Tone synthesis](tone_synthesis.py), [playback](guided_tones.py) and [long sessions](long_meditation.py) | Waveform generation, stereo routing and passage scheduling |
| [Audio Curator](audio_curator.py) | Audition, rate, stash and restore recordings |
| [Recording library](ceremonies/indian/) | `vocals/`, `instruments/<instrument>/`, `ambients/{event,activity,space}/` and `guided-meditation/` |
| [Settings](settings.json) and [shuffle history](export-shuffle-bags.json) | Saved controls, guided document and progress between exports |
| [Audio diagnostics](audio_diagnostics.py) | Background logging for asset loading and playback |

Settings, ratings and shuffle history are tracked in Git. Review changes to
them before committing, especially when working on more than one computer.

## Optional: generate more recordings

The `upload_*.py` and `generate_*.py` scripts are separate production tools.
They are **not** part of installation. Running them against ElevenLabs can
spend credits. To inspect the short ambient recipes without uploading or
generating anything, run:

```powershell
.\.venv\Scripts\python.exe .\generate_new_ambients.py --dry-run
```

For actual generation, install the optional dependencies:

```powershell
.\.venv\Scripts\python.exe -m pip install requests mutagen
```

Put your own ElevenLabs API key in `eleven-labs.txt` beside the scripts.
Keep it local. The reference recordings are not distributed. Use your own
material and check that the song IDs used for generation belong to your
workspace. A checked-in registry doesn't grant access to the underlying
recordings.

| Collection | Tools |
| --- | --- |
| Instrument recordings | Upload references for [handpan](upload_instrument_references.py), [bowls](upload_instrument_bowls.py) or [throat singing](upload_instrument_references_throat-singing.py), then generate [handpan](generate_handpan.py), [bowls](generate_bowls.py) or [throat singing](generate_throat_singing.py). |
| Latin vocals | [Upload vocal references](upload_indian_vocal_references.py) and [generate the collection](generate_indian_vocals.py). The general uploader scans **all** MP3s in the vocal reference folder. |
| Mantras | [Upload references](upload_mantra_references.py), [generate originals](generate_mantra_vocals.py), then [create variations](generate_mantra_variations.py). |
| Nordic folk | [Upload references](upload_norse_references.py), [generate originals](generate_norse_vocals.py) or [create variations](generate_norse_variations.py). |
| Ambients | Generate [short events and activities](generate_new_ambients.py) or [longer instrumental pieces](generate_meditation_ambients.py) from text prompts. |

Read the introduction at the top of the relevant script before running it.
Some tools fill a fixed batch; others add new tracks on each run. Manifests
record progress and can help avoid duplicate paid requests. Check the
provider's history before retrying an interrupted request. Review manifests
before publishing: they can contain prompts, filenames and provider IDs.

## Troubleshooting

- **A package is missing even after installation.** Run the check below in
  the project directory. Compare the printed executable with the interpreter
  selected in your editor.
- **Steam Audio fails to load.** Check that `phonon.dll` is beside
  `steam_audio_renderer.py`, that you have the other bundled DLLs and that
  Python is 64-bit. Check `startup.log` for the failing path.
- **The noise plays but a recording doesn't.** Check `audio-diagnostics.log`
  for the resolved path and decoder messages. Make sure the checkout contains
  actual playable MP3s. For guided audio, check the scenario and the directory
  from which you loaded it.
- **A short export never reaches the tones.** Check when the fade ends or
  how long the guided introduction lasts. To hear the tone layer immediately,
  use the long-passage preview rather than waiting for the handoff.

```powershell
.\.venv\Scripts\python.exe -c "import sys, numpy, scipy, sounddevice, av, PySide6, mutagen; print(sys.executable)"
```
