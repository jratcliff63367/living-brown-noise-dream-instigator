"""Living Brown Noise guided sequences. Python 3.10+.

No device or Qt dependency in the conductor. Audio is decoded off the audio
thread, then the same sample-clock conductor serves audition and export.
JSON schema version 1: named scenarios containing sequential voice, physiology,
pause, tuning, and tones events. All times are seconds; paths are relative to the JSON.
Tone loops and voice recordings are prepared on a worker, never in the callback.
"""
from __future__ import annotations

import copy
import long_meditation as longtones
import tone_synthesis
import guided_tuning as tuning
from audio_diagnostics import note as diagnostic_note, trace, asset, open_audio
import json
import math
import queue
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from guided_tones import (REFERENCE_TEST_DISABLED, TONES, LIMITS as TONE_LIMITS, LIVE_KEYS, TonePlayback,
                          validate_tones, prepare_tones, binaural_scenario)


PROJECT_DIRECTORY = Path(__file__).resolve().parent
# The guided sequence now contains twelve minutes of stereo chant recordings.
# Keep preparation bounded, with enough room at 44.1/48 kHz for the whole lesson.
PREPARED_AUDIO_LIMIT_BYTES = 1024 * 1024 * 1024


def project_path(value):
    """Rebase legacy project-owned absolute paths without touching the old drive.

    Paths outside this project remain explicit external paths. Relative saved
    base directories are always relative to the script, never the process cwd.
    """
    from pathlib import PureWindowsPath
    text = str(value).replace("\\", "/")
    windows = PureWindowsPath(text)
    absolute = windows.is_absolute() or Path(text).is_absolute()
    if not absolute:
        return PROJECT_DIRECTORY / text
    parts = text.split("/")
    matches = [i for i, part in enumerate(parts)
               if part.casefold() == PROJECT_DIRECTORY.name.casefold()]
    if matches:
        suffix = parts[matches[-1] + 1:]
        if ".." not in suffix:
            new = PROJECT_DIRECTORY.joinpath(*suffix)
            if str(new).replace("\\", "/").casefold() != text.casefold():
                diagnostic_note("GUIDED PATH REBASED", old=str(value), new=str(new))
            return new
    return Path(value)


def saved_base_path(base):
    """Keep project-owned settings portable; retain external directories."""
    try:
        return Path(base).relative_to(PROJECT_DIRECTORY).as_posix()
    except ValueError:
        return str(base)


def audio_path(base, value):
    from pathlib import PureWindowsPath
    if Path(value).is_absolute() or PureWindowsPath(str(value)).is_absolute():
        return project_path(value).resolve()
    return (Path(base) / value).resolve()


PHYSIOLOGY = {
    "type": "physiology",
    "fade_in_seconds": 15.0, "fade_out_seconds": 30.0,
    "heart_start_bpm": 110.0, "heart_end_bpm": 50.0,
    "heart_level_db": -12.0, "breath_level_db": -12.0,
    "curve": "ease_out", "curve_strength": 3.0,
    "breath_audio": "exertion-cooldown-breathing.mp3",
}
VOICE = {
    "type": "voice", "mantra": "female-om-chant.mp3",
    "voice": "voice-intro.mp3", "mantra_volume": 1.0,
    "voice_volume": 1.0, "pause_after_mantra_seconds": 3.0,
    "pause_after_voice_seconds": 8.0,
}


def long_scenario():
    original = binaural_scenario()
    # Preserve the lesson and first meditation; replace its closing farewell.
    events = [dict(VOICE, voice="exertion-cooldown-voice-intro.mp3"),
              copy.deepcopy(PHYSIOLOGY),
              {"type": "pause", "duration_seconds": 20.0}]
    events += [copy.deepcopy(tuning.DEFAULTS),
               {"type": "pause", "duration_seconds": 20.0}]
    events += original["events"][:-3]
    events += [{"type": "pause", "duration_seconds": 20.0}, dict(longtones.DEFAULTS)]
    return {"name": "Long binaural meditation", "events": events}


def example_document():
    return {
        "version": 1,
        "default_scenario": "Binaural tone meditation",
        "scenarios": [
            binaural_scenario(),
            tuning.scenario(),
            {"name": "General introduction", "events": [copy.deepcopy(VOICE)]},
            {"name": "Exertion cooldown", "events": [
                dict(VOICE, voice="exertion-cooldown-voice-intro.mp3"),
                copy.deepcopy(PHYSIOLOGY),
                {"type": "pause", "duration_seconds": 30.0},
            ]},
        ],
    }


def number(event, key, low, high):
    value = event.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{key} must be a number")
    value = float(value)
    if not math.isfinite(value) or not low <= value <= high:
        raise ValueError(f"{key} must be between {low:g} and {high:g}")
    return value


def validate_event(event):
    if not isinstance(event, dict):
        raise ValueError("Each event must be an object")
    kind = event.get("type")
    if kind == "tuning":
        return tuning.validate(event)
    if kind == "long_tones":
        return longtones.validate(event)
    if kind == "tones":
        return validate_tones(event)
    defaults = VOICE if kind == "voice" else PHYSIOLOGY if kind == "physiology" else {}
    event = dict(event)
    # Version-1 scripts/settings used a dB swing on the brown-noise bed.
    # Migrate it to a separate airflow level; 12 dB swing maps to -12 dB.
    if kind == "physiology" and "breath_depth_db" in event:
        old_depth = number(event, "breath_depth_db", 0, 24)
        event.setdefault("breath_level_db", old_depth - 24.0)
        del event["breath_depth_db"]
    # Read old settings without retaining obsolete sampler/rate/duration fields.
    if kind == "physiology":
        for key in ("breath_stretch_limit", "breath_active_fraction", "breath_samples",
                    "breath_start_bpm", "breath_end_bpm", "duration_seconds"):
            event.pop(key, None)
    e = {**defaults, **event}
    if kind == "voice":
        if not isinstance(e.get("mantra"), str):
            raise ValueError("mantra must be a filename or an empty string for speech only")
        if not isinstance(e.get("voice"), str) or not e["voice"].strip():
            raise ValueError("Every voice event needs a voice filename")
        for key in ("mantra_volume", "voice_volume"):
            e[key] = number(e, key, 0, 2)
        for key in ("pause_after_mantra_seconds", "pause_after_voice_seconds"):
            e[key] = number(e, key, 0, 3600)
    elif kind == "physiology":
        for key in ("fade_in_seconds", "fade_out_seconds"):
            e[key] = number(e, key, 0.1, 3600)
        for key in ("heart_start_bpm", "heart_end_bpm"):
            e[key] = number(e, key, 30, 180)
        e["heart_level_db"] = number(e, "heart_level_db", -60, 24)
        e["breath_level_db"] = number(e, "breath_level_db", -48, 6)
        e["curve_strength"] = number(e, "curve_strength", 0.1, 8)
        if not isinstance(e["breath_audio"], str) or not e["breath_audio"].strip():
            raise ValueError("breath_audio must name a recording")
        if e["curve"] not in ("linear", "ease_out"):
            raise ValueError("curve must be linear or ease_out")
    elif kind == "pause":
        e["duration_seconds"] = number(e, "duration_seconds", 0.01, 86400)
    else:
        raise ValueError(f"Unknown event type: {kind!r}")
    allowed = set(defaults) if defaults else {"type", "duration_seconds"}
    if set(e) - allowed:
        raise ValueError(f"Unknown {kind} fields: {', '.join(sorted(set(e) - allowed))}")
    return e


def validate_document(document):
    if not isinstance(document, dict) or document.get("version") != 1:
        raise ValueError("Expected guided JSON version 1")
    scenarios = document.get("scenarios")
    if not isinstance(scenarios, list) or not scenarios:
        raise ValueError("scenarios must be a nonempty list")
    result = copy.deepcopy(document)
    names = set()
    for s in result["scenarios"]:
        if not isinstance(s, dict) or not isinstance(s.get("name"), str) or not s["name"].strip():
            raise ValueError("Each scenario needs a name")
        if s["name"] in names:
            raise ValueError("Scenario names must be unique")
        names.add(s["name"])
        if not isinstance(s.get("events"), list) or not s["events"]:
            raise ValueError(f"{s['name']}: events must be a nonempty list")
        s["events"] = [validate_event(e) for e in s["events"]]
        longs = [i for i,e in enumerate(s["events"]) if e["type"] == "long_tones"]
        if longs and longs != [len(s["events"])-1]:
            raise ValueError("Long meditation must be the final event, once per scenario")
    if result.get("default_scenario", result["scenarios"][0]["name"]) not in names:
        raise ValueError("default_scenario is not a scenario name")
    return result


def upgrade_document(document):
    """Add breathwork to the known long scenario without resetting its tuning.

    Idempotent for both restored GUI settings and old JSON imports. Custom
    scenarios keep their authored order; they can use a tuning event explicitly.
    """
    d = validate_document(document)
    for s in d["scenarios"]:
        if s["name"] != "Long binaural meditation":
            continue
        events = s["events"]
        if not any(e["type"] == "physiology" for e in events):
            cooldown = next((x for x in d["scenarios"] if x["name"] == "Exertion cooldown"), None)
            prefix = copy.deepcopy(cooldown["events"]) if cooldown else [
                dict(VOICE, voice="exertion-cooldown-voice-intro.mp3"), copy.deepcopy(PHYSIOLOGY)]
            while prefix and prefix[-1]["type"] == "pause":
                prefix.pop()
            events[:0] = prefix + [{"type": "pause", "duration_seconds": 20.0}]
        if not any(e["type"] == "tuning" for e in events):
            at = next(i for i, e in enumerate(events) if e["type"] == "physiology") + 1
            if at < len(events) and events[at]["type"] == "pause":
                at += 1
            else:
                events.insert(at, {"type": "pause", "duration_seconds": 20.0})
                at += 1
            events[at:at] = [copy.deepcopy(tuning.DEFAULTS), {"type": "pause", "duration_seconds": 20.0}]
    if not any(s["name"] == "Finding your rhythm" for s in d["scenarios"]):
        d["scenarios"].append(tuning.scenario())
    return validate_document(d)


def ease(x):
    return 0.5 - 0.5 * np.cos(np.pi * np.clip(x, 0, 1))


def physiology_curves(event, seconds):
    """Recover to endpoint before exit fade; exit hands control back to baseline."""
    d = event["_audio_duration_seconds"]
    fi, fo = event["fade_in_seconds"], event["fade_out_seconds"]
    u = np.clip((seconds - fi) / max(1e-9, event.get("_rate_end_seconds", d - fo) - fi), 0, 1)
    if event["curve"] == "ease_out":
        k = event["curve_strength"]
        u = -np.expm1(-k * u) / -math.expm1(-k)
    weight = ease(seconds / fi) * ease((d - seconds) / fo)
    heart = event["heart_start_bpm"] + u * (event["heart_end_bpm"] - event["heart_start_bpm"])
    breath = np.zeros_like(u)  # Reserved conductor return slot; recording sets breathing.
    return weight, heart, breath


@trace("GUIDED DECODE")
def decode_audio(path, rate, cancel=None):
    """Worker-only decode; exact sample count, bounded total per unique clip."""
    import av
    chunks = []
    count = 0
    with open_audio(str(path)) as container:
        if not container.streams.audio:
            raise ValueError(f"Guided media contains no audio stream: {path}")
        stream = container.streams.audio[0]
        resampler = av.AudioResampler(format="fltp", layout="stereo", rate=rate)
        for frame in container.decode(stream):
            if cancel is not None and cancel.is_set():
                raise InterruptedError("Guided audio preparation cancelled")
            for converted in resampler.resample(frame):
                data = np.ascontiguousarray(converted.to_ndarray().T, dtype=np.float32)
                chunks.append(data)
                count += len(data)
                if count > rate * 1200:
                    raise ValueError(f"Guided clip exceeds the 20-minute limit: {path}")
        for converted in resampler.resample(None):
            chunks.append(np.ascontiguousarray(converted.to_ndarray().T, dtype=np.float32))
    if not chunks:
        raise ValueError(f"Empty audio: {path}")
    audio = np.concatenate(chunks)
    if not np.isfinite(audio).all():
        raise ValueError(f"Non-finite audio: {path}")
    diagnostic_note("GUIDED DECODED", path=str(path), frames=len(audio), rate=rate, seconds=len(audio)/rate, peak=float(np.max(np.abs(audio))))
    audio.flags.writeable = False
    return audio


@dataclass(frozen=True)
class PreparedEvent:
    kind: str
    frames: int
    spec: dict
    audio: object = None
    label: str = ""


@trace("GUIDED PREPARE")
def prepare_events(events, base_directory, sample_rate, cancel=None, decoder=decode_audio, seed=0, source_indices=None, total_seconds=None, tone_state=None, tuning_preview=None):
    """Call on loader/export worker, never GUI/audio callback. Reuses repeated clips."""
    diagnostic_note("GUIDED PREPARE REQUEST", base=str(base_directory), base_exists=Path(base_directory).is_dir(), rate=sample_rate, events=events)
    base_directory = project_path(base_directory)
    result, cache = [], {}
    synthesizer = tone_synthesis.Synthesizer(sample_rate,cancel)
    total_bytes = 0
    def load(filename):
        nonlocal total_bytes
        if cancel is not None and cancel.is_set():
            raise InterruptedError("Cancelled")
        path = audio_path(base_directory, filename)
        if path not in cache:
            if not path.is_file():
                raise FileNotFoundError(f"Guided audio file not found: {path}")
            cache[path] = decoder(path, sample_rate, cancel)
            total_bytes += cache[path].nbytes
            if total_bytes > PREPARED_AUDIO_LIMIT_BYTES:
                raise ValueError("Prepared guided audio exceeds 1 GiB; shorten or split the sequence")
        return cache[path]

    for event_index, event in enumerate(events):
        if cancel is not None and cancel.is_set():
            raise InterruptedError("Cancelled")
        e = validate_event(event)
        e["_source_index"] = event_index if source_indices is None else source_indices[event_index]
        if e["type"] == "long_tones":
            if e['include_intro']:
                intro = dict(VOICE, mantra=e['mantra'], voice=e['intro'],
                             mantra_volume=e['mantra_volume'], voice_volume=e['intro_volume'])
                result.extend(prepare_events([intro], base_directory, sample_rate, cancel, decoder, seed))
            total = round((total_seconds if total_seconds is not None else e['preview_minutes']*60)*sample_rate)
            frames = max(0, total-sum(item.frames for item in result))
            if frames:
                plan = longtones.prepare({k:v for k,v in e.items() if not k.startswith('_')},
                    frames, sample_rate, base_directory, decoder, cancel, seed, tone_state, synthesizer)
                result.append(PreparedEvent('long_tones',frames,e,plan,'Long binaural meditation'))
        elif e["type"] == "tuning":
            plan = tuning.prepare(e, sample_rate, load, preview=tuning_preview)
            result.append(PreparedEvent("tuning", plan.frames-plan.origin, e, plan, "Finding your rhythm"))
            diagnostic_note("TUNING PREPARED", seconds=(plan.frames-plan.origin)/sample_rate,
                preview=tuning_preview, sections=[(n/sample_rate, title) for n, title in plan.sections],
                cues=[(p.start/sample_rate, p.end/sample_rate, p.kind, p.cycle) for p in plan.phases],
                paced=[(p.start/sample_rate, p.end/sample_rate, p.inhale/sample_rate,
                        p.exhale/sample_rate, p.label) for p in plan.paced],
                clips=[(c.start/sample_rate, len(c.audio)/sample_rate, c.label) for c in plan.clips])
        elif e["type"] == "voice":
            for key, pause in (("mantra", "pause_after_mantra_seconds"), ("voice", "pause_after_voice_seconds")):
                if not e[key].strip():
                    continue  # No mantra and no mantra-related delay for speech-only events.
                path = audio_path(base_directory, e[key])
                if path not in cache:
                    if not path.is_file():
                        raise FileNotFoundError(f"Guided {key} file not found: {path}")
                    cache[path] = decoder(path, sample_rate, cancel)
                    total_bytes += cache[path].nbytes
                    if total_bytes > PREPARED_AUDIO_LIMIT_BYTES:
                        raise ValueError("Prepared guided audio exceeds 1 GiB; shorten or split the sequence")
                audio = cache[path]
                result.append(PreparedEvent(key, len(audio), e, audio, path.name))
                if e[pause] > 0:
                    result.append(PreparedEvent("pause", max(1, round(e[pause] * sample_rate)), {"_source_index": e.get("_source_index")}, label="Quiet interval"))
        elif e["type"] == "tones":
            plan = prepare_tones(e, sample_rate, load, lambda filename: synthesizer.filename(filename,base_directory))
            total_bytes += sum(wave.nbytes for wave in (plan.left, plan.right) if wave is not None)
            if total_bytes > PREPARED_AUDIO_LIMIT_BYTES:
                raise ValueError("Prepared guided audio exceeds 1 GiB; shorten or split the sequence")
            result.append(PreparedEvent("tones", plan.frames, e, plan,
                                        f"Tones — {e['mode']}"))
        elif e["type"] == "physiology":
            path = audio_path(base_directory, e["breath_audio"])
            if path not in cache:
                if not path.is_file():
                    raise FileNotFoundError(f"Guided breathing recording not found: {path}")
                cache[path] = decoder(path, sample_rate, cancel)
                total_bytes += cache[path].nbytes
            if total_bytes > PREPARED_AUDIO_LIMIT_BYTES:
                raise ValueError("Prepared guided audio exceeds 1 GiB; shorten or split the sequence")
            audio = cache[path]
            if not len(audio):
                raise ValueError(f"Empty breathing recording: {path}")
            actual_duration = len(audio) / sample_rate
            # The recording owns the total duration. Heartbeat reaches its
            # target after 80% of the recording, then holds until the end.
            fade_sum = e["fade_in_seconds"] + e["fade_out_seconds"]
            if fade_sum > actual_duration * 0.8:
                # Reserve room for the rate transition even for short recordings.
                scale = actual_duration * 0.8 / fade_sum
                e["fade_in_seconds"] *= scale
                e["fade_out_seconds"] *= scale
            e["_rate_end_seconds"] = min(actual_duration * 0.8,
                                         actual_duration - e["fade_out_seconds"])
            e["_audio_duration_seconds"] = actual_duration
            result.append(PreparedEvent("physiology", len(audio), e,
                                        audio, f"Recorded breathing — {path.name}"))
        else:
            result.append(PreparedEvent(e["type"], max(1, round(e["duration_seconds"] * sample_rate)), e, label=e["type"]))
    diagnostic_note("GUIDED PREPARED", events=[(e.kind, e.label, e.frames/sample_rate) for e in result])
    return tuple(result)


class GuidedEngine:
    """GUI publishes commands; only the audio/export thread owns playback state."""
    def __init__(self, sample_rate):
        self.sample_rate = int(sample_rate)
        self.heart_active = np.zeros(0, dtype=bool)
        self.heart_resets = np.zeros(0, dtype=bool)
        self.commands = queue.SimpleQueue()
        self.journal = queue.SimpleQueue()
        self.events = ()
        self.index = self.offset = self.elapsed = self.clock = 0
        self.stopping = None
        self.skip_target = None
        self.skip_attack = None
        self.status = "Ready"
        self.busy = False
        self.revision = 0
        self.live_heart_db = None
        self.smoothed_heart_db = None
        self.brown_gain = np.ones(0, dtype=np.float32)
        self.tone_player = None
        self.active_tone_index = None
        self.tuning_player = None
        self.active_tuning_index = None
        self.tuning_modulation = None
        self.allow_ambients = self.allow_vocals = self.use_instruments_as_ambients = False

    def start(self, events):
        diagnostic_note("GUIDED START QUEUED", events=len(events), busy=self.busy)
        self.commands.put(("start", events))

    def stop(self, seconds=5.0):
        self.commands.put(("stop", max(0.1, float(seconds))))

    def next_section(self):
        """Interactive only: the export engine never receives this command."""
        self.commands.put(("next", None))

    def _next_target(self):
        e = self.events[self.index]
        if e.kind == "tuning":
            for position, title in e.audio.sections:
                target = position - e.audio.origin
                if target > self.offset:
                    return self.index, target
        if e.kind == "long_tones":
            for passage in e.audio.passages:
                if passage.start > self.offset:
                    return self.index, passage.start
        source = e.spec.get("_source_index")
        target = self.index + 1
        # A mantra, its pauses, and speech form one authored section.
        while target < len(self.events) and source is not None and self.events[target].spec.get("_source_index") == source:
            target += 1
        return target, 0

    def set_heartbeat_volume(self, db):
        db = float(db)
        if not math.isfinite(db) or not -60 <= db <= 24:
            raise ValueError("Heartbeat volume must be between -60 and 24 dB")
        self.commands.put(("heart_volume", db))

    def set_tuning_parameter(self, key, value, source_index):
        if key not in tuning.LIVE:
            raise ValueError(f"{key} is not a live tuning control")
        lo, hi = tuning.RANGES[key]
        value = float(value)
        if not math.isfinite(value) or not lo <= value <= hi:
            raise ValueError(f"{key} must be between {lo} and {hi}")
        self.commands.put(("tuning_control", (key, value, source_index)))

    def set_tone_parameter(self, key, value, source_index):
        if key not in LIVE_KEYS and key not in longtones.LIVE:
            raise ValueError(f"{key} is not a live tone control")
        value = float(value)
        lo, hi = longtones.RANGES[key] if key in longtones.LIVE else TONE_LIMITS[key]
        if not math.isfinite(value) or not lo <= value <= hi:
            raise ValueError(f"{key} must be between {lo} and {hi}")
        self.commands.put(("tone_control", (key, value, source_index)))

    def drain_log(self):
        rows = []
        while True:
            try:
                rows.append(self.journal.get_nowait())
            except queue.Empty:
                return rows

    def render(self, count):
        while True:
            try:
                kind, value = self.commands.get_nowait()
            except queue.Empty:
                break
            if kind == "start":
                # GUI prevents replacement while playing: stop/fade before retesting.
                if self.busy:
                    diagnostic_note("GUIDED START IGNORED", reason="already busy")
                    continue
                self.events, self.index, self.offset, self.elapsed = value, 0, 0, 0
                self.stopping = None
                self.skip_target = self.skip_attack = None
                self.tone_player = None
                self.active_tone_index = None
                self.tuning_player = None
                self.active_tuning_index = None
                self.live_heart_db = None
                self.smoothed_heart_db = None
                self.busy = bool(value)
                self.revision += 1
                diagnostic_note("GUIDED START CONSUMED", revision=self.revision, busy=self.busy)
            elif kind == "tuning_control":
                key, value, source_index = value
                if self.tuning_player is not None and source_index == self.active_tuning_index:
                    self.tuning_player.set_parameter(key, value)
                    self.journal.put((self.clock, "GUIDED_TUNING_CONTROL", f"{key}={value:g}"))
            elif kind == "tone_control":
                key, value, source_index = value
                if self.tone_player is not None and source_index == self.active_tone_index:
                    self.tone_player.set_parameter(key, value)
                    self.journal.put((self.clock, "GUIDED_TONE_CONTROL", f"{key}={value:g}"))
            elif kind == "heart_volume":
                if self.busy:
                    self.live_heart_db = value
                    self.journal.put((self.clock, "GUIDED_HEART_VOLUME", f"{value:.1f} dB"))
            elif kind == "next" and self.busy and self.stopping is None:
                self.skip_target = self._next_target()
                self.stopping = [0, max(1, round(2.0 * self.sample_rate))]
                self.journal.put((self.clock, "GUIDED_SKIP", "Fading to next section"))
            elif kind == "stop" and self.busy:
                self.skip_target = None
                if self.stopping is not None: continue
                self.stopping = [0, max(1, round(value * self.sample_rate))]
        out = np.zeros((count, 2), dtype=np.float32)
        self.brown_gain = np.ones(count, dtype=np.float32)
        self.tone_presence = np.zeros(count, dtype=np.float32)
        self.tuning_modulation = None
        weight = np.zeros(count, dtype=np.float32)
        heart = np.zeros(count, dtype=np.float32)
        breath = np.zeros(count, dtype=np.float32)
        heart_db = np.zeros(count, dtype=np.float32)
        breath_db = np.zeros(count, dtype=np.float32)
        self.heart_active = np.zeros(count, dtype=bool)
        self.heart_resets = np.zeros(count, dtype=bool)
        self.allow_ambients = self.allow_vocals = self.use_instruments_as_ambients = False
        written = 0
        while written < count and self.busy:
            e = self.events[self.index]
            if self.offset == 0:
                diagnostic_note("GUIDED EVENT RENDER", kind=e.kind, label=e.label, seconds=e.frames/self.sample_rate, spec=e.spec)
                self.journal.put((self.clock + written, "GUIDED", e.label))
                self.active_tone_index = e.spec.get("_source_index") if e.kind in ("tones", "long_tones") else None
                self.tone_player = (longtones.Playback(e.audio,e.spec,self.sample_rate) if e.kind == "long_tones" else TonePlayback(e.audio,e.spec,self.sample_rate) if e.kind == "tones" else None)
                self.tuning_player = tuning.Playback(e.audio, e.spec, self.sample_rate) if e.kind == "tuning" else None
                self.active_tuning_index = e.spec.get("_source_index") if e.kind == "tuning" else None
            n = min(count - written, e.frames - self.offset)
            if self.stopping is not None:
                n = min(n, max(0, self.stopping[1]-self.stopping[0]-written))
                if n == 0: break
            sl = slice(written, written + n)
            positions = np.arange(self.offset, self.offset + n)
            if e.kind in ("mantra", "voice"):
                gain = e.spec[e.kind + "_volume"]
                if e.kind == "mantra":
                    envelope = ease(positions / max(1, e.frames - 1))
                else:
                    envelope = np.ones(n)
                # 8 ms de-click only; spoken words otherwise retain fixed volume.
                edge = max(1, round(self.sample_rate * 0.008))
                envelope *= np.minimum(1, positions / edge)
                envelope *= np.minimum(1, (e.frames - 1 - positions) / edge)
                out[sl] = e.audio[self.offset:self.offset+n] * (gain * envelope[:, None])
            elif e.kind == "tuning":
                out[sl], mod = self.tuning_player.render(self.offset, n)
                if self.tuning_modulation is None:
                    self.tuning_modulation = tuning.Modulation.zeros(count)
                self.tuning_modulation.put(sl, mod)
                for position, label in self.tuning_player.started:
                    self.journal.put((self.clock+written+position-self.offset, "GUIDED_TUNING", label))
                self.tuning_player.started.clear()
            elif e.kind == "long_tones":
                self.allow_ambients = e.spec['allow_ambients']
                self.allow_vocals = e.spec['allow_vocals']
                self.use_instruments_as_ambients = e.spec['use_instruments_as_ambients']
                out[sl], self.brown_gain[sl] = self.tone_player.render(self.offset,n)
                self.tone_presence[sl] = self.tone_player.tone_presence
                for position, pair in self.tone_player.started:
                    self.journal.put((self.clock+written+position-self.offset,'TONE_PASSAGE',pair))
                self.tone_player.started.clear()
            elif e.kind == "tones":
                out[sl], self.brown_gain[sl] = self.tone_player.render(self.offset, n)
                self.tone_presence[sl] = self.tone_player.tone_presence
                for mark, message in ((e.audio.voice_start, "Fifth narration"),
                                      (e.audio.meditation_start, "Evolving tone meditation")):
                    if e.spec["mode"] == "meditation" and self.offset <= mark < self.offset+n:
                        if message == "Fifth narration" and e.audio.voice is None:
                            continue
                        self.journal.put((self.clock+written+mark-self.offset, "GUIDED_TONES", message))
                if self.offset//(10*self.sample_rate) != (self.offset+n)//(10*self.sample_rate):
                    self.journal.put((self.clock+written+n, "GUIDED_TONE_STATE", str(self.tone_player.last)))
            elif e.kind == "physiology":
                w, h, b = physiology_curves(e.spec, positions / self.sample_rate)
                weight[sl], heart[sl], breath[sl] = w, h, b
                target_db = (e.spec["heart_level_db"] if self.live_heart_db is None
                             else self.live_heart_db)
                if self.offset == 0 or self.smoothed_heart_db is None:
                    self.smoothed_heart_db = target_db
                # 50 ms time constant; sample-clock smoothing is block-size independent.
                ramp = target_db + (self.smoothed_heart_db-target_db) * np.exp(
                    -np.arange(1, n+1) / (0.05*self.sample_rate))
                heart_db[sl] = ramp
                self.smoothed_heart_db = float(ramp[-1])
                breath_db[sl] = e.spec["breath_level_db"]
                self.heart_active[sl] = True
                if self.offset == 0: self.heart_resets[written] = True
                airflow = e.audio[self.offset:self.offset+n]
                out[sl] += airflow * (w * 10.0 ** (e.spec["breath_level_db"] / 20.0))[:, None]
            self.offset += n
            self.elapsed += n
            written += n
            self.status = f"{e.label} — {self.offset/self.sample_rate:.1f} / {e.frames/self.sample_rate:.1f}s"
            if e.kind in ("tones", "long_tones"):
                last = self.tone_player.last
                self.status += (f" | {last['phase']}; tones {last['tone_db']:.1f} dB; "
                                f"brown {last['brown_db']:.1f} dB; "
                                f"tone RMS L {last['tone_rms_left']:.4f} / R {last['tone_rms_right']:.4f}")
            if e.kind == "physiology":
                self.status += f" | heart {heart[written-1]:.1f} BPM; heartbeat volume {heart_db[written-1]:.1f} dB; breathing: original recording"
            if e.kind == "tuning":
                self.status += " | " + self.tuning_player.last
            if self.offset == e.frames:
                self.tone_player = None
                self.active_tone_index = None
                # Retain until a pending skip has restored its live parameters.
                if self.stopping is None:
                    self.tuning_player = None
                    self.active_tuning_index = None
                self.index += 1
                self.offset = 0
                if self.index == len(self.events):
                    self.busy = False
                    self.events = ()
                    self.status = "Complete — ordinary brown noise continues"
                    self.journal.put((self.clock + written, "GUIDED", "Complete"))
                if self.stopping is not None: break
        if self.skip_attack is not None:
            pos, length = self.skip_attack
            attack = ease((pos + np.arange(count)) / length)
            out *= attack[:, None]
            weight *= attack
            self.tone_presence *= attack
            self.brown_gain = 1 + (self.brown_gain-1)*attack
            if self.tuning_modulation is not None:
                self.tuning_modulation.weight *= attack
            self.skip_attack = None if pos+count >= length else [pos+count,length]
        if self.stopping is not None:
            pos, length = self.stopping
            release = 1 - ease((pos + np.arange(count)) / length)
            out *= release[:, None]
            weight *= release
            self.tone_presence *= release
            self.brown_gain = 1.0 + (self.brown_gain-1.0)*release
            if self.tuning_modulation is not None:
                self.tuning_modulation.weight *= release
            self.stopping[0] += count
            self.status = "Fading back to normal…"
            if self.stopping[0] >= length:
                target = self.skip_target
                self.skip_target = None
                self.stopping = None
                if target is not None and target[0] < len(self.events):
                    previous_tuning_index = self.active_tuning_index
                    previous_tuning_values = self.tuning_player.targets.copy() if self.tuning_player is not None else {}
                    self.index, self.offset = target
                    e = self.events[self.index]
                    self.elapsed = sum(x.frames for x in self.events[:self.index]) + self.offset
                    self.busy = True
                    self.tone_player = (longtones.Playback(e.audio,e.spec,self.sample_rate)
                                        if e.kind == 'long_tones' else None)
                    self.active_tone_index = e.spec.get('_source_index') if e.kind == 'long_tones' else None
                    self.tuning_player = tuning.Playback(e.audio, e.spec, self.sample_rate) if e.kind == "tuning" else None
                    self.active_tuning_index = e.spec.get("_source_index") if e.kind == "tuning" else None
                    if self.tuning_player is not None and self.active_tuning_index == previous_tuning_index:
                        self.tuning_player.targets.update(previous_tuning_values)
                        self.tuning_player.current.update(previous_tuning_values)
                    self.skip_attack = [0, self.sample_rate]
                    self.status = "Starting next section…"
                    self.journal.put((self.clock+count, 'GUIDED_SKIP', f'{e.label}, position {self.offset/self.sample_rate:.1f}s'))
                    self.clock += count
                    return out, weight, heart, breath, heart_db, breath_db
                self.busy = False
                self.events = ()
                self.status = "Stopped — ordinary brown noise continues"
                self.tone_player = None
                self.active_tone_index = None
                self.tuning_player = None
                self.active_tuning_index = None
                self.journal.put((self.clock + count, "GUIDED", "Stopped"))
        self.clock += count
        return out, weight, heart, breath, heart_db, breath_db


def create_panel(parent, mixer, start_audio, save_settings, float_control, saved=None):
    """Qt is imported only for the application; the conductor remains testable."""
    from PySide6.QtCore import Qt, QThread, Signal, QTimer
    from PySide6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QFormLayout,
        QCheckBox, QToolButton, QLabel, QPushButton, QComboBox, QLineEdit,
        QFileDialog, QMessageBox, QGroupBox, QPlainTextEdit)
    import threading

    class Loader(QThread):
        loaded = Signal(object)
        failed = Signal(str)

        def __init__(self, events, base, owner, source_indices=None, tuning_preview=None):
            super().__init__(owner)
            self.events, self.base = events, base
            self.source_indices = source_indices
            self.tuning_preview = tuning_preview
            self.cancel = threading.Event()

        def run(self):
            try:
                self.loaded.emit(prepare_events(self.events, self.base, int(mixer.sample_rate), self.cancel,
                    source_indices=self.source_indices, tuning_preview=self.tuning_preview))
            except Exception as exc:
                self.failed.emit(str(exc))

    class Panel(QWidget):
        def __init__(self):
            super().__init__(parent)
            self.loading = False
            self.load_error = None
            self.load_cancelled = False
            self.expected_revision = 0
            self.loader = None
            self.requested = False
            self.saved = saved or {}
            self.base = project_path(self.saved.get("base_directory") or "ceremonies/indian/guided-meditation")
            diagnostic_note("GUIDED PANEL", module=__file__, base=str(self.base), base_exists=self.base.is_dir(), enabled=self.saved.get("enabled", False))
            try:
                self.document = validate_document(self.saved.get("document") or example_document())
            except ValueError:
                self.document = example_document()
            added_tones = not any(s["name"] == "Binaural tone meditation" for s in self.document["scenarios"])
            if added_tones:
                self.document["scenarios"].append(binaural_scenario())
            added_long = not any(x['name']=='Long binaural meditation' for x in self.document['scenarios'])
            if added_long: self.document['scenarios'].append(long_scenario())
            self.document = upgrade_document(self.document)
            self.current_scenario = self.current_event = 0
            layout = QVBoxLayout(self)
            layout.setContentsMargins(0, 0, 0, 0)
            self.enabled = QCheckBox("Guided / long meditation mode")
            self.enabled.setChecked(bool(self.saved.get("enabled", False)))
            mixer.guided_enabled = self.enabled.isChecked()
            mixer.guided_mix = float(mixer.guided_enabled)
            layout.addWidget(self.enabled)
            self.expand = QToolButton()
            self.expand.setText("Guided meditation — sequence and interactive tests")
            self.expand.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
            self.expand.setCheckable(True)
            layout.addWidget(self.expand)
            self.body = QWidget()
            layout.addWidget(self.body)
            body = QVBoxLayout(self.body)
            body.setAlignment(Qt.AlignmentFlag.AlignTop)
            layout.setAlignment(Qt.AlignmentFlag.AlignTop)
            note = QLabel("Controls marked LIVE affect the selected event while it plays; timing and files apply next run. A blank/disabled mantra means speech only. Guided mode continues with brown noise after a scenario ends.")
            note.setWordWrap(True)
            body.addWidget(note)
            self.path_label = QLabel()
            self.path_label.setWordWrap(True)
            body.addWidget(self.path_label)
            row = QHBoxLayout()
            for text, fn in (("Load JSON…", self.load), ("Save JSON…", self.save)):
                b = QPushButton(text); b.clicked.connect(fn); row.addWidget(b)
            body.addLayout(row)
            self.scenario = QComboBox()
            self.scenario.addItems([s["name"] for s in self.document["scenarios"]])
            index = self.scenario.findText("Long binaural meditation" if added_long else self.saved.get("scenario", self.document.get("default_scenario", "")))
            self.scenario.setCurrentIndex(max(0, index))
            self.current_scenario = self.scenario.currentIndex()
            body.addWidget(QLabel("Scenario (also used for export from its beginning):"))
            body.addWidget(self.scenario)
            self.event = QComboBox()
            body.addWidget(QLabel("Event to edit/test:"))
            body.addWidget(self.event)
            self.voice_box = QGroupBox("Voice and optional mantra prelude")
            vf = QFormLayout(self.voice_box)
            self.files = {}
            for key, title in (("mantra", "Mantra MP3"), ("voice", "Voice MP3")):
                entry = QLineEdit()
                browse = QPushButton("Browse…")
                browse.clicked.connect(lambda checked=False, k=key: self.browse(k))
                r = QHBoxLayout(); r.addWidget(entry); r.addWidget(browse)
                vf.addRow(title, r); self.files[key] = entry
                entry.editingFinished.connect(save_settings)
            self.use_mantra = QCheckBox("Use mantra prelude")
            self.use_mantra.setChecked(True)
            self.use_mantra.toggled.connect(lambda _: save_settings())
            vf.addRow(self.use_mantra)
            self.voice_controls = {}
            for key, title, lo, hi, step, suffix in (
                ("mantra_volume", "Mantra maximum gain", 0, 2, .01, " ×"),
                ("voice_volume", "Voice fixed gain", 0, 2, .01, " ×"),
                ("pause_after_mantra_seconds", "Quiet space before speech", 0, 120, .5, " s"),
                ("pause_after_voice_seconds", "Quiet space after speech", 0, 300, .5, " s")):
                c = float_control(minimum=lo, maximum=hi, value=VOICE[key], step=step, decimals=2,
                                  suffix=suffix, on_change=lambda value: save_settings())
                vf.addRow(title, c); self.voice_controls[key] = c
            body.addWidget(self.voice_box)
            self.phys_box = QGroupBox("Heartbeat and breath transition")
            pf = QFormLayout(self.phys_box)
            self.breath_folder = QLineEdit(PHYSIOLOGY["breath_audio"])
            self.breath_folder.editingFinished.connect(save_settings)
            folder_button = QPushButton("Browse…")
            folder_button.clicked.connect(self.browse_breaths)
            folder_row = QHBoxLayout(); folder_row.addWidget(self.breath_folder); folder_row.addWidget(folder_button)
            pf.addRow("Breathing recording", folder_row)
            self.phys_controls = {}
            for key, title, lo, hi, step, suffix in (
                ("heart_level_db", "Guided heartbeat volume (LIVE)", -60, 24, .5, " dB"),
                ("breath_level_db", "Breathing recording volume", -48, 6, .5, " dB"),
                ("fade_in_seconds", "Fade into override", .1, 300, .1, " s"),
                ("fade_out_seconds", "Fade back to normal", .1, 300, .1, " s"),
                ("heart_start_bpm", "Starting heart rate", 30, 180, 1, " BPM"),
                ("heart_end_bpm", "Ending heart rate", 30, 180, 1, " BPM"),
                ("curve_strength", "Ease-out strength", .1, 8, .1, "")):
                c = float_control(minimum=lo, maximum=hi, value=PHYSIOLOGY[key], step=step,
                                  decimals=1,
                                  suffix=suffix, on_change=lambda value, k=key: self.physiology_changed(k, value))
                pf.addRow(title, c); self.phys_controls[key] = c
            self.curve = QComboBox(); self.curve.addItems(["ease_out", "linear"])
            self.curve.currentIndexChanged.connect(lambda _: save_settings())
            pf.addRow("Rate transition curve", self.curve)
            detail = QLabel("The complete breathing recording plays once at original speed. Its length sets the segment duration. Heartbeat reaches its target at 80% of the recording (or before the exit fade if earlier), then holds through the remaining audio. Both layers fade in and out together. Heartbeat volume updates live while playing; other settings apply on the next run. Background brown-noise breathing stays unchanged.")
            detail.setWordWrap(True); pf.addRow(detail)
            body.addWidget(self.phys_box)
            self.tuning_box = QGroupBox("Finding your rhythm — LBN breathing and Om chants")
            tuning_layout = QVBoxLayout(self.tuning_box)
            detail = QLabel("Three spoken breathing cycles, extended LBN-only breathing, then the mantra and humming introduction. Chants play in order, separated by paced LBN breathing. During chants, ordinary LBN respiration continues. Keep the main LBN layers enabled to hear the cues. Recordings play at original speed.")
            detail.setWordWrap(True); tuning_layout.addWidget(detail)
            self.tuning_controls = {}
            for title, expanded, items in (
                ("Listening levels", True, (
                    ("voice_volume", "Spoken guidance (LIVE)", .01, " ×"),
                    ("humming_volume", "Chant recordings (LIVE)", .01, " ×"),
                    ("mantra_volume", "Opening / returning mantra (LIVE)", .01, " ×"))),
                ("LBN breathing cues", True, (
                    ("strength", "Guided breath presence — 0 bypasses (LIVE)", .01, " ×"),
                    ("bed_level_db", "Quiet level between swells (LIVE)", .5, " dB"),
                    ("breath_depth_db", "Swell above quiet level (LIVE)", .5, " dB"),
                    ("spectral_depth", "Breath brightness (LIVE)", .01, " ×"),
                    ("width_depth", "Breath stereo width change (LIVE)", .01, " ×"))),
                ("Timing — applies next run", False, (
                    ("solo_minutes", "LBN-only breathing duration", .5, " min"),
                    ("solo_intro_pause_seconds", "Pause after breathing introduction", .5, " s"),
                    ("paced_inhale_seconds", "Paced breathing — inhale", .5, " s"),
                    ("paced_exhale_seconds", "Paced breathing — exhale", .5, " s"),
                    ("chant_gap_seconds", "LBN breathing between chants", 5, " s"),
                    ("phase_scale", "Inhale / hold / exhale time scale", .05, " ×"),
                    ("rest_scale", "Natural breathing rest scale", .05, " ×"),
                    ("transition_seconds", "Blend to / from normal LBN", .25, " s"),
                    ("cue_offset_seconds", "Breath start after spoken cue begins", .05, " s"),
                    ("pause_after_mantra_seconds", "Quiet space after mantra", .5, " s"),
                    ("humming_fade_in_seconds", "Each chant entrance fade", .5, " s"),
                    ("humming_fade_out_seconds", "Each chant exit fade", .5, " s"))),
            ):
                button = QToolButton(); button.setText(title); button.setCheckable(True)
                button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
                form_widget = QWidget(); form = QFormLayout(form_widget)
                def toggle_tuning(value, b=button, w=form_widget):
                    w.setVisible(value)
                    b.setArrowType(Qt.ArrowType.DownArrow if value else Qt.ArrowType.RightArrow)
                button.toggled.connect(toggle_tuning)
                tuning_layout.addWidget(button); tuning_layout.addWidget(form_widget)
                button.setChecked(expanded); toggle_tuning(expanded)
                for key, label, step, suffix in items:
                    lo, hi = tuning.RANGES[key]
                    control = float_control(minimum=lo, maximum=hi, value=tuning.DEFAULTS[key],
                        step=step, decimals=2, suffix=suffix,
                        on_change=lambda value, k=key: self.tuning_changed(k, value))
                    self.tuning_controls[key] = control; form.addRow(label, control)
            files_form = QFormLayout(); tuning_layout.addLayout(files_form)
            self.tuning_files = {}
            for key, label in (("mantra", "Opening mantra (blank to omit)"),
                               ("solo_intro", "LBN-only breathing introduction"),
                               ("return_mantra", "Mantra before humming introduction")):
                entry = QLineEdit(); entry.editingFinished.connect(save_settings)
                browse = QPushButton("Browse…")
                browse.clicked.connect(lambda checked=False, k=key: self.browse_tuning(k))
                row = QHBoxLayout(); row.addWidget(entry); row.addWidget(browse)
                files_form.addRow(label, row); self.tuning_files[key] = entry
            self.tuning_chants = QPlainTextEdit()
            self.tuning_chants.setPlaceholderText("One chant filename per line, in playback order")
            self.tuning_chants.setMaximumHeight(96)
            self.tuning_chants.textChanged.connect(self.tuning_playlist_changed)
            files_form.addRow("Chants — one filename per line", self.tuning_chants)
            self.tuning_voice_label = QLabel(); self.tuning_voice_label.setWordWrap(True)
            tuning_layout.addWidget(self.tuning_voice_label)
            detail = QLabel("Default swell: −4 dB quiet bed + 6 dB rise = +2 dB at its crest. Solo breathing and chant gaps use a steady 5-second inhale / 7-second exhale, without holds; both are adjustable above. Gaps start after a complete chant ends. MP3 and MP4 audio are accepted. Detailed voice timings remain editable in JSON.")
            detail.setWordWrap(True); tuning_layout.addWidget(detail)
            body.addWidget(self.tuning_box)
            self.tuning_tests = []
            for label, kind in (("Test complete tuning section", "tuning"),
                                ("Test guided breaths now (skip introductions)", "tuning_breaths"),
                                ("Test LBN-only breathing now", "tuning_solo"),
                                ("Test chants now (invitation and recordings)", "tuning_humming")):
                button = QPushButton(label)
                button.clicked.connect(lambda checked=False, k=kind: self.run_test(k))
                body.addWidget(button); self.tuning_tests.append(button)
            row = QHBoxLayout()
            self.tuning_chant_choice = QComboBox()
            self.tuning_chant_test = QPushButton("Test selected chant now")
            self.tuning_chant_test.clicked.connect(lambda: self.run_test(f"tuning_chant{self.tuning_chant_choice.currentIndex()+1}"))
            row.addWidget(self.tuning_chant_choice); row.addWidget(self.tuning_chant_test)
            self.tuning_chant_row = QWidget(); self.tuning_chant_row.setLayout(row)
            body.addWidget(self.tuning_chant_row)
            self.tone_box = QGroupBox("Tone meditation and demonstrations")
            tf = QVBoxLayout(self.tone_box)
            self.tone_mode = QComboBox(); self.tone_mode.addItems(["right", "left", "both", "meditation"])
            self.tone_mode.currentTextChanged.connect(lambda _: save_settings())
            tf.addWidget(QLabel("Mode (movement is used only in meditation mode):")); tf.addWidget(self.tone_mode)
            self.tone_files = {}
            file_form = QFormLayout(); tf.addLayout(file_form)
            for key, title in (("left_audio", "Left tone / custom WAV"), ("right_audio", "Right tone / custom WAV"),
                               ("voice", "Listening introduction (optional)")):
                entry = QLineEdit(); entry.editingFinished.connect(save_settings)
                browse = QPushButton("Browse…")
                browse.clicked.connect(lambda checked=False, k=key: self.browse_tone(k))
                row = QHBoxLayout(); row.addWidget(entry); row.addWidget(browse)
                file_form.addRow(title, row); self.tone_files[key] = entry
            self.tone_controls = {}
            groups = [
                ("Levels — live tuning", True, [
                    ("level_db", "Tone level (LIVE)", .5, " dB"),
                    ("left_trim_db", "Left level trim (LIVE)", .5, " dB"),
                    ("right_trim_db", "Right level trim (LIVE)", .5, " dB"),
                    ("presence_depth_db", "Tone ebb / flow depth (LIVE)", .5, " dB"),
                    ("brown_base_db", "Brown level during ALL tones (LIVE)", .5, " dB"),
                    ("brown_reduction_db", "Extra brown ebb / flow (LIVE)", .5, " dB")]),
                ("Movement and pitch", False, [
                    ("motion_depth", "Left / right travel (LIVE)", .01, " ×"),
                    ("pitch_drift_cents", "Pitch drift depth (LIVE)", 1, " cents"),
                    ("left_pitch_semitones", "Left pitch offset (LIVE)", .05, " semitones"),
                    ("right_pitch_semitones", "Right pitch offset (LIVE)", .05, " semitones"),
                    ("drift_seconds", "Drift time scale", 1, " s")]),
                ("Timing and embedded narration", False, [
                    ("duration_seconds", "Demo / meditation duration", 5, " s"),
                    ("fade_in_seconds", "Tone fade in", .5, " s"),
                    ("fade_out_seconds", "Tone fade out", .5, " s"),
                    ("preview_seconds", "Fixed both-ear preview before narration", 1, " s"),
                    ("voice_volume", "Listening introduction gain", .01, " ×"),
                    ("pause_after_voice_seconds", "Pause before movement starts", .5, " s")]),
            ]
            for title, expanded, items in groups:
                button = QToolButton(); button.setText(title); button.setCheckable(True)
                button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
                form_widget = QWidget(); form = QFormLayout(form_widget)
                def toggle(value, b=button, w=form_widget):
                    w.setVisible(value); b.setArrowType(Qt.ArrowType.DownArrow if value else Qt.ArrowType.RightArrow)
                button.toggled.connect(toggle)
                tf.addWidget(button); tf.addWidget(form_widget)
                button.setChecked(expanded); toggle(expanded)
                for key, title, step, suffix in items:
                    low, high = TONE_LIMITS[key]
                    control = float_control(minimum=low, maximum=high, value=TONES[key], step=step,
                        decimals=2, suffix=suffix, on_change=lambda value, k=key: self.tone_changed(k, value))
                    if key in REFERENCE_TEST_DISABLED:
                        control.setEnabled(False)
                        title = title.replace(" (LIVE)", "") + " (bypassed for test)"
                    self.tone_controls[key] = control; form.addRow(title, control)
            detail = QLabel("LBN plays during tones, following the Brown level controls and smooth entrance/exit attenuation. Per-ear trims, ebb/flow, panning, pitch offsets/drift, and narration ducking are bypassed regardless of saved values. Both source channels retain their original relative levels and play at their original pitch in their assigned ears. Shared tone level and entrance/exit fades remain active. Loop-seam validation remains disabled.")
            detail.setWordWrap(True); tf.addWidget(detail)
            body.addWidget(self.tone_box)
            self.pause = float_control(minimum=.01, maximum=3600, value=30, step=.01,
                                       decimals=2, suffix=" s", on_change=lambda _: save_settings())
            body.addWidget(self.pause)
            self.long_box = QGroupBox("Long binaural passages — fills remaining export time")
            lf = QFormLayout(self.long_box)
            self.long_files = {}
            for k,title in [('manifest','Optional generator settings manifest'),('intro','Section introduction'),('mantra','Wordless cue')]:
                w=QLineEdit(longtones.DEFAULTS[k]); w.editingFinished.connect(save_settings)
                self.long_files[k]=w;lf.addRow(title,w)
            self.long_checks = {}
            for k,title in [('include_intro','Play mantra and spoken section introduction'),
                            ('transition_mantra','Wordless mantra at each new passage'),
                            ('allow_ambients','Allow ambient effects (uses main ambient enable)'),
                            ('use_instruments_as_ambients','Use instruments as ambient sources'),
                            ('allow_vocals','Allow random vocal / instrument ceremonies')]:
                w=QCheckBox(title);w.setChecked(longtones.DEFAULTS[k]);w.toggled.connect(lambda _:save_settings())
                self.long_checks[k]=w;lf.addRow(w)
            self.long_controls={}
            titles={'passage_minutes':'Passage length','rest_minutes':'Brown-noise rest',
                'low_carrier_boost_db':'Low-frequency tone boost (LIVE)',
                'fade_minutes':'Entrance / exit fade','level_db':'Tone level (LIVE)',
                'brown_floor_db':'Minimum brown level (LIVE)', 'motion_depth':'Ear exchange depth (LIVE)',
                'motion_minutes':'Ear exchange cycle','presence_depth_db':'Tone ebb depth (LIVE)',
                'drift_minutes':'Tone ebb timescale','mantra_volume':'Mantra cue gain (LIVE)',
                'intro_volume':'Spoken intro gain','preview_minutes':'Interactive total length'}
            for k,(lo,hi) in longtones.RANGES.items():
                suffix=' min' if k.endswith('minutes') else ' dB' if k.endswith('db') else ' ×'
                step=.1 if k.endswith('minutes') else .5 if k.endswith('db') else .01
                w=float_control(minimum=lo,maximum=hi,step=step,value=longtones.DEFAULTS[k],decimals=2,suffix=suffix,
                    on_change=lambda value,key=k:self.long_changed(key,value))
                self.long_controls[k]=w;lf.addRow(titles[k],w)
            text=QLabel('Timing/files/checkboxes apply next run. Level, low-frequency boost, brown floor, movement depth, ebb depth and cue gain are LIVE. Low-frequency boost is full at 100 Hz and below, tapering to zero at 300 Hz. Brown attenuation holds steady between entrance and exit fades. Export uses its duration, not interactive length. Brown floor is relative to your normal bed; -3 dB is a modest reduction.')
            text.setWordWrap(True);lf.addRow(text);body.addWidget(self.long_box)
            self.long_test=QPushButton('Test long passages now (skip all introductions)')
            self.long_test.clicked.connect(lambda:self.run_test('long_now'));body.addWidget(self.long_test)
            self.actions = []
            for text, kind in (("Test selected voice", "voice"),
                               ("Test heartbeat + breath only", "physiology"),
                               ("Test selected tones only", "tones"),
                               ("Run selected scenario", "scenario")):
                b = QPushButton(text); b.clicked.connect(lambda checked=False, k=kind: self.run_test(k))
                body.addWidget(b); self.actions.append(b)
            self.quick_tones = QPushButton("Test meditation now (skip teaching)")
            self.quick_tones.clicked.connect(lambda: self.run_test("tones_now"))
            body.addWidget(self.quick_tones)
            self.next_button = QPushButton("Next section (gentle skip)")
            self.next_button.setToolTip("Live testing only. Fade for two seconds, then skip to the next authored section or long tone passage.")
            self.next_button.clicked.connect(self.skip_next)
            body.addWidget(self.next_button)
            self.next_button.setEnabled(False)
            self.stop_button = QPushButton("Stop guided sequence gently (5 seconds)")
            self.stop_button.clicked.connect(self.stop)
            body.addWidget(self.stop_button)
            self.status = QLabel("Ready"); self.status.setWordWrap(True); body.addWidget(self.status)
            self.expand.toggled.connect(self.toggle_panel)
            self.expand.setChecked(bool(self.saved.get("expanded", True)))
            self.toggle_panel(self.expand.isChecked())
            self.enabled.toggled.connect(self.toggle_mode)
            self.scenario.currentIndexChanged.connect(self.change_scenario)
            self.event.currentIndexChanged.connect(self.change_event)
            self.populate_events()
            self.timer = QTimer(self); self.timer.timeout.connect(self.poll); self.timer.start(100)

        def toggle_panel(self, value):
            self.body.setVisible(value)
            self.expand.setArrowType(Qt.ArrowType.DownArrow if value else Qt.ArrowType.RightArrow)
            save_settings()

        def toggle_mode(self, value):
            mixer.guided_enabled = bool(value)
            if not value:
                self.stop()
            save_settings()

        def physiology_changed(self, key, value):
            if key == "heart_level_db":
                mixer.guided.set_heartbeat_volume(value)
            save_settings()

        def tuning_changed(self, key, value):
            if key in tuning.LIVE:
                mixer.guided.set_tuning_parameter(key, value, self.current_event)
            save_settings()

        def tuning_playlist_changed(self):
            names = [p.strip() for p in self.tuning_chants.toPlainText().splitlines() if p.strip()]
            self.refresh_chant_choices(names)
            save_settings()

        def browse_tuning(self, key):
            path, _ = QFileDialog.getOpenFileName(self, "Choose tuning audio", str(self.base), "Audio (*.mp3 *.mp4 *.m4a *.wav *.flac)")
            if path:
                try: path = Path(path).relative_to(self.base).as_posix()
                except ValueError: pass
                self.tuning_files[key].setText(path); save_settings()

        def long_changed(self,key,value):
            if key in longtones.LIVE:
                mixer.guided.set_tone_parameter(key,value,self.current_event)
            save_settings()

        def tone_changed(self, key, value):
            if key in LIVE_KEYS:
                mixer.guided.set_tone_parameter(key, value, self.current_event)
            save_settings()

        def browse_tone(self, key):
            path, _ = QFileDialog.getOpenFileName(self, "Choose tone / narration", str(self.base), "Audio (*.mp3 *.wav *.flac)")
            if path:
                try: path = Path(path).relative_to(self.base).as_posix()
                except ValueError: pass
                self.tone_files[key].setText(path); save_settings()

        def read_controls(self, kind):
            if kind == "tuning":
                previous = self.document["scenarios"][self.current_scenario]["events"][self.current_event]
                e = copy.deepcopy(previous if previous["type"] == "tuning" else tuning.DEFAULTS)
                e.update({k: w.spin.value() for k, w in self.tuning_controls.items()})
                e.update({k: w.text().strip() for k, w in self.tuning_files.items()})
                e["chants"] = [p.strip() for p in self.tuning_chants.toPlainText().splitlines() if p.strip()]
                return e
            if kind == 'long_tones':
                return dict(type='long_tones', **{k:w.text().strip() for k,w in self.long_files.items()},
                    **{k:w.isChecked() for k,w in self.long_checks.items()},
                    **{k:w.spin.value() for k,w in self.long_controls.items()})
            if kind == "tones":
                previous = self.document["scenarios"][self.current_scenario]["events"][self.current_event]
                return {"type": "tones", "mode": self.tone_mode.currentText(),
                        "seed": previous.get("seed", TONES["seed"]),
                        **{k: c.text().strip() for k, c in self.tone_files.items()},
                        **{k: c.spin.value() for k, c in self.tone_controls.items()}}
            if kind == "voice":
                return {"type": kind, **{k: (c.text().strip() if k != "mantra" or self.use_mantra.isChecked() else "") for k, c in self.files.items()},
                        **{k: c.spin.value() for k, c in self.voice_controls.items()}}
            if kind == "physiology":
                return {"type": kind, **{k: c.spin.value() for k, c in self.phys_controls.items()},
                        "curve": self.curve.currentText(), "breath_audio": self.breath_folder.text().strip()}
            return {"type": "pause", "duration_seconds": self.pause.spin.value()}

        def commit(self):
            events = self.document["scenarios"][self.current_scenario]["events"]
            kind = events[self.current_event]["type"]
            events[self.current_event] = self.read_controls(kind)

        def populate_events(self):
            events = self.document["scenarios"][self.current_scenario]["events"]
            self.event.blockSignals(True); self.event.clear()
            self.event.addItems([f"{i+1}. {e['type']} — " + ("Finding your rhythm" if e["type"] == "tuning" else e.get('mode', e.get('voice', e.get('breath_audio', 'quiet interval')))) for i, e in enumerate(events)])
            self.event.blockSignals(False); self.current_event = 0
            self.show_event()
            self.path_label.setText(f"Audio paths relative to: {self.base}")

        def show_event(self):
            e = self.document["scenarios"][self.current_scenario]["events"][self.current_event]
            kind = e["type"]
            self.long_box.setVisible(kind == 'long_tones')
            self.long_test.setVisible(kind == 'long_tones')
            self.voice_box.setVisible(kind == "voice")
            self.phys_box.setVisible(kind == "physiology")
            self.tuning_box.setVisible(kind == "tuning")
            for button in self.tuning_tests: button.setVisible(kind == "tuning")
            self.tuning_chant_row.setVisible(kind == "tuning")
            self.tone_box.setVisible(kind == "tones")
            self.pause.setVisible(kind == "pause")
            if kind == "tuning":
                for key, w in self.tuning_controls.items(): w.set_value(e[key], notify=False)
                for key, w in self.tuning_files.items(): w.setText(e[key])
                self.tuning_chants.blockSignals(True)
                self.tuning_chants.setPlainText("\n".join(e["chants"]))
                self.tuning_chants.blockSignals(False)
                self.refresh_chant_choices(e["chants"])
                self.tuning_voice_label.setText("Narration files: " + ", ".join(e["voice_files"]))
            elif kind == 'long_tones':
                for k,w in self.long_files.items(): w.setText(e[k])
                for k,w in self.long_checks.items():
                    w.blockSignals(True);w.setChecked(e[k]);w.blockSignals(False)
                for k,w in self.long_controls.items(): w.set_value(e[k],notify=False)
            elif kind == "voice":
                for k, c in self.files.items(): c.setText(e[k] or (VOICE["mantra"] if k == "mantra" else ""))
                self.use_mantra.blockSignals(True); self.use_mantra.setChecked(bool(e["mantra"]))
                self.use_mantra.blockSignals(False)
                for k, c in self.voice_controls.items(): c.set_value(e[k], notify=False)
            elif kind == "tones":
                e = validate_tones(e)
                self.tone_mode.blockSignals(True); self.tone_mode.setCurrentText(e["mode"])
                self.tone_mode.blockSignals(False)
                for k, c in self.tone_files.items(): c.setText(e[k])
                for k, c in self.tone_controls.items(): c.set_value(e[k], notify=False)
            elif kind == "physiology":
                self.breath_folder.setText(e["breath_audio"])
                for k, c in self.phys_controls.items():
                    # JSON can use the full validated range, beyond the initial slider span.
                    if e[k] > c.maximum:
                        c.maximum = e[k]; c.spin.setMaximum(e[k])
                        c.slider.setMaximum(round((c.maximum-c.minimum)/c.step))
                    c.set_value(e[k], notify=False)
                self.curve.blockSignals(True); self.curve.setCurrentText(e["curve"])
                self.curve.blockSignals(False)
            else:
                if e["duration_seconds"] > self.pause.maximum:
                    self.pause.maximum = e["duration_seconds"]
                    self.pause.spin.setMaximum(self.pause.maximum)
                    self.pause.slider.setMaximum(round((self.pause.maximum-self.pause.minimum)/self.pause.step))
                self.pause.set_value(e["duration_seconds"], notify=False)
            self.actions[0].setVisible(kind == "voice")
            self.actions[1].setVisible(kind == "physiology")
            self.actions[2].setVisible(kind == "tones")
            self.quick_tones.setVisible(kind == "tones")

        def change_scenario(self, index):
            if index < 0: return
            self.commit(); self.current_scenario = index; self.populate_events(); save_settings()

        def refresh_chant_choices(self, names):
            current = self.tuning_chant_choice.currentIndex()
            self.tuning_chant_choice.clear()
            self.tuning_chant_choice.addItems([f"Chant {i}: {Path(p).name}" for i, p in enumerate(names, 1)])
            if names: self.tuning_chant_choice.setCurrentIndex(max(0, min(current, len(names)-1)))

        def change_event(self, index):
            if index < 0: return
            self.commit(); self.current_event = index; self.show_event(); save_settings()

        def browse(self, key):
            path, _ = QFileDialog.getOpenFileName(self, "Choose guided audio", str(self.base), "Audio (*.mp3 *.wav *.flac);;All files (*)")
            if path:
                try: path = str(Path(path).relative_to(self.base))
                except ValueError: pass
                self.files[key].setText(path); save_settings()

        def browse_breaths(self):
            path, _ = QFileDialog.getOpenFileName(self, "Choose breathing recording", str(self.base / self.breath_folder.text()), "Audio (*.mp3 *.wav *.flac);;All files (*)")
            if path:
                try: path = str(Path(path).relative_to(self.base))
                except ValueError: pass
                self.breath_folder.setText(path); save_settings()

        def snapshot(self):
            self.commit()
            return {"enabled": self.enabled.isChecked(), "expanded": self.expand.isChecked(),
                    "base_directory": saved_base_path(self.base), "document": copy.deepcopy(self.document),
                    "scenario": self.scenario.currentText()}

        def export_config(self):
            state = self.snapshot()
            if not state["enabled"]: return None
            d = validate_document(state["document"])
            s = next(s for s in d["scenarios"] if s["name"] == state["scenario"])
            return {"name": s["name"], "events": s["events"], "base_directory": str(self.base)}

        def load(self):
            if self.loading or mixer.guided.busy or self.requested: return
            path, _ = QFileDialog.getOpenFileName(self, "Load guided sequence", str(self.base), "JSON (*.json)")
            if not path: return
            try:
                d = upgrade_document(json.loads(Path(path).read_text(encoding="utf-8-sig")))
                self.document, self.base = d, Path(path).resolve().parent
                self.scenario.blockSignals(True); self.scenario.clear()
                self.scenario.addItems([s["name"] for s in d["scenarios"]])
                i = self.scenario.findText(d.get("default_scenario", ""))
                self.scenario.setCurrentIndex(max(0, i)); self.scenario.blockSignals(False)
                self.current_scenario = self.scenario.currentIndex(); self.populate_events(); save_settings()
            except Exception as exc: QMessageBox.warning(self, "Guided JSON", str(exc))

        def save(self):
            try:
                self.commit(); d = validate_document(self.document)
                path, _ = QFileDialog.getSaveFileName(self, "Save guided sequence", str(self.base / "guided-meditation.json"), "JSON (*.json)")
                if not path: return
                target = Path(path).resolve()
                if not target.suffix: target = target.with_suffix(".json")
                import os
                for s in d["scenarios"]:
                    for e in s["events"]:
                        if e["type"] == "tuning":
                            def rebase_tuning(value):
                                if not value.strip(): return value
                                absolute = audio_path(self.base, value)
                                try: return Path(os.path.relpath(absolute, target.parent)).as_posix()
                                except ValueError: return str(absolute)
                            e["voice_files"] = [rebase_tuning(p) for p in e["voice_files"]]
                            e["chants"] = [rebase_tuning(p) for p in e["chants"]]
                            for key in ("mantra", "solo_intro", "return_mantra"): e[key] = rebase_tuning(e[key])
                        if e["type"] in ("voice", "physiology", "tones", "long_tones"):
                            keys = ({"voice": ("mantra", "voice"), "physiology": ("breath_audio",),
                                     "tones": ("left_audio", "right_audio", "voice"),
                                     "long_tones": ("manifest", "intro", "mantra")})[e["type"]]
                            for k in keys:
                                if not e[k].strip(): continue
                                absolute = audio_path(self.base, e[k])
                                try: e[k] = Path(os.path.relpath(absolute, target.parent)).as_posix()
                                except ValueError: e[k] = str(absolute)
                d["default_scenario"] = self.scenario.currentText()
                target.write_text(json.dumps(d, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
                self.document, self.base = d, target.parent
                self.show_event(); self.path_label.setText(f"Audio paths relative to: {self.base}"); save_settings()
            except Exception as exc: QMessageBox.warning(self, "Save guided JSON", str(exc))

        def run_test(self, kind):
            diagnostic_note("GUIDED TEST CLICK", kind=kind, loading=self.loading, busy=mixer.guided.busy, requested=self.requested, base=str(self.base))
            if self.loading or mixer.guided.busy or self.requested: return
            if getattr(parent, "export_worker", None) is not None:
                QMessageBox.information(self, "Export running", "Wait for the current export before live testing."); return
            try:
                self.commit()
                events = (self.document["scenarios"][self.current_scenario]["events"]
                          if kind == "scenario" else [self.read_controls("tuning" if kind.startswith("tuning_") else "long_tones" if kind == "long_now" else "tones" if kind == "tones_now" else kind)])
                if kind == "long_now": events = [dict(events[0],include_intro=False)]
                if kind == "tones_now":
                    events = [dict(events[0], mode="meditation", voice="",
                                   preview_seconds=0.0, pause_after_voice_seconds=0.0)]
                events = [validate_event(e) for e in events]
                self.load_cancelled = False
                self.load_error = None
                self.loading = True; self.status.setText("Preparing recordings and selected tones in the background…")
                self.loader = Loader(copy.deepcopy(events), self.base, self,
                                     None if kind == "scenario" else [self.current_event],
                                     kind.removeprefix("tuning_") if kind.startswith("tuning_") else None)
                self.loader.loaded.connect(self.loaded)
                self.loader.failed.connect(self.failed)
                self.loader.finished.connect(self.loader.deleteLater)
                self.loader.start()
            except Exception as exc: self.failed(str(exc))

        def loaded(self, events):
            diagnostic_note("GUIDED LOADER DELIVERED", events=len(events), cancelled=self.load_cancelled)
            self.loading = False; self.loader = None
            if self.load_cancelled:
                self.status.setText("Preparation cancelled")
                return
            self.enabled.setChecked(True)
            self.requested = True
            self.expected_revision = mixer.guided.revision + 1
            mixer.guided.start(events)
            diagnostic_note("GUIDED AUDIO DEVICE START REQUEST")
            start_audio()
            diagnostic_note("GUIDED AUDIO DEVICE START RETURNED")
            save_settings()

        def failed(self, message):
            diagnostic_note("GUIDED UI FAILURE", message=message)
            self.loading = False; self.loader = None
            self.load_error = message
            self.status.setText(message)

        def skip_next(self):
            if self.loading or getattr(parent, 'export_worker', None) is not None: return
            mixer.guided.next_section()

        def stop(self):
            self.load_cancelled = True
            if self.loader is not None:
                self.loader.cancel.set()
            mixer.guided.stop(5)

        def poll(self):
            import time
            now = time.monotonic()
            if now - getattr(self, "_diagnostic_time", 0) >= 10:
                self._diagnostic_time = now
                diagnostic_note("GUIDED STATUS", loading=self.loading, requested=self.requested, busy=mixer.guided.busy, clock=mixer.guided.clock, status=mixer.guided.status, enabled=self.enabled.isChecked(), guided_mix=getattr(mixer, "guided_mix", None), error=self.load_error)
            if self.requested and mixer.guided.revision >= self.expected_revision:
                self.requested = False
            if not self.loading and not self.load_error and (mixer.guided.busy or self.requested or mixer.guided.status != "Ready"):
                self.status.setText(mixer.guided.status)
            busy = self.loading or mixer.guided.busy or self.requested
            for b in self.actions: b.setEnabled(not busy)
            for b in self.tuning_tests: b.setEnabled(not busy)
            self.tuning_chant_test.setEnabled(not busy)
            self.tuning_chant_choice.setEnabled(not busy)
            self.quick_tones.setEnabled(not busy)
            self.long_test.setEnabled(not busy)
            self.next_button.setEnabled(mixer.guided.busy and not self.loading and mixer.guided.stopping is None
                                        and getattr(parent,'export_worker',None) is None)
            self.scenario.setEnabled(not busy)

        def shutdown(self):
            self.load_cancelled = True
            self.timer.stop()
            # A queued success signal can arrive just before QThread.finished.
            # Keep every still-live loader safe through application shutdown.
            for loader in self.findChildren(Loader):
                loader.cancel.set()
                loader.wait()

    return Panel()
