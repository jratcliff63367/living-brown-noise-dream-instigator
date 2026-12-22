"""Guide the listener from spoken breathing cues into an Om sing-along.

Finding your rhythm uses the rise and fall of the brown noise to signal
each breath. It times those changes to the narration, carries the rhythm
through a voice-free interval, then plays the recorded chants with breathing
breaks between them. The earlier exertion recording is a separate event.
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np


DEFAULTS = {
    "type": "tuning",
    "voice_files": [f"TUNING{i:02d}.mp3" for i in range(1, 15)],
    "mantra": "female-om-chant.mp3",
    "solo_intro": "breathing-solo.mp3",
    "return_mantra": "female-om-chant.mp3",
    "chants": ["CHANT01.mp3", "CHANT02.mp3", "CHANT03.mp4"],
    "solo_minutes": 5.0,
    "solo_intro_pause_seconds": 3.0,
    "paced_inhale_seconds": 5.0,
    "paced_exhale_seconds": 7.0,
    "chant_gap_seconds": 60.0,
    "mantra_volume": 0.75,
    "voice_volume": 1.0,
    "humming_volume": 0.7,
    "strength": 1.0,
    "bed_level_db": -4.0,
    "breath_depth_db": 6.0,
    "spectral_depth": 0.85,
    "width_depth": 0.2,
    "phase_scale": 1.0,
    "rest_scale": 1.0,
    "transition_seconds": 2.0,
    "cue_offset_seconds": 0.1,
    "pause_after_mantra_seconds": 3.0,
    "humming_fade_in_seconds": 12.0,
    "humming_fade_out_seconds": 20.0,
    # Anchors below are relative to the start of TUNING01, excluding the mantra.
    # They preserve the measured reference pacing. Longer replacement speech
    # pushes later cues back instead of being cut off or played faster.
    "timing": {
        "how_to_follow_at_seconds": 35.0,
        "first_breath_intro_at_seconds": 61.0,
        "first_breath_at_seconds": 65.8,
        "settling_voice_after_last_breath_seconds": 7.9,
        "humming_reminder_after_intro_seconds": 43.2,
        "humming_invitation_after_intro_seconds": 49.4,
        "humming_after_intro_seconds": 51.4,
        "finish_voice_after_humming_seconds": 0.1,
        "rest_voice_after_humming_seconds": 3.8,
        "closing_voice_after_humming_seconds": 19.4,
        "end_after_humming_seconds": 43.0,
    },
    "cycles": [
        {"inhale_seconds": 6.3, "hold_seconds": 4.4, "exhale_seconds": 7.2, "rest_seconds": 33.2},
        {"inhale_seconds": 6.8, "hold_seconds": 4.1, "exhale_seconds": 7.9, "rest_seconds": 25.8},
        {"inhale_seconds": 5.9, "hold_seconds": 3.5, "exhale_seconds": 7.2, "rest_seconds": 51.5},
    ],
}

RANGES = {
    "mantra_volume": (0, 2), "voice_volume": (0, 2), "humming_volume": (0, 2),
    "strength": (0, 1), "bed_level_db": (-24, 0), "breath_depth_db": (0, 18),
    "spectral_depth": (0, 1), "width_depth": (0, 1),
    "phase_scale": (0.5, 2), "rest_scale": (0, 3),
    "transition_seconds": (0.25, 10), "cue_offset_seconds": (0, 1),
    "pause_after_mantra_seconds": (0, 120),
    "humming_fade_in_seconds": (0.1, 60), "humming_fade_out_seconds": (0.1, 60),
    "solo_minutes": (0, 30), "solo_intro_pause_seconds": (0, 60),
    "paced_inhale_seconds": (2, 20), "paced_exhale_seconds": (2, 30),
    "chant_gap_seconds": (0, 600),
}
LIVE = frozenset(("mantra_volume", "voice_volume", "humming_volume", "strength",
                  "bed_level_db", "breath_depth_db", "spectral_depth", "width_depth"))


def _number(value, key, low, high):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{key} must be a number")
    value = float(value)
    if not math.isfinite(value) or not low <= value <= high:
        raise ValueError(f"{key} must be between {low:g} and {high:g}")
    return value


def validate(event):
    event = copy.deepcopy(event)
    if "humming" in event:
        # Upgrade the former single-recording exercise, including JSON saved
        # outside the asset folder. Keep all existing respiration/level tuning.
        old_path = event.pop("humming")
        if not isinstance(old_path, str) or not old_path.strip():
            raise ValueError("Legacy tuning.humming must name a recording")
        folder = Path(old_path.replace("\\", "/")).parent
        event.setdefault("chants", [(folder/name).as_posix() for name in DEFAULTS["chants"]])
        event.setdefault("solo_intro", (folder/DEFAULTS["solo_intro"]).as_posix())
        event.setdefault("return_mantra", event.get("mantra") or (folder/DEFAULTS["return_mantra"]).as_posix())
    unknown = set(event) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"Unknown tuning fields: {', '.join(sorted(unknown))}")
    e = {**copy.deepcopy(DEFAULTS), **copy.deepcopy(event)}
    if e["type"] != "tuning":
        raise ValueError("Expected a tuning event")
    for key, bounds in RANGES.items():
        e[key] = _number(e[key], key, *bounds)
    if not isinstance(e["mantra"], str):
        raise ValueError("tuning.mantra must be a filename, or blank to omit it")
    if not isinstance(e["return_mantra"], str):
        raise ValueError("tuning.return_mantra must be a filename, or blank to omit it")
    if not isinstance(e["solo_intro"], str) or not e["solo_intro"].strip():
        raise ValueError("tuning.solo_intro must name the breathing introduction")
    if (not isinstance(e["chants"], list) or not 1 <= len(e["chants"]) <= 24
            or any(not isinstance(p, str) or not p.strip() for p in e["chants"])):
        raise ValueError("tuning.chants must be a nonempty ordered list of audio filenames")
    if (not isinstance(e["voice_files"], list) or len(e["voice_files"]) != 14
            or any(not isinstance(p, str) or not p.strip() for p in e["voice_files"])):
        raise ValueError("tuning.voice_files must list the fourteen narration files in order")
    if not isinstance(e["timing"], dict) or set(e["timing"]) - set(DEFAULTS["timing"]):
        raise ValueError("Invalid tuning timing fields")
    e["timing"] = {**DEFAULTS["timing"], **e["timing"]}
    for key, value in e["timing"].items():
        e["timing"][key] = _number(value, "timing." + key, 0, 1800)
    t = e["timing"]
    for keys in (
        ("how_to_follow_at_seconds", "first_breath_intro_at_seconds", "first_breath_at_seconds"),
        ("humming_reminder_after_intro_seconds", "humming_invitation_after_intro_seconds", "humming_after_intro_seconds"),
        ("finish_voice_after_humming_seconds", "rest_voice_after_humming_seconds", "closing_voice_after_humming_seconds", "end_after_humming_seconds"),
    ):
        if any(t[a] > t[b] for a, b in zip(keys, keys[1:])):
            raise ValueError("Tuning timeline anchors must be in their playback order")
    if not isinstance(e["cycles"], list) or len(e["cycles"]) != 3:
        raise ValueError("This narrated tuning exercise needs exactly three guided cycles")
    for cycle in e["cycles"]:
        if not isinstance(cycle, dict) or set(cycle) != set(DEFAULTS["cycles"][0]):
            raise ValueError("Each tuning cycle needs inhale_seconds, hold_seconds, exhale_seconds, rest_seconds")
        for key in cycle:
            cycle[key] = _number(cycle[key], key, 0 if key == "rest_seconds" else 0.1, 300)
    return e


def scenario():
    return {"name": "Finding your rhythm", "events": [copy.deepcopy(DEFAULTS)]}


def ease(x):
    return 0.5 - 0.5 * np.cos(np.pi * np.clip(x, 0, 1))


@dataclass(frozen=True)
class Clip:
    start: int
    audio: np.ndarray
    role: str
    label: str

    @property
    def end(self):
        return self.start + len(self.audio)


@dataclass(frozen=True)
class Phase:
    start: int
    end: int
    kind: str
    cycle: int


@dataclass(frozen=True)
class PacedBreathing:
    start: int
    end: int
    inhale: int
    exhale: int
    label: str


@dataclass(frozen=True)
class Plan:
    frames: int
    clips: tuple
    phases: tuple
    windows: tuple
    sections: tuple
    paced: tuple = ()
    origin: int = 0

    def preview(self, name):
        if name is None:
            return self
        label = {"breaths": "Guided breath 1", "solo": "LBN-only breathing",
                 "humming": "Humming invitation"}.get(name)
        if name.startswith("chant") and name[5:].isdigit():
            label = "Chant " + str(int(name[5:]))
        start = next((position for position, title in self.sections if title == label), None)
        if start is None:
            raise ValueError(f"This tuning section has no {name!r} preview")
        return replace(self, origin=start)


def prepare(spec, rate, load, preview=None):
    """Worker only. Keep shared immutable source arrays, not a long baked mix."""
    voices = [load(path) for path in spec["voice_files"]]
    chants = []
    for filename in spec["chants"]:
        resolved = filename
        try:
            data = load(filename)
        except FileNotFoundError as original:
            # CHANT03 was described as .mp4. Accept either container without
            # guessing over a file that exists but fails to decode.
            suffix = Path(filename).suffix.casefold()
            if suffix not in (".mp3", ".mp4"):
                raise
            resolved = str(Path(filename).with_suffix(".mp4" if suffix == ".mp3" else ".mp3"))
            try:
                data = load(resolved)
            except FileNotFoundError:
                raise FileNotFoundError(f"{original}; also tried {resolved}") from original
        chants.append((resolved, data))
    mantra = load(spec["mantra"]) if spec["mantra"].strip() else None
    solo_intro = load(spec["solo_intro"]) if spec["solo_minutes"] > 0 else None
    return_mantra = load(spec["return_mantra"]) if solo_intro is not None and spec["return_mantra"].strip() else None
    recordings = [*voices, *(audio for _, audio in chants)]
    recordings += [audio for audio in (mantra, solo_intro, return_mantra) if audio is not None]
    if any(not len(audio) for audio in recordings):
        raise ValueError("Tuning recordings must not be empty")
    frames = lambda seconds: round(seconds * rate)
    clips, phases, windows, sections, paced = [], [], [], [], []
    t = spec["timing"]
    gap = frames(0.35)
    cursor = 0
    if mantra is not None:
        clips.append(Clip(0, mantra, "mantra", "Mantra prelude"))
        sections.append((0, "Mantra prelude"))
        cursor = len(mantra) + frames(spec["pause_after_mantra_seconds"])
    zero = cursor

    def voice(index, requested):
        nonlocal cursor
        start = max(requested, cursor)
        c = Clip(start, voices[index-1], "voice", f"TUNING{index:02d}")
        clips.append(c)
        cursor = c.end + gap
        return start

    def breathing(start, duration, label):
        end = start + frames(duration)
        paced.append(PacedBreathing(start, end,
            frames(spec["paced_inhale_seconds"]), frames(spec["paced_exhale_seconds"]), label))
        sections.append((start, label))
        return end

    sections.append((zero, "Finding your rhythm — introduction"))
    voice(1, zero)
    shift = voice(2, zero + frames(t["how_to_follow_at_seconds"])) - (zero + frames(t["how_to_follow_at_seconds"]))
    requested = zero + frames(t["first_breath_intro_at_seconds"]) + shift
    shift += voice(3, requested) - requested
    cycle_at = max(cursor, zero + frames(t["first_breath_at_seconds"]) + shift)
    transition = frames(spec["transition_seconds"])
    cue_offset = frames(spec["cue_offset_seconds"])
    last_natural = 0
    for i, cycle in enumerate(spec["cycles"], 1):
        # Preview/skip begins just before the inhale cue, with no orphaned words.
        sections.append((max(cursor, cycle_at-transition), f"Guided breath {i}"))
        phase_starts = []
        for index, kind in ((4, "inhale"), (5, "hold"), (6, "exhale")):
            start = voice(index, cycle_at)
            phase_starts.append((start+cue_offset, kind))
            cycle_at = max(cursor, start + frames(cycle[kind+"_seconds"] * spec["phase_scale"]))
        natural = voice(7, cycle_at)
        last_natural = natural
        phase_end = natural + cue_offset
        for j, (start, kind) in enumerate(phase_starts):
            end = phase_starts[j+1][0] if j+1 < len(phase_starts) else phase_end
            phases.append(Phase(start, end, kind, i))
        windows.append((phase_starts[0][0], phase_end))
        # Always leave enough space for the automatic return to ordinary LBN.
        cycle_at = max(cursor + transition*2, natural + frames(cycle["rest_seconds"] * spec["rest_scale"]))
    voice(8, last_natural + frames(t["settling_voice_after_last_breath_seconds"] * spec["rest_scale"]))
    if solo_intro is not None:
        solo_intro_at = max(cursor, cycle_at)
        sections.append((solo_intro_at, "Solo breathing introduction"))
        clips.append(Clip(solo_intro_at, solo_intro, "voice", "Solo breathing introduction"))
        solo_at = solo_intro_at + len(solo_intro) + frames(spec["solo_intro_pause_seconds"])
        cursor = breathing(solo_at, spec["solo_minutes"]*60, "LBN-only breathing")
        if return_mantra is not None:
            sections.append((cursor, "Mantra before humming introduction"))
            clips.append(Clip(cursor, return_mantra, "mantra", "Mantra before humming introduction"))
            cursor += len(return_mantra) + frames(spec["pause_after_mantra_seconds"])
    intro = voice(9, cycle_at)
    sections.append((intro, "Humming introduction"))
    reminder_request = intro + frames(t["humming_reminder_after_intro_seconds"])
    shift = voice(10, reminder_request) - reminder_request
    invitation_request = intro + frames(t["humming_invitation_after_intro_seconds"]) + shift
    invitation = voice(11, invitation_request)
    shift += invitation - invitation_request
    sections.append((invitation, "Humming invitation"))
    hum_start = max(cursor, intro + frames(t["humming_after_intro_seconds"]) + shift)
    for index, (filename, audio) in enumerate(chants, 1):
        sections.append((hum_start, f"Chant {index}"))
        clips.append(Clip(hum_start, audio, "humming", f"Chant {index} — {Path(filename).name}"))
        # Each complete recording owns its duration, including its fades.
        hum_end = hum_start + len(audio)
        if index < len(chants):
            hum_start = (breathing(hum_end, spec["chant_gap_seconds"], f"LBN breathing after chant {index}")
                         if spec["chant_gap_seconds"] > 0 else hum_end)
    cursor = hum_end
    finish_request = hum_end + frames(t["finish_voice_after_humming_seconds"])
    finish = voice(12, finish_request)
    shift = finish - finish_request
    sections.append((finish, "Rest and closing words"))
    rest_request = hum_end + frames(t["rest_voice_after_humming_seconds"]) + shift
    shift += voice(13, rest_request) - rest_request
    closing_request = hum_end + frames(t["closing_voice_after_humming_seconds"]) + shift
    shift += voice(14, closing_request) - closing_request
    end = max(cursor + frames(2), hum_end + frames(t["end_after_humming_seconds"]) + shift)
    return Plan(end, tuple(clips), tuple(phases), tuple(windows), tuple(sections), tuple(paced)).preview(preview)


@dataclass
class Modulation:
    weight: np.ndarray
    gain_db: np.ndarray
    spectral: np.ndarray
    width: np.ndarray

    @classmethod
    def zeros(cls, count):
        return cls(*(np.zeros(count, dtype=np.float32) for _ in range(4)))

    def put(self, sl, other):
        for key in ("weight", "gain_db", "spectral", "width"):
            getattr(self, key)[sl] = getattr(other, key)


def blend_controls(spectral, width, gain_db, modulation, enabled=1.0):
    """Replace just respiration's contribution; all original generators advance.

    At zero weight, return the original arrays untouched. Global LBN mute still
    applies later in the mixer. The guided cue is independent of the ordinary
    respiration checkbox, prominence drift, and metabolism settings.
    """
    if modulation is None or not np.any(modulation.weight):
        return spectral, width, gain_db
    w = modulation.weight * enabled
    return tuple(normal + (guided-normal)*w for normal, guided in (
        (spectral, modulation.spectral), (width, modulation.width), (gain_db, modulation.gain_db)))


class Playback:
    def __init__(self, plan, spec, rate):
        self.plan, self.spec, self.rate = plan, spec, rate
        self.targets = {key: float(spec[key]) for key in LIVE}
        self.current = self.targets.copy()
        self.last = "Ready"
        self.started = []

    def set_parameter(self, key, value):
        if key not in LIVE:
            raise ValueError(f"{key} is not a live tuning control")
        self.targets[key] = _number(value, key, *RANGES[key])

    def render(self, offset, count):
        start = offset + self.plan.origin
        end = start + count
        positions = np.arange(start, end)
        out = np.zeros((count, 2), dtype=np.float32)
        # Smooth parameter changes on the sample clock, independent of block size.
        decay = np.exp(-np.arange(1, count+1) / (0.3*self.rate))
        values = {}
        for key, target in self.targets.items():
            values[key] = target + (self.current[key]-target)*decay
            if count:
                self.current[key] = float(values[key][-1])
        for clip in self.plan.clips:
            lo, hi = max(start, clip.start), min(end, clip.end)
            if lo >= hi:
                continue
            sl = slice(lo-start, hi-start)
            local = np.arange(lo-clip.start, hi-clip.start)
            edge = max(1, round(.008*self.rate))
            envelope = ease(local/edge) * ease((len(clip.audio)-1-local)/edge)
            if clip.role == "mantra":
                envelope *= ease(local / max(1, len(clip.audio)-1))
                envelope *= ease((len(clip.audio)-1-local)/max(1, round(.5*self.rate)))
            elif clip.role == "humming":
                # Keep room for the body even if a replacement recording is short.
                fi = min(self.spec["humming_fade_in_seconds"]*self.rate, len(clip.audio)*.4)
                fo = min(self.spec["humming_fade_out_seconds"]*self.rate, len(clip.audio)*.4)
                envelope *= ease(local / fi) * ease((len(clip.audio)-1-local) / fo)
            out[sl] += clip.audio[lo-clip.start:hi-clip.start] * (values[clip.role+"_volume"][sl]*envelope)[:, None]
            if start <= clip.start < end:
                self.started.append((clip.start-self.plan.origin, clip.label))
        cue = np.zeros(count, dtype=np.float32)
        override = np.zeros(count, dtype=np.float32)
        transition = self.spec["transition_seconds"]*self.rate
        for left, right in self.plan.windows:
            if end <= left-transition or start >= right+transition:
                continue
            w = ease((positions-left+transition)/transition) * ease((right+transition-positions)/transition)
            override = np.maximum(override, w)
        for phase in self.plan.phases:
            if end <= phase.start or start >= phase.end:
                continue
            if start <= phase.start < end:
                self.started.append((phase.start-self.plan.origin, f"Breath {phase.cycle}: {phase.kind}"))
            if phase.kind != "hold":
                u = (positions-phase.start) / max(1, phase.end-phase.start)
                # Inhale gathers gradually. Exhale opens gently, then subsides.
                apex = 0.7 if phase.kind == "inhale" else 0.22
                swell = ease(u/apex) * ease((1-u)/(1-apex))
                cue = np.maximum(cue, swell)
        paced_status = None
        for section in self.plan.paced:
            lo, hi = max(start, section.start), min(end, section.end)
            if lo >= hi:
                continue
            sl = slice(lo-start, hi-start)
            local = np.arange(lo-section.start, hi-section.start)
            period = section.inhale + section.exhale
            cycle_position = local % period
            inhale = cycle_position < section.inhale
            u = np.where(inhale, cycle_position / section.inhale,
                         (cycle_position-section.inhale) / section.exhale)
            apex = np.where(inhale, 0.7, 0.22)
            cue[sl] = np.maximum(cue[sl], ease(u/apex)*ease((1-u)/(1-apex)))
            # Keep entrance/exit blends INSIDE the five-minute/minute intervals.
            # No override leaks into a chant or the returning mantra.
            duration = section.end-section.start
            ramp = min(transition, duration/2)
            w = ease(local/ramp)*ease((duration-1-local)/ramp)
            override[sl] = np.maximum(override[sl], w)
            # Emit only cue boundaries that fall in this block (sample clock).
            for cycle in range(local[0]//period, local[-1]//period+1):
                for shift, word in ((0, "inhale"), (section.inhale, "exhale")):
                    mark = section.start + cycle*period + shift
                    if lo <= mark < hi:
                        self.started.append((mark-self.plan.origin, f"{section.label}: {word}"))
            if lo <= end-1 < hi:
                paced_status = f"{section.label}: {'inhale' if inhale[-1] else 'exhale'}"
        modulation = Modulation(
            (override*values["strength"]).astype(np.float32),
            (values["bed_level_db"]+cue*values["breath_depth_db"]).astype(np.float32),
            (cue*values["spectral_depth"]).astype(np.float32),
            (cue*values["width_depth"]).astype(np.float32),
        )
        phase = next((p for p in self.plan.phases if p.start <= end-1 < p.end), None)
        if paced_status is not None:
            self.last = f"{paced_status} | LBN cue {cue[-1]:.0%}, override {modulation.weight[-1]:.0%}"
        elif phase is not None:
            self.last = f"Breath {phase.cycle}: {phase.kind} | LBN cue {cue[-1]:.0%}, override {modulation.weight[-1]:.0%}"
        else:
            title = next((title for position, title in reversed(self.plan.sections) if position <= end-1), "Mantra prelude")
            self.last = title + " | ordinary LBN respiration"
        return out, modulation
