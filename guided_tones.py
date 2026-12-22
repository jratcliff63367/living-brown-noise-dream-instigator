"""Play a tone in one ear, demonstrate both ears, or move a pair through stereo.

This is the playback side of the tone system. It reads prepared samples,
keeps the teaching cues in their assigned ears and applies the requested
fades, pitch and movement during a passage. See tone_synthesis.py for how
the sounds are made and long_meditation.py for when each pair is chosen.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np


TONES = {
    "type": "tones", "mode": "meditation",
    "left_audio": "tones/left-ear-tone-01.wav",
    "right_audio": "tones/right-ear-tone-01.wav",
    "duration_seconds": 600.0, "fade_in_seconds": 8.0,
    "fade_out_seconds": 30.0,
    "level_db": -9.0, "left_trim_db": 0.0, "right_trim_db": 20.0,
    "left_pitch_semitones": 0.0, "right_pitch_semitones": 0.0,
    "motion_depth": 0.85, "presence_depth_db": 9.0,
    "brown_base_db": -18.0, "brown_reduction_db": -4.0, "pitch_drift_cents": 18.0,
    "drift_seconds": 90.0,
    "preview_seconds": 30.0, "voice": "beats05.mp3",
    "voice_volume": 1.0, "pause_after_voice_seconds": 5.0,
    "seed": 137,
}

# Temporary reference audition. Ignore legacy per-ear compensation and all
# movement/pitch/level modulation, even when present in saved settings.
REFERENCE_TEST_DISABLED = frozenset({"left_trim_db", "right_trim_db",
    "presence_depth_db", "motion_depth", "pitch_drift_cents",
    "left_pitch_semitones", "right_pitch_semitones"})
TONES.update({key: 0.0 for key in REFERENCE_TEST_DISABLED})

# The limits are shared by validation and live controls.
LIMITS = {
    "duration_seconds": (5, 7200), "fade_in_seconds": (0.05, 300),
    "fade_out_seconds": (0.05, 300), "level_db": (-60, 6),
    "left_trim_db": (-24, 30), "right_trim_db": (-24, 30),
    "left_pitch_semitones": (-12, 12), "right_pitch_semitones": (-12, 12),
    "motion_depth": (0, 1), "presence_depth_db": (0, 24),
    "brown_base_db": (-60, 0), "brown_reduction_db": (-18, 0), "pitch_drift_cents": (0, 100),
    "drift_seconds": (15, 600), "preview_seconds": (0, 120),
    "voice_volume": (0, 2), "pause_after_voice_seconds": (0, 120),
}
LIVE_KEYS = frozenset({"level_db", "left_trim_db", "right_trim_db",
    "left_pitch_semitones", "right_pitch_semitones", "motion_depth",
    "presence_depth_db", "brown_base_db", "brown_reduction_db", "pitch_drift_cents"})


def smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x*x*x*(10.0+x*(-15.0+6.0*x))


def validate_tones(event):
    e = {**TONES, **event}
    if set(e) - set(TONES):
        raise ValueError("Unknown tone fields: " + ", ".join(sorted(set(e)-set(TONES))))
    if e["mode"] not in ("right", "left", "both", "meditation"):
        raise ValueError("Tone mode must be right, left, both, or meditation")
    for key, (low, high) in LIMITS.items():
        value = e[key]
        if (isinstance(value, bool) or not isinstance(value, (float, int))
                or not math.isfinite(value) or not low <= value <= high):
            raise ValueError(f"{key} must be between {low:g} and {high:g}")
        e[key] = float(value)
    for key in ("left_audio", "right_audio"):
        if not isinstance(e[key], str) or not e[key].strip():
            raise ValueError(f"{key} must name a loop WAV")
    if not isinstance(e["voice"], str):
        raise ValueError("Tone voice must be a filename or an empty string")
    if isinstance(e["seed"], bool) or not isinstance(e["seed"], int) or not 0 <= e["seed"] <= 2**32-1:
        raise ValueError("Tone seed must be an integer from 0 through 4294967295")
    # Static demonstrations have no embedded teaching voice or motion prelude.
    if e["mode"] != "meditation":
        e.update(voice="", preview_seconds=0.0, pause_after_voice_seconds=0.0)
    if e["fade_in_seconds"] + e["fade_out_seconds"] > e["duration_seconds"]:
        raise ValueError("Tone fades must fit inside the tone duration")
    e.update({key: 0.0 for key in REFERENCE_TEST_DISABLED})
    return e


def binaural_scenario(mantra="female-om-chant.mp3"):
    def voice(index, prelude=False):
        return {"type": "voice", "mantra": mantra if prelude else "",
                "voice": f"beats{index:02}.mp3", "mantra_volume": 0.75,
                "voice_volume": 1.0, "pause_after_mantra_seconds": 3.0,
                "pause_after_voice_seconds": 4.0}

    def demo(mode):
        return validate_tones(dict(TONES, mode=mode, duration_seconds=25.0,
                                   fade_in_seconds=4.0, fade_out_seconds=6.0))

    return {"name": "Binaural tone meditation", "events": [
        {"type": "pause", "duration_seconds": 5.0},
        voice(1, True), voice(2), demo("right"),
        {"type": "pause", "duration_seconds": 3.0},
        voice(3), demo("left"),
        {"type": "pause", "duration_seconds": 3.0},
        voice(4), dict(TONES),
        {"type": "pause", "duration_seconds": 8.0},
        voice(6, True), {"type": "pause", "duration_seconds": 20.0},
    ]}


def motion_track(rng, duration, scale, initial):
    times, values = [0.0], [float(initial)]
    while times[-1] <= duration:
        times.append(times[-1] + scale*rng.uniform(0.7, 1.4))
        values.append(float(rng.uniform(-1.0, 1.0)))
    times, values = np.asarray(times), np.asarray(values)
    times.flags.writeable = values.flags.writeable = False
    return times, values


def interpolate_track(track, seconds):
    times, values = track
    index = np.clip(np.searchsorted(times, seconds, side="right")-1, 0, len(times)-2)
    u = smooth((seconds-times[index])/(times[index+1]-times[index]))
    return values[index] + u*(values[index+1]-values[index])


@dataclass(frozen=True)
class TonePlan:
    left: object
    right: object
    voice: object
    frames: int
    voice_start: int
    meditation_start: int
    tracks: tuple


def prepare_tones(spec, sample_rate, load, synthesize=None):
    """Worker only. load() owns caching, file validation, and memory accounting."""
    mode = spec["mode"]
    loops = []
    for ear in ("left", "right"):
        if mode in ("left", "right") and ear != mode:
            loops.append(None)
            continue
        mono = synthesize(spec[ear+"_audio"]) if synthesize is not None else None
        if mono is None:
            audio = load(spec[ear+"_audio"])
            if not len(audio): raise ValueError(f"Empty {ear} tone loop")
            mono = np.ascontiguousarray(np.mean(audio, axis=1), dtype=np.float32)
        if not np.isfinite(mono).all() or np.max(np.abs(mono)) < 1e-8:
            raise ValueError(f"Invalid or silent {ear} tone loop")
        # Seamless-loop rejection temporarily disabled for recorded-tone testing.
        # Play the supplied samples unchanged, including their loop boundary.
        # Empty, silent, and non-finite audio validation above remains enabled.
        mono.flags.writeable = False
        loops.append(mono)
    voice = load(spec["voice"]) if mode == "meditation" and spec["voice"].strip() else None
    voice_start = round(spec["preview_seconds"]*sample_rate)
    meditation_start = voice_start
    if voice is not None:
        meditation_start += len(voice) + round(spec["pause_after_voice_seconds"]*sample_rate)
    frames = meditation_start + round(spec["duration_seconds"]*sample_rate)
    rng = np.random.default_rng(spec["seed"])
    # Long, non-cyclic journeys. Endpoints have zero first and second derivative.
    tracks = tuple(motion_track(rng, spec["duration_seconds"], spec["drift_seconds"]*factor, initial)
                   for factor, initial in ((1, -1), (0.85, 0), (1.17, 0), (1.33, 0)))
    return TonePlan(*loops, voice, frames, voice_start, meditation_start, tracks)


class TonePlayback:
    def __init__(self, plan, spec, sample_rate):
        spec = {**spec, **{key: 0.0 for key in REFERENCE_TEST_DISABLED}}
        self.plan, self.spec, self.rate = plan, spec, sample_rate
        self.positions = [0.0, 0.0]
        self.current = {key: float(spec[key]) for key in LIVE_KEYS}
        self.targets = dict(self.current)
        self.last = {}

    def set_parameter(self, key, value):
        if key in REFERENCE_TEST_DISABLED:
            return
        if key not in LIVE_KEYS:
            raise ValueError(f"{key} is not a live tone control")
        lo, hi = LIMITS[key]
        if not math.isfinite(value) or not lo <= value <= hi:
            raise ValueError(f"{key} must be between {lo} and {hi}")
        self.targets[key] = float(value)

    def controls(self, count):
        out = {}
        for key, start in self.current.items():
            target = self.targets[key]
            seconds = 0.3 if key in ("level_db", "left_trim_db", "right_trim_db") else 3.0
            ramp = target + (start-target)*np.exp(-np.arange(1, count+1)/(seconds*self.rate))
            self.current[key] = float(ramp[-1])
            out[key] = ramp
        return out

    def loop(self, wave, rate, ear):
        # Variable-speed resampling of low-frequency tones, never time stretching.
        # Position persists between callbacks and through loop wraps.
        cumulative = np.cumsum(rate, dtype=np.float64)
        pos = (self.positions[ear]+np.r_[0.0, cumulative[:-1]]) % len(wave)
        self.positions[ear] = float((self.positions[ear]+cumulative[-1]) % len(wave))
        index = np.floor(pos).astype(np.int64)
        frac = pos-index
        return wave[index] + frac*(wave[(index+1) % len(wave)]-wave[index])

    def render(self, offset, count):
        p, e, sr = self.plan, self.spec, self.rate
        frames = offset+np.arange(count, dtype=np.float64)
        seconds = frames/sr
        env = smooth(seconds/e["fade_in_seconds"])*smooth((p.frames-1-frames)/(sr*e["fade_out_seconds"]))
        self.tone_presence = env.astype(np.float32)
        c = self.controls(count)
        actual = np.maximum(0.0, (frames-p.meditation_start)/sr)
        dynamic = (smooth(actual/min(30.0, e["duration_seconds"]/3.0))
                   if e["mode"] == "meditation" else np.zeros(count))
        journey, presence, pitch_l, pitch_r = (interpolate_track(track, actual) for track in p.tracks)
        prominence = (presence+1)*0.5
        level_db = c["level_db"].copy()
        # Reduce the bed for EVERY tone event, including fixed-ear demos and
        # the teaching portion. Only the extra organic variation is gated by
        # meditation mode. env restores unity smoothly at both boundaries.
        brown_db = (c["brown_base_db"] + dynamic*c["brown_reduction_db"]*prominence)*env
        brown_gain = np.power(10.0, brown_db/20.0)
        # No automatic narration ducking during reference comparison.
        gain = env*np.power(10.0, level_db/20.0)
        # Independent sources travel toward and across the centre, then back.
        # They are NOT routed through HRTF crossfeed during fixed-ear lessons.
        pan_l = -1.0 + dynamic*c["motion_depth"]*(journey+1.0)
        pan_r = -pan_l
        out = np.zeros((count, 2), dtype=np.float64)
        for index, (wave, pan, pitch) in enumerate(((p.left, pan_l, pitch_l), (p.right, pan_r, pitch_r))):
            if wave is None:
                continue
            ear = "left" if index == 0 else "right"
            semitones = c[ear+"_pitch_semitones"] + dynamic*c["pitch_drift_cents"]*pitch/100.0
            speed = np.exp2(semitones/12.0)
            audio = self.loop(wave, speed, index)*gain*np.power(10.0, c[ear+"_trim_db"]/20.0)
            angle = (pan+1.0)*(np.pi/4.0)
            out[:, 0] += audio*np.cos(angle)
            out[:, 1] += audio*np.sin(angle)
        tone_rms = np.sqrt(np.mean(out*out, axis=0))
        tone_peak = np.max(np.abs(out), axis=0)
        if p.voice is not None:
            a, b = max(offset, p.voice_start), min(offset+count, p.voice_start+len(p.voice))
            if a < b:
                pos = np.arange(a-p.voice_start, b-p.voice_start)
                edge = max(1, round(sr*.008))
                declick = np.clip(pos/edge, 0, 1)*np.clip((len(p.voice)-1-pos)/edge, 0, 1)
                out[a-offset:b-offset] += p.voice[pos]*(e["voice_volume"]*declick[:, None])
        self.last = {"phase": (e["mode"]+" demonstration" if e["mode"] != "meditation"
                                else "meditation" if frames[-1]>=p.meditation_start else "teaching"),
                     "tone_rms_left": float(tone_rms[0]), "tone_rms_right": float(tone_rms[1]),
                     "tone_peak_left": float(tone_peak[0]), "tone_peak_right": float(tone_peak[1]),
                     "left_trim_db": float(c["left_trim_db"][-1]),
                     "right_trim_db": float(c["right_trim_db"][-1]),
                     "tone_db": float(level_db[-1]), "brown_db": float(brown_db[-1]),
                     "left_pan": float(pan_l[-1]), "right_pan": float(pan_r[-1])}
        return out.astype(np.float32), brown_gain.astype(np.float32)
