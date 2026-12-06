#!/usr/bin/env python3
"""Generate the verified 220 Hz left / 260 Hz right pair as seamless WAV loops.

Place beside the main app and run with its Python interpreter.
Requires numpy and scipy. Overwrites only the two named WAVs and manifest.
No reference files, noise, harmonics, modulation, normalization, or fades.
The app supplies its own entrance/exit fades and shared volume control.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np
from scipy.io import wavfile

OUTPUT_DIRECTORY = Path(__file__).resolve().parent / "ceremonies" / "indian" / "guided-meditation" / "tones"
SAMPLE_RATE = 48_000
DURATION_SECONDS = 60
# Matches the verified recording's approximately 0.156 RMS in each channel.
PEAK_AMPLITUDE = 0.22
TONES = (("left-ear-tone-01.wav", 220.0), ("right-ear-tone-01.wav", 260.0))


def synthesize(frequency: float) -> np.ndarray:
    count = round(SAMPLE_RATE * DURATION_SECONDS)
    cycles = frequency * count / SAMPLE_RATE
    if not np.isclose(cycles, round(cycles), rtol=0, atol=1e-9):
        raise ValueError("Frequency and duration must produce whole cycles for a seamless loop")
    if not 0 < frequency < SAMPLE_RATE / 2 or not 0 < PEAK_AMPLITUDE < 1:
        raise ValueError("Invalid frequency or amplitude")
    # Exclude the endpoint: the next sample is the start of the next cycle.
    phase = 2 * np.pi * frequency * np.arange(count, dtype=np.float64) / SAMPLE_RATE
    return np.rint(32767 * PEAK_AMPLITUDE * np.sin(phase)).astype(np.int16)


def atomic_write(path: Path, writer) -> None:
    fd, name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    os.close(fd)
    temporary = Path(name)
    try:
        writer(temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def main() -> None:
    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    manifest = {"sample_rate": SAMPLE_RATE, "duration_seconds": DURATION_SECONDS,
                "format": "mono PCM16", "peak_amplitude": PEAK_AMPLITUDE,
                "frequency_difference_hz": 40.0, "tones": []}
    for filename, frequency in TONES:
        audio = synthesize(frequency)
        path = OUTPUT_DIRECTORY / filename
        atomic_write(path, lambda temporary: wavfile.write(temporary, SAMPLE_RATE, audio))
        manifest["tones"].append({"filename": filename, "frequency_hz": frequency,
            "frames": len(audio), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
        print(f"Saved {path} ({frequency:g} Hz, {DURATION_SECONDS:g}s)")
    atomic_write(OUTPUT_DIRECTORY / "tones-manifest.json",
                 lambda temporary: temporary.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8"))


if __name__ == "__main__":
    main()
