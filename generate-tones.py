#!/usr/bin/env python3
"""Reconstruct the measured reference tones, without its surf/noise/hum.

Run beside the main LBN script. Requires numpy and scipy.
Overwrites left-ear-tone-01.wav, right-ear-tone-01.wav and tones-manifest.json
in ceremonies/indian/guided-meditation/tones, relative to THIS script.
No reference recording is required. No settings files are modified.

Default levels preserve the measured tone amplitudes (quieter than the old
220/260 Hz debug pair). The app supplies fades and master tone gain.
Use --gain-db to change both levels together; --am-depth 0.04 optionally adds
4% amplitude modulation. AM is off by default because its origin is uncertain.

This is an analytical approximation, not extracted/denoised reference audio.
The slow common phase drift is a periodic six-term fit to the central 30s of
reference.mp3. Its period is adjusted slightly to close the loop. Uncertain
low-frequency background components and DC offset are deliberately excluded.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
import numpy as np
from scipy.io import wavfile

SAMPLE_RATE = 48_000
DURATION_SECONDS = 60.426
OUTPUT_DIRECTORY = Path(__file__).resolve().parent / 'ceremonies' / 'indian' / 'guided-meditation' / 'tones'
# cosine harmonic convention: amplitude ratio, phase offset in radians.
PROFILES = (
    dict(filename='left-ear-tone-01.wav', measured_hz=298.81169921962345,
         amplitude=0.0916029, harmonics=((0.0490323, 2.176), (0.0237274, 1.527))),
    dict(filename='right-ear-tone-01.wav', measured_hz=302.6678822289334,
         amplitude=0.1049952, harmonics=((0.0187247, -2.080), (0.0038030, -1.798))),
)
# Pairs of sin/cos coefficients (radians); frequencies 1..6 per slow cycle.
SLOW_PHASE = (
    (0.1952607673, -0.7361059207), (-0.0136218137, 0.0912082472),
    (-0.1727958563, -0.3360544753), (-0.1183011719, -0.0458812645),
    (0.0339980305, -0.0126058909), (-0.1876510207, -0.0681995538),
)
WOBBLE_PHASE_DEPTH = 0.1130110774
WOBBLE_PHASE_OFFSET = 1.019


def synthesize(profile, gain_db=0.0, am_depth=0.0):
    frames = round(SAMPLE_RATE * DURATION_SECONDS)
    duration = frames / SAMPLE_RATE
    u = np.arange(frames, dtype=np.float64) / frames
    cycles = round(profile['measured_hz'] * duration)
    # Integer cycle counts make VALUE AND SLOPE periodic for every component.
    common_phase = np.zeros(frames)
    for k, (a, b) in enumerate(SLOW_PHASE, 1):
        angle = 2*np.pi*(2*k)*u  # two slow cycles per loop
        common_phase += a*np.sin(angle) + b*np.cos(angle)
    wobble_cycles = round(0.630353569 * duration)
    common_phase += WOBBLE_PHASE_DEPTH*np.sin(2*np.pi*wobble_cycles*u + WOBBLE_PHASE_OFFSET)
    theta = 2*np.pi*cycles*u + common_phase
    audio = np.cos(theta)
    for h, (strength, phase) in enumerate(profile['harmonics'], 2):
        audio += strength*np.cos(h*theta + phase)
    audio *= profile['amplitude'] * 10**(gain_db/20)
    if am_depth:
        audio *= 1 + am_depth*np.sin(2*np.pi*round(1.18*duration)*u)
    if not np.all(np.isfinite(audio)) or np.max(np.abs(audio)) >= 1:
        raise ValueError('Output would clip or is invalid. Reduce --gain-db.')
    return audio.astype(np.float32), cycles/duration


def atomic_write(path, writer):
    fd, name = tempfile.mkstemp(prefix=path.name+'.', suffix='.tmp', dir=path.parent)
    os.close(fd)
    tmp = Path(name)
    try:
        writer(tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--gain-db', type=float, default=0.0, help='Shared gain; default preserves measured levels.')
    parser.add_argument('--am-depth', type=float, default=0.0, help='Optional fractional AM depth, 0 to 0.25; default 0.')
    args = parser.parse_args()
    if not np.isfinite(args.gain_db) or not -60 <= args.gain_db <= 30:
        parser.error('--gain-db must be between -60 and 30')
    if not np.isfinite(args.am_depth) or not 0 <= args.am_depth <= .25:
        parser.error('--am-depth must be between 0 and 0.25')
    # Validate BOTH outputs before replacing either existing file.
    rendered = [(p, *synthesize(p, args.gain_db, args.am_depth)) for p in PROFILES]
    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    manifest = dict(sample_rate=SAMPLE_RATE, duration_seconds=DURATION_SECONDS,
                    format='mono IEEE float32 WAV', gain_db=args.gain_db,
                    am_depth=args.am_depth, noise=False, slow_phase_coefficients=SLOW_PHASE,
                    wobble_hz=round(.630353569*DURATION_SECONDS)/DURATION_SECONDS,
                    wobble_phase_depth=WOBBLE_PHASE_DEPTH, tones=[])
    for profile, audio, frequency in rendered:
        path = OUTPUT_DIRECTORY / profile['filename']
        atomic_write(path, lambda tmp: wavfile.write(tmp, SAMPLE_RATE, audio))
        manifest['tones'].append(dict(**profile, frequency_hz=frequency, frames=len(audio),
            rms=float(np.sqrt(np.mean(audio.astype(float)**2))), peak=float(np.max(np.abs(audio))),
            sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        print(f'Saved {path}\n  {frequency:.6f} Hz; {DURATION_SECONDS}s; peak {np.max(np.abs(audio)):.5f}')
    manifest['frequency_difference_hz'] = rendered[1][2] - rendered[0][2]
    atomic_write(OUTPUT_DIRECTORY/'tones-manifest.json',
                 lambda tmp: tmp.write_text(json.dumps(manifest, indent=2)+'\n', encoding='utf-8'))
    print(f"Frequency difference: {manifest['frequency_difference_hz']:.6f} Hz")
    print('Restart the app to discard any cached old tones.')
    print('For stronger LBN, try Brown level during ALL tones (LIVE) = -6 dB instead of -18 dB.')


if __name__ == '__main__':
    main()
