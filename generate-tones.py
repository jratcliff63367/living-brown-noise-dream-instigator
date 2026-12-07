#!/usr/bin/env python3
"""Generate the complete baseline inventory discussed for Living Brown Noise.

Place beside the main app; run normally in VS Code. Requires numpy and scipy.
Output: ceremonies/indian/guided-meditation/tones (relative to this script).
Two mono float32 WAVs per distinct pair; --stereo also writes stereo previews.
No downloaded audio, network, noise, narration, panning, or automatic sequencing.
Pure sine baselines have equal peak amplitude 0.10; the reference reconstruction
retains its measured levels, harmonics and shared phase modulation.

Historical/reported presets are experimental baselines, not official Monroe
specifications or validated physiological protocols. The measured Orientation
variants are rounded observations, not additional claimed intentional presets.
The historical centered tables do not establish ear orientation: we assign the
lower tone left. Literal L/R pairs and newer signed differences retain direction.

Existing left-ear-tone-01.wav and right-ear-tone-01.wav are regenerated as exact
compatibility aliases of the reference reconstruction (default settings).
Other unrelated files are left alone. Named outputs are atomically replaced,
without backups; the manifest is committed after all WAVs succeed. Rerun safely
if interrupted. Close/restart the app so it reloads newly generated audio.

Examples:
  python generate-tones.py
  python generate-tones.py --list
  python generate-tones.py --stereo
  python generate-tones.py --output-dir C:/temp/tones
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


def synthesize_reference(profile, gain_db=0.0, am_depth=0.0):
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


# Complete inventory from the three tables discussed on 2026-12-07.
HISTORICAL = {
    50: (.25, .75, .8, 1.2), 59: (1.2,), 100: (1.3, 1.5, 4),
    110: (1.3,), 200: (1.5, 4), 250: (4, 5.4), 288: (3.6, 3.7),
    300: (4, 5.4), 400: (3.9, 4, 10), 500: (4, 7.05, 10.1),
    503: (4, 4.2), 600: (4, 4.8, 10, 16.2), 630: (7, 7.1),
    750: (3.9, 4, 7, 15.9, 16.2), 900: (4, 16.2),
}
LITERAL = ((100,104), (300,304), (414,410), (504,500), (496,500),
           (500,504), (308,322), (500,515), (51,51.75), (98.75,101),
           (99.5,101), (202.7,204.2))
NEWER = ((49,-.4), (200,-4), (259,-4), (400,-7.5), (500,10),
         (500,7.2), (630,7.2), (750,7.2), (507.5,7.3), (603,-7.3),
         (803.5,-7.3), (600,16), (755,16), (900,16), (504,4),
         (755,4), (475,16))
OBSERVED = ((114.9,119.5), (108.4,98.2), (298.8,302.7), (110.5,107.3),
            (107.6,110.5), (114.9,113.6), (119.8,119.4), (61.8,60.5),
            (483,467), (608,592))
SOURCES = {
    'historical': 'https://github.com/jave/sbagen-alsa/blob/master/focus.txt',
    'literal': 'https://github.com/jave/sbagen-alsa/blob/master/focus.txt',
    'newer': 'https://consens-us.nl/hemisync/',
    'observed': 'https://thetonegenerator.com/gateway-wave-series',
    'reference': 'Local analysis of user-supplied reference.mp3; analytical approximation.',
}


def number(value):
    return f'{float(value):.6f}'.rstrip('0').rstrip('.')


def catalog():
    from fractions import Fraction
    pairs = {}
    def add(left, right, family, center=None, signed_beat=None):
        l, r = Fraction(str(left)), Fraction(str(right))
        key = (l, r)
        entry = pairs.setdefault(key, dict(
            left_hz=float(l), right_hz=float(r),
            beat_hz=float(abs(r-l)), signed_beat_hz=float(r-l),
            reports=[], model='pure_sine'))
        entry['reports'].append(dict(family=family, source=SOURCES[family],
                                    center_hz=center, signed_beat_hz=signed_beat))
    for center, beats in HISTORICAL.items():
        for beat in beats:
            c, b = Fraction(str(center)), Fraction(str(beat))
            add(c-b/2, c+b/2, 'historical', center, beat)
    for l, r in LITERAL:
        add(l, r, 'literal')
    for center, beat in NEWER:
        c, b = Fraction(str(center)), Fraction(str(beat))
        add(c-b/2, c+b/2, 'newer', center, beat)
    for l, r in OBSERVED:
        add(l, r, 'observed')
    out = list(pairs.values())
    # Reference is intentionally distinct from the rounded 298.8/302.7 baseline.
    out.append(dict(left_hz=PROFILES[0]['measured_hz'], right_hz=PROFILES[1]['measured_hz'],
        beat_hz=PROFILES[1]['measured_hz']-PROFILES[0]['measured_hz'],
        signed_beat_hz=PROFILES[1]['measured_hz']-PROFILES[0]['measured_hz'],
        model='reference_reconstruction', reports=[dict(family='reference', source=SOURCES['reference'])]))
    for entry in out:
        family = entry['reports'][0]['family']
        entry['id'] = (f"{family}_L-{number(entry['left_hz'])}Hz"
                       f"_R-{number(entry['right_hz'])}Hz_beat-{number(entry['beat_hz'])}Hz")
    return out


def loop_parameters(left, right):
    """Nearest sample-exact loop to 60s containing whole cycles of BOTH tones.

    Exact rational arithmetic avoids changing any published frequency. Some
    fractional presets need 40 or 80s rather than 60s to close both phases.
    """
    from fractions import Fraction
    from math import gcd, lcm
    frames = []
    for hz in (left, right):
        f = Fraction(str(hz))
        frames.append(SAMPLE_RATE*f.denominator // gcd(f.numerator, SAMPLE_RATE*f.denominator))
    period = lcm(*frames)
    n = period * max(1, round(60*SAMPLE_RATE/period))
    return n, n/SAMPLE_RATE


def pure_tone(frequency, frames, amplitude):
    from fractions import Fraction
    cycles = Fraction(str(frequency))*frames/SAMPLE_RATE
    if cycles.denominator != 1:
        raise ValueError('Loop would not contain whole cycles')
    u = np.arange(frames, dtype=np.float64)/frames
    return (amplitude*np.sin(2*np.pi*int(cycles)*u)).astype(np.float32)


def write_audio(path, audio):
    if not np.isfinite(audio).all() or np.max(np.abs(audio)) >= 1:
        raise ValueError(f'Invalid or clipping audio: {path.name}')
    atomic_write(path, lambda tmp: wavfile.write(tmp, SAMPLE_RATE, audio))
    return dict(filename=path.name, frames=len(audio),
                peak=float(np.max(np.abs(audio))),
                rms=float(np.sqrt(np.mean(audio.astype(np.float64)**2))),
                sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def main():
    import csv
    import io
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--output-dir', type=Path, default=OUTPUT_DIRECTORY)
    parser.add_argument('--gain-db', type=float, default=0.0, help='Shared gain applied to all files.')
    parser.add_argument('--am-depth', type=float, default=0.0, help='Optional AM for reference pair ONLY (0 to .25).')
    parser.add_argument('--stereo', action='store_true', help='Also write a stereo preview WAV per pair.')
    parser.add_argument('--list', action='store_true', help='List inventory without generating files.')
    args = parser.parse_args()
    if not np.isfinite(args.gain_db) or not -60 <= args.gain_db <= 18:
        parser.error('--gain-db must be between -60 and 18 (headroom enforced)')
    if not np.isfinite(args.am_depth) or not 0 <= args.am_depth <= .25:
        parser.error('--am-depth must be between 0 and .25')
    entries = catalog()
    if args.list:
        for e in entries:
            print(e['id'])
        print(f'{len(entries)} distinct pairs; {len(entries)*2} mono WAVs + 2 compatibility aliases.')
        return
    output = args.output_dir.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    gain = 10**(args.gain_db/20)
    # Validate the highest-peak reconstruction before writing any files.
    for p in PROFILES:
        synthesize_reference(p, args.gain_db, args.am_depth)
    manifest = dict(schema_version=2, sample_rate=SAMPLE_RATE, format='mono IEEE float32 WAV',
        gain_db=args.gain_db, baseline_peak_amplitude=.1*gain,
        reference_am_depth=args.am_depth, sources=SOURCES,
        scope='Complete inventory from the discussion, not an exhaustive verified specification of every Gateway recording.',
        reference_model=dict(slow_phase_coefficients=SLOW_PHASE,
            wobble_phase_depth=WOBBLE_PHASE_DEPTH, wobble_phase_offset=WOBBLE_PHASE_OFFSET,
            profiles=PROFILES), pairs=[], compatibility_aliases=[])
    for index, entry in enumerate(entries, 1):
        if entry['model'] == 'reference_reconstruction':
            left, lf = synthesize_reference(PROFILES[0], args.gain_db, args.am_depth)
            right, rf = synthesize_reference(PROFILES[1], args.gain_db, args.am_depth)
            entry['actual_left_hz'], entry['actual_right_hz'] = lf, rf
            for p, audio in zip(PROFILES, (left, right)):
                manifest['compatibility_aliases'].append(write_audio(output/p['filename'], audio))
        else:
            frames, _ = loop_parameters(entry['left_hz'], entry['right_hz'])
            left = pure_tone(entry['left_hz'], frames, .1*gain)
            right = pure_tone(entry['right_hz'], frames, .1*gain)
            entry['actual_left_hz'], entry['actual_right_hz'] = entry['left_hz'], entry['right_hz']
        assert left.shape == right.shape
        entry['actual_beat_hz'] = abs(entry['actual_right_hz']-entry['actual_left_hz'])
        entry['duration_seconds'] = len(left)/SAMPLE_RATE
        entry['left'] = write_audio(output/f"left-ear_{entry['id']}.wav", left)
        entry['right'] = write_audio(output/f"right-ear_{entry['id']}.wav", right)
        if args.stereo:
            entry['stereo'] = write_audio(output/f"stereo_{entry['id']}.wav", np.column_stack((left, right)))
        manifest['pairs'].append(entry)
        print(f"[{index:02}/{len(entries)}] {entry['id']} ({entry['duration_seconds']:g}s)")
    summary = io.StringIO(newline='')
    writer = csv.writer(summary)
    writer.writerow(['id','families','left_hz','right_hz','beat_hz','seconds','model','left_file','right_file'])
    for e in entries:
        writer.writerow([e['id'], ';'.join(r['family'] for r in e['reports']),
            e['actual_left_hz'], e['actual_right_hz'], e['actual_beat_hz'],
            e['duration_seconds'], e['model'], e['left']['filename'], e['right']['filename']])
    atomic_write(output/'tones-catalog.csv', lambda p: p.write_text(summary.getvalue(), encoding='utf-8'))
    atomic_write(output/'tones-manifest.json', lambda p: p.write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8'))
    print(f'\nDone: {len(entries)} pairs, {2*len(entries)+2} mono WAVs' +
          (f', {len(entries)} stereo previews' if args.stereo else '') + f'\nOutput: {output}')
    print('Restart the app to reload audio. Existing guided JSON still uses the reference aliases.')
    print('This builds assets only; automatic selection, layered sessions and crossfades are a separate engine change.')


if __name__ == '__main__':
    main()
