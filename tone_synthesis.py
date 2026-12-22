"""Build the library of 78 binaural tone pairs in memory.

The mixer requests a pair by its stable identifier. Each ear gets a loop
long enough to repeat its waveform cleanly, including any harmonics and
modulation. This replaces the old batch of WAV files while keeping the
identifiers used in saved shuffle bags. Synthesis runs on a worker.
"""
from fractions import Fraction
from math import gcd, lcm
from pathlib import Path
import json
import numpy as np

SAMPLE_RATE = 48_000

DURATION_SECONDS = 60.426

PROFILES = (
    dict(filename='left-ear-tone-01.wav', measured_hz=298.81169921962345,
         amplitude=0.0916029, harmonics=((0.0490323, 2.176), (0.0237274, 1.527))),
    dict(filename='right-ear-tone-01.wav', measured_hz=302.6678822289334,
         amplitude=0.1049952, harmonics=((0.0187247, -2.080), (0.0038030, -1.798))),
)

SLOW_PHASE = (
    (0.1952607673, -0.7361059207), (-0.0136218137, 0.0912082472),
    (-0.1727958563, -0.3360544753), (-0.1183011719, -0.0458812645),
    (0.0339980305, -0.0126058909), (-0.1876510207, -0.0681995538),
)

WOBBLE_PHASE_DEPTH = 0.1130110774

WOBBLE_PHASE_OFFSET = 1.019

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

def inventory(manifest=None):
    entries={e['id']:e for e in catalog()}
    # Honor gain/AM from an existing generator manifest. WAV presence is irrelevant.
    gain, am = 0., 0.
    if manifest is not None and Path(manifest).is_file():
        data=json.loads(Path(manifest).read_text(encoding='utf-8'))
        gain=float(data.get('gain_db',0)); am=float(data.get('reference_am_depth',0))
        if not np.isfinite(gain) or not -60<=gain<=18 or not np.isfinite(am) or not 0<=am<=.25:
            raise ValueError('Invalid gain/AM in tone manifest')
    return {k:dict(e,gain_db=gain,am_depth=am) for k,e in entries.items()}


def exact_frames(frequencies, rate):
    periods=[]
    for f in frequencies:
        f=Fraction(f)
        periods.append(rate*f.denominator//gcd(abs(f.numerator),rate*f.denominator))
    return lcm(*periods)

class Synthesizer:
    def __init__(self, rate, cancel=None):
        self.rate=int(rate); self.cancel=cancel; self.cache={}
    def check(self):
        if self.cancel is not None and self.cancel.is_set(): raise InterruptedError('Cancelled')
    def ear(self, entry, ear):
        key=(entry['id'],ear,entry.get('gain_db',0),entry.get('am_depth',0))
        self.check()
        if key in self.cache:return self.cache[key]
        gain=10**(entry.get('gain_db',0)/20);am=entry.get('am_depth',0)
        reference=entry['model']=='reference_reconstruction'
        if reference:
            profile=PROFILES[0 if ear=='left' else 1]
            duration=Fraction(str(DURATION_SECONDS))
            cycles=round(profile['measured_hz']*float(duration))
            wobble=round(.630353569*float(duration));am_cycles=round(1.18*float(duration))
            frequencies=[Fraction(cycles)/duration,Fraction(2)/duration,Fraction(wobble)/duration]
            if am:frequencies.append(Fraction(am_cycles)/duration)
        else:frequencies=[Fraction(str(entry[ear+'_hz']))]
        frames=exact_frames(frequencies,self.rate)
        if frames*4>256*1024*1024:raise ValueError('Exact tone loop exceeds 256 MB at this sample rate')
        audio=np.empty(frames,dtype=np.float32)
        for start in range(0,frames,131072):
            self.check();end=min(frames,start+131072)
            t=np.arange(start,end,dtype=np.float64)/self.rate
            if reference:
                u=t/float(duration);phase=np.zeros(len(t))
                for k,(a,b) in enumerate(SLOW_PHASE,1):
                    angle=2*np.pi*2*k*u;phase+=a*np.sin(angle)+b*np.cos(angle)
                phase+=WOBBLE_PHASE_DEPTH*np.sin(2*np.pi*wobble*u+WOBBLE_PHASE_OFFSET)
                theta=2*np.pi*cycles*u+phase;y=np.cos(theta)
                for h,(strength,offset) in enumerate(profile['harmonics'],2):y+=strength*np.cos(h*theta+offset)
                y*=profile['amplitude']*gain
                if am:y*=1+am*np.sin(2*np.pi*am_cycles*u)
            else:y=.1*gain*np.sin(2*np.pi*float(frequencies[0])*t)
            if not np.isfinite(y).all() or np.max(np.abs(y))>=1:raise ValueError('Generated tone clips; reduce manifest gain_db')
            audio[start:end]=y
        audio.flags.writeable=False;self.cache[key]=audio
        return audio
    def filename(self, filename, base):
        path=Path(filename);name=path.name
        entries=inventory(Path(base)/'tones/tones-manifest.json')
        for e in entries.values():
            for ear in ('left','right'):
                if name==ear+'-ear_'+e['id']+'.wav' or (e['model']=='reference_reconstruction' and name==ear+'-ear-tone-01.wav'):
                    return self.ear(e,ear)
        return None
