"""Long binaural passages: worker preparation, portable shuffle state, sample-clock playback.

No file access during render. WAVs are decoded only on loader/export workers.
State lives in the main application's existing locked export checkpoint.
"""
from __future__ import annotations
import copy
import json
import math
from pathlib import Path
from dataclasses import dataclass
import numpy as np
from guided_tones import smooth, motion_track, interpolate_track

DEFAULTS = dict(type='long_tones', manifest='tones/tones-manifest.json',
    intro='long-meditation-intro.mp3', mantra='female-om-chant.mp3',
    passage_minutes=30., rest_minutes=10., fade_minutes=3.,
    level_db=-6., brown_floor_db=-3., motion_depth=1., motion_minutes=6.,
    presence_depth_db=9., drift_minutes=4., mantra_volume=.35,
    intro_volume=1., preview_minutes=480., transition_mantra=True,
    include_intro=True, allow_ambients=True, allow_vocals=False)
RANGES = dict(passage_minutes=(5,120),rest_minutes=(0,60),fade_minutes=(.1,15),
    level_db=(-60,6),brown_floor_db=(-12,0),motion_depth=(0,1),motion_minutes=(1,30),
    presence_depth_db=(0,30),drift_minutes=(1,30),mantra_volume=(0,1),
    intro_volume=(0,2),preview_minutes=(5,1440))
LIVE = {'level_db','brown_floor_db','motion_depth','presence_depth_db','mantra_volume'}
BOOLS = ('transition_mantra','include_intro','allow_ambients','allow_vocals')

def validate(e):
    if set(e)-set(DEFAULTS): raise ValueError('Unknown long meditation fields: '+str(set(e)-set(DEFAULTS)))
    e={**DEFAULTS,**e}
    for k,(lo,hi) in RANGES.items():
        v=e[k]
        if isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or not lo<=v<=hi:
            raise ValueError(f'{k} must be between {lo} and {hi}')
        e[k]=float(v)
    for k in BOOLS:
        if not isinstance(e[k],bool): raise ValueError(k+' must be true/false')
    for k in ('manifest','intro','mantra'):
        if not isinstance(e[k],str) or not e[k].strip(): raise ValueError(k+' requires a filename')
    if 2*e['fade_minutes']>e['passage_minutes']: raise ValueError('Entrance and exit fades must fit inside a passage')
    return e

def scan_catalog(manifest):
    manifest=Path(manifest)
    d=json.loads(manifest.read_text(encoding='utf-8'))
    if d.get('schema_version')!=2 or not isinstance(d.get('pairs'),list):
        raise ValueError('Run the full-library generate-tones.py first (version-2 manifest required).')
    entries={}
    for p in d['pairs']:
        key=p['id']
        if key in entries: raise ValueError('Duplicate tone pair ID: '+key)
        paths=[]
        for ear in ('left','right'):
            name=p[ear]['filename'];path=(manifest.parent/name).resolve()
            if path.parent!=manifest.parent.resolve(): raise ValueError('Tone filename must be inside the tones directory')
            paths.append(path)
        if all(x.is_file() for x in paths):
            entries[key]=dict(p, paths=paths)
    if not entries: raise ValueError('No complete tone pairs found beside '+str(manifest))
    return entries

class Bag:
    def __init__(self,keys,state=None,seed=0):
        self.rng=np.random.default_rng(seed);keys=sorted(keys);s=copy.deepcopy(state or {})
        known=set(s.get('known',[]));remaining=[k for k in s.get('remaining',[]) if k in keys]
        added=[k for k in keys if k not in known];self.rng.shuffle(added)
        # Preserve existing order; insert new assets at random positions.
        for k in added: remaining.insert(int(self.rng.integers(len(remaining)+1)),k)
        self.state=dict(known=keys,remaining=remaining,cycle=s.get('cycle',1),
                        last=s.get('last') if s.get('last') in keys else None)
    def draw(self):
        s=self.state
        if not s['remaining']:
            s['remaining']=s['known'].copy();self.rng.shuffle(s['remaining']);s['cycle']+=1
            if len(s['remaining'])>1 and s['remaining'][0]==s['last']:
                s['remaining'][0],s['remaining'][1]=s['remaining'][1],s['remaining'][0]
        k=s['remaining'].pop(0);s['last']=k;return k

def state_key(base,project):
    try: return 'tones:'+Path(base).resolve().relative_to(Path(project).resolve()).as_posix()
    except ValueError: return 'tones:'+Path(base).resolve().as_posix()

@dataclass
class Passage:
    start:int
    end:int
    pair_id:str
    left:object
    right:object
    presence:object
    cue:bool

@dataclass
class Plan:
    frames:int
    passages:tuple
    cue:object
    state:dict
    spec:dict
    seed:int

def prepare(spec,frames,sr,base,decoder,cancel,seed=0,state=None):
    spec=validate(spec);catalog=scan_catalog(Path(base)/spec['manifest']);bag=Bag(catalog,state,seed)
    rng=np.random.default_rng(seed);passages=[];cache={};memory=0
    cue=None
    if spec['transition_mantra']:
        cue=decoder(Path(base)/spec['mantra'],sr,cancel)
    at=0;nominal=round(spec['passage_minutes']*60*sr);rest=round(spec['rest_minutes']*60*sr)
    # Leave a short final tail as brown noise rather than starting a token passage.
    minimum=round(min(300,spec['passage_minutes']*60)*sr)
    while frames-at>=minimum:
        if cancel is not None and cancel.is_set(): raise InterruptedError('Cancelled')
        length=min(nominal,frames-at);key=bag.draw()
        if key not in cache:
            waves=[]
            for path in catalog[key]['paths']:
                audio=decoder(path,sr,cancel)
                wave=np.ascontiguousarray(audio.mean(axis=1),dtype=np.float32)
                if not len(wave) or not np.isfinite(wave).all() or np.max(np.abs(wave))<1e-8:
                    raise ValueError('Invalid tone: '+str(path))
                wave.flags.writeable=False;waves.append(wave);memory+=wave.nbytes
            if memory>768*1024*1024: raise ValueError('Tone preparation exceeds 768 MB. Increase passage/rest times or shorten export.')
            cache[key]=waves
        track=motion_track(rng,length/sr,spec['drift_minutes']*60,0.)
        passages.append(Passage(at,at+length,key,*cache[key],track,len(passages)>0))
        at+=length+rest
    return Plan(frames,tuple(passages),cue,copy.deepcopy(bag.state),spec,seed)

class Playback:
    def __init__(self,plan,spec,sr):
        self.plan=plan;self.rate=sr;self.current={k:spec[k] for k in LIVE};self.targets=dict(self.current)
        self.last={};self.index=0;self.started=[]
    def set_parameter(self,k,v):
        if k not in LIVE: return
        lo,hi=RANGES[k]
        if not math.isfinite(v) or not lo<=v<=hi: raise ValueError(k+' out of range')
        self.targets[k]=float(v)
    def render(self,offset,count):
        t=offset+np.arange(count);out=np.zeros((count,2),np.float64);bed=np.ones(count)
        controls={}
        for k,v in self.current.items():
            goal=self.targets[k];r=goal+(v-goal)*np.exp(-np.arange(1,count+1)/(3*self.rate))
            controls[k]=r;self.current[k]=float(r[-1])
        while self.index<len(self.plan.passages) and self.plan.passages[self.index].end<=offset:
            self.index+=1
        # Only overlapping passages, no per-sample filesystem or allocations of full tracks.
        for p in self.plan.passages[self.index:self.index+2]:
            m=(t>=p.start)&(t<p.end)
            if not np.any(m): continue
            if offset<=p.start<offset+count: self.started.append((p.start,p.pair_id))
            pos=t[m]-p.start;seconds=pos/self.rate;length=(p.end-p.start)/self.rate
            fade=min(self.plan.spec['fade_minutes']*60,length/2)
            env=smooth(seconds/fade)*smooth((length-1/self.rate-seconds)/fade)
            variation=(interpolate_track(p.presence,seconds)+1)*.5
            prominence=env*np.power(10.,-controls['presence_depth_db'][m]*variation/20.)
            gain=prominence*np.power(10.,controls['level_db'][m]/20.)
            bed[m]=np.power(10.,controls['brown_floor_db'][m]*prominence/20.)
            # Smooth exchange: each source moves to the opposite ear and returns.
            swap=.5-.5*np.cos(2*np.pi*seconds/(self.plan.spec['motion_minutes']*60))
            pan=-1+2*controls['motion_depth'][m]*swap
            for wave,panear in ((p.left,pan),(p.right,-pan)):
                audio=wave[pos%len(wave)]*gain;angle=(panear+1)*np.pi/4
                out[m,0]+=audio*np.cos(angle);out[m,1]+=audio*np.sin(angle)
            # Wordless cue at each NEW passage, gently within its entrance fade.
            if p.cue and self.plan.cue is not None:
                cm=m & (t-p.start<len(self.plan.cue))
                cp=t[cm]-p.start;duration=len(self.plan.cue)/self.rate
                edge=min(5.,duration/3)
                ce=smooth(cp/(self.rate*edge))*smooth((len(self.plan.cue)-1-cp)/(self.rate*edge))
                out[cm]+=self.plan.cue[cp]*(ce*controls['mantra_volume'][cm])[:,None]
        self.last=dict(phase='long meditation',tone_db=float(controls['level_db'][-1]),
            brown_db=float(20*np.log10(max(bed[-1],1e-10))),
            tone_rms_left=float(np.sqrt(np.mean(out[:,0]**2))),tone_rms_right=float(np.sqrt(np.mean(out[:,1]**2))))
        return out.astype(np.float32),bed.astype(np.float32)
