#!/usr/bin/env python3
"""Replace mantra originals AND both variations with loosely conditioned music.
Run from VS Code, beside eleven-labs.txt. Requires: requests mutagen.
Writes the SAME filenames under ceremonies/indian/vocals; overwrites old active
versions without backups. Old stash audio is never used as completed output.
Only this script's new manifest controls resume. Original manifests get updated
song IDs after each replacement. Uploaded reference IDs stay unchanged.
2-5 minutes per track; low conditioning; 12-second reference excerpts.
No automatic paid retries. --dry-run previews; --limit 1 auditions one track.
After a network interruption, rerun to recover complete downloaded audio.
If recovery is impossible, --retry-uncertain JOB_ID explicitly authorizes retry.
After curation/stashing a NEW replacement, its completed record prevents reruns.
Existing curation metadata is not changed: review/re-rate replacement files.
"""
from __future__ import annotations
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import tempfile
import time
import uuid

ROOT = Path(__file__).resolve().parent
REFERENCE_DIR = ROOT / 'ceremonies/indian/vocal-reference'
OUTPUT_DIR = ROOT / 'ceremonies/indian/vocals'
MANIFEST = 'mantra-loose-regeneration-manifest.json'
BASE_MANIFEST = 'mantra-vocal-generation-manifest.json'
VAR_MANIFEST = 'mantra-vocal-variations-manifest.json'
MODEL_ID = 'music_v2_5'
OUTPUT_FORMAT = 'mp3_48000_192'
FILENAMES = tuple(f'mantra{i:02d}-ref.mp3' for i in range(1,14))
VARIANTS = ('vocal', 'var01-call-response', 'var02-sustained-ensemble')
STYLES = (
    'A resonant low lead chant with a restrained ensemble; compose a fresh flowing modal melody and varied gentle cadences',
    'A low lead chanter gives short rising phrases answered by a small group with longer descending phrases; newly composed call and response',
    'A small warm low vocal ensemble with staggered breaths, overlapping long tones and gently moving consonant inner voices; newly composed broad melodic arcs',
)
TEXTS = (
    '[Low meditative chant, sustained open vowels and softly articulated Om]',
    '[Gentle call and response on Om and open vowel tones, no lyrical verses]',
    '[Overlapping resonant humming and open vowel chant, no lyrical verses]',
)
POSITIVE = [
    'Original beautiful relaxing meditative vocal music, natural expressive voices and comfortable dynamics',
    'Reference is only a loose guide to vocal timbre, register and broad contemplative atmosphere',
    'Create a new melody, new phrase rhythm, new harmonic movement and new cadence pattern independent of the reference composition',
    'Gentle organic development and repetition, immersive warm reverberation, voices central',
    'Optional delicate instrumental accompaniment appropriate to the vocal texture, with a newly composed accompaniment',
    'Low resonant vocal character, restful and emotionally warm, suitable beside brown noise',
]
NEGATIVE = ['reference melody quotation', 'reference lyrical phrases', 'copied reference arrangement',
            'English lyrics', 'spoken narration', 'dramatic climax', 'loud accents', 'harsh overtones',
            'busy percussion', 'mid-performance stop and restart', 'featureless static drone']

def now():
    return datetime.now(timezone.utc).isoformat()


def load(path):
    if not path.exists():
        return {'schema_version': 1, 'files': {}}
    data = json.loads(path.read_text(encoding='utf-8-sig'))
    if not isinstance(data, dict) or not isinstance(data.get('files'), dict):
        raise ValueError(f'Invalid registry structure: {path}')
    return data


def save(path, data):
    data['updated_utc'] = now()
    fd, name = tempfile.mkstemp(prefix=path.stem + '-', suffix='.tmp', dir=path.parent)
    with os.fdopen(fd, 'w', encoding='utf-8') as stream:
        json.dump(data, stream, indent=2, ensure_ascii=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    for attempt in range(21):
        try:
            os.replace(name, path)
            return
        except OSError as exc:
            if (isinstance(exc, PermissionError) or getattr(exc, 'winerror', None) in (5, 32, 33)) and attempt < 20:
                time.sleep(0.5)
                continue
            raise RuntimeError(f'Could not save {path}. Latest registry is preserved in {name}; recover it before rerunning.') from exc


@contextmanager
def exclusive_lock(folder):
    # OS-owned lock: automatically released even if VS Code stops the process.
    # Keep the lock file in place so all processes lock the same file.
    with (folder / 'mantra-generation.lock').open('a+b') as stream:
        stream.seek(0, 2)
        if stream.tell() == 0:
            stream.write(b'0')
            stream.flush()
        stream.seek(0)
        try:
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise RuntimeError('Another mantra generator is running. Close it before starting another.') from None
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == 'nt':
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)



def rejected(record):
    return (record.get('status') == 'copyright_rejected'
            or 'copyrighted_material_detected' in str(record.get('error', '')))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def duration(path, requested=None):
    from mutagen.mp3 import MP3
    value = float(MP3(path).info.length)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f'Invalid MP3 duration: {path}')
    if requested and not requested * .9 <= value <= requested * 1.1:
        raise ValueError(f'Requested {requested}s; received {value:.2f}s. Audio retained for review')
    return value


def plan_for(song_id, ref_seconds, seconds, variant_index):
    usable = int(ref_seconds * 1000) - 500
    width = min(12000, usable)
    if width < 3000:
        raise ValueError('Reference too short')
    start = int((usable - width) * (0.2, 0.5, 0.8)[variant_index])
    count = (seconds + 119) // 120
    lengths = [seconds // count + (i < seconds % count) for i in range(count)]
    chunks = []
    for i, length in enumerate(lengths):
        styles = POSITIVE + [STYLES[variant_index]]
        if i:
            styles += ['Continue the newly composed performance seamlessly with the same voices and acoustic space']
        if i == count - 1:
            styles += ['Finish with a gentle resolved phrase and natural reverberant decay']
        chunks.append(dict(text=TEXTS[variant_index], duration_ms=length*1000,
                           positive_styles=styles, negative_styles=NEGATIVE, context_adherence='high'))
    chunks[0].update(condition_strength='low', conditioning_ref={
        'song_id': song_id, 'range': {'start_ms': start, 'end_ms': start+width}})
    return {'chunks': chunks}


def publish(record, state, legacy):
    """Recover/install only audio authenticated by this new job's saved hash."""
    target = OUTPUT_DIR / record['filename']
    part = ROOT / record['partial_path']
    if part.exists():
        if digest(part) != record['audio_sha256']:
            raise ValueError(f'Partial changed: {part}')
        os.replace(part, target)
    elif not target.exists() or digest(target) != record['audio_sha256']:
        raise ValueError(f'Validated replacement missing or changed: {target}')
    record.update(status='completed', completed_utc=now())
    # Write legacy first; a crash here remains recoverable from the new journal.
    name = BASE_MANIFEST if record['variation'] == 'vocal' else VAR_MANIFEST
    key = record['reference_filename'] if record['variation'] == 'vocal' else target.stem
    legacy[name]['files'][key] = dict(record)
    save(OUTPUT_DIR / name, legacy[name])
    save(OUTPUT_DIR / MANIFEST, state)


def run(args):
    import requests
    registry_path = REFERENCE_DIR / 'mantra-reference-song-ids.json'
    if not registry_path.exists():
        raise ValueError(f'Missing upload registry: {registry_path}')
    registry = load(registry_path)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with exclusive_lock(OUTPUT_DIR):
        state = load(OUTPUT_DIR / MANIFEST)
        legacy = {name: load(OUTPUT_DIR / name) for name in (BASE_MANIFEST, VAR_MANIFEST)}
        jobs = []
        # Complete local recovery before considering another paid request.
        for job_id, record in state['files'].items():
            if record.get('status') in ('pending', 'uncertain', 'validated'):
                part = ROOT / record['partial_path']
                if part.exists() and record.get('generated_song_id'):
                    try:
                        actual = duration(part, record['duration_seconds_requested'])
                    except Exception as exc:
                        print(f'REVIEW {job_id}: {exc}')
                    else:
                        record.update(status='validated', audio_sha256=digest(part), duration_seconds_actual=actual)
                if record.get('status') == 'validated':
                    if args.dry_run:
                        print(f'RECOVERABLE {job_id}; normal run installs without a new request')
                    else:
                        save(OUTPUT_DIR / MANIFEST, state)
                        publish(record, state, legacy)
                        print(f'RECOVERED {job_id}')
        for ref_name in FILENAMES:
            ref = registry['files'].get(ref_name, {})
            historical = [legacy[BASE_MANIFEST]['files'].get(ref_name, {})]
            historical += [r for r in legacy[VAR_MANIFEST]['files'].values() if r.get('reference_filename') == ref_name]
            historical += [r for r in state['files'].values() if r.get('reference_filename') == ref_name]
            if not ref.get('song_id') or ref.get('status') not in (None, 'uploaded', 'completed') or any(rejected(r) for r in [ref]+historical):
                print(f'SKIP {ref_name}: unavailable or previously rejected by ElevenLabs')
                continue
            source = REFERENCE_DIR / ref_name
            if not source.exists():
                print(f'SKIP {ref_name}: local reference removed')
                continue
            sha = digest(source)
            if not ref.get('sha256') or sha != ref['sha256']:
                raise ValueError(f'{ref_name}: reference hash does not match upload registry')
            ref_duration = duration(source)
            for vi, variant in enumerate(VARIANTS):
                job_id = ref_name.replace('-ref.mp3', '-' + variant)
                prior = state['files'].get(job_id, {})
                if prior.get('status') in ('completed', 'validated'):
                    print(f'SKIP {job_id}: replacement already completed or recoverable')
                    continue
                if prior.get('status') in ('pending', 'uncertain') and job_id not in args.retry_uncertain:
                    raise ValueError(f'{job_id}: previous request uncertain. Review {prior.get("partial_path")}; '
                                     f'then use --retry-uncertain {job_id} if a new request is needed')
                seconds = random.SystemRandom().randint(120,300)
                plan = plan_for(ref['song_id'], ref_duration, seconds, vi)
                jobs.append((job_id, ref_name, ref, variant, seconds, plan))
        if args.limit:
            jobs = jobs[:args.limit]
        print(f'\n{len(jobs)} replacement requests; {sum(j[4] for j in jobs)/60:.1f} minutes. Output: {OUTPUT_DIR}', flush=True)
        if args.dry_run:
            for job in jobs:
                print(f'{job[0]}.mp3: {job[4]}s; conditioning=low; reference={job[1]}')
            return 0
        if not jobs:
            return 0
        key = (ROOT / 'eleven-labs.txt').read_text(encoding='utf-8-sig').strip()
        if not key:
            raise ValueError('eleven-labs.txt is empty')
        work = ROOT / 'mantra-regeneration-work'
        work.mkdir(exist_ok=True)
        with requests.Session() as session:
            for index, (job_id, ref_name, ref, variant, seconds, plan) in enumerate(jobs,1):
                part = work / (job_id + '-' + uuid.uuid4().hex[:12] + '.mp3.part')
                record = dict(status='pending', filename=job_id+'.mp3', variation=variant,
                    reference_filename=ref_name, reference_song_id=ref['song_id'], reference_sha256=ref['sha256'],
                    duration_seconds_requested=seconds, composition_plan=plan, model_id=MODEL_ID,
                    output_format=OUTPUT_FORMAT, seed=random.SystemRandom().randrange(2147483648),
                    partial_path=part.relative_to(ROOT).as_posix(), created_utc=now())
                state['files'][job_id] = record
                save(OUTPUT_DIR / MANIFEST, state)
                print(f'[{index}/{len(jobs)}] {record["filename"]}: {seconds}s', flush=True)
                try:
                    with session.post('https://api.elevenlabs.io/v1/music',
                        headers={'xi-api-key':key, 'Accept':'audio/mpeg'},
                        params={'output_format':OUTPUT_FORMAT},
                        json={'model_id':MODEL_ID, 'composition_plan':plan, 'seed':record['seed'], 'store_for_inpainting':True},
                        timeout=(30,1200), allow_redirects=False, stream=True) as response:
                        record.update(http_status=response.status_code, generated_song_id=response.headers.get('song-id'))
                        save(OUTPUT_DIR / MANIFEST, state)
                        if response.status_code != 200:
                            message = response.text[:2000].replace(key,'[REDACTED]')
                            record['status'] = ('copyright_rejected' if 'copyrighted_material_detected' in message
                                else 'rejected' if 400 <= response.status_code < 500 else 'uncertain')
                            raise RuntimeError(f'HTTP {response.status_code}: {message}')
                        with part.open('xb') as stream:
                            for chunk in response.iter_content(1024*1024):
                                if chunk:
                                    stream.write(chunk)
                            stream.flush()
                            os.fsync(stream.fileno())
                    actual = duration(part, seconds)
                    if not record.get('generated_song_id'):
                        raise ValueError('Response missing song-id; audio saved for review')
                    record.update(status='validated', audio_sha256=digest(part), duration_seconds_actual=actual)
                    save(OUTPUT_DIR / MANIFEST, state)
                    publish(record,state,legacy)
                    print(f'SAVED {record["filename"]}; song_id={record["generated_song_id"]}', flush=True)
                except BaseException as exc:
                    if record['status'] == 'completed':
                        record['status'] = 'validated'
                    elif record['status'] == 'pending':
                        record['status'] = 'uncertain'
                    record['error'] = str(exc).replace(key,'[REDACTED]')
                    save(OUTPUT_DIR / MANIFEST,state)
                    raise RuntimeError(f'{job_id}: {record["error"]}. Stopped; completed replacements retained. '
                                       'Rerun to resume/recover.') from None
        print('Finished. Review replacements in the curator; re-rate if their old stash state persists.')
        return 0


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dry-run',action='store_true')
    parser.add_argument('--limit',type=int)
    parser.add_argument('--retry-uncertain',action='append',default=[],metavar='JOB_ID')
    args=parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error('--limit must be positive')
    valid={n.replace('-ref.mp3','-'+v) for n in FILENAMES for v in VARIANTS}
    if set(args.retry_uncertain)-valid:
        parser.error('Unknown --retry-uncertain job ID')
    try:
        return run(args)
    except Exception as exc:
        print(f'ERROR: {exc}',file=sys.stderr)
        return 1


if __name__=='__main__':
    sys.exit(main())
