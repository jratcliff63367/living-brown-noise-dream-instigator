#!/usr/bin/env python3
"""Create a second interpretation of each eligible Nordic folk reference.

This companion to generate_norse_vocals.py gives the mixer another choice
from the same musical family. It saves variations under their own names
and tracks their progress separately from the originals.

Run beside eleven-labs.txt. Dependencies: requests, mutagen.
Inputs: ceremonies/indian/vocal-reference/norse-reference-song-ids.json
Outputs: ceremonies/indian/vocals/norse01-var01.mp3 ... norse20-var01.mp3
Duration: 2-5 minutes each. Reference conditioning: medium, one 24-second slice.
ElevenLabs creates original Nordic-language lyrics via its composition-plan API;
only its lyrics/section timing are used, leaving musical styles to the reference.
The plan endpoint is documented as costing no credits. Audio generation is paid.
Original tracks are untouched. Separate variation manifest; reruns do not add more variants.
No source uploads, automatic paid retries, overwrites, or backups.
Completed jobs remain complete even after curation moves the audio to stash.
Optional: --limit 1; --dry-run; --retry-uncertain norse01-var01
--dry-run does not call either API; it prints the pending prompts and references.
One language per track. Linguistic quality and musical similarity require listening.
"""
from __future__ import annotations
import argparse
from contextlib import contextmanager, nullcontext
from datetime import datetime, timezone
import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
import re
import sys
import tempfile
import time
import uuid

ROOT = Path(__file__).resolve().parent
REFERENCE_DIR = ROOT / 'ceremonies/indian/vocal-reference'
OUTPUT_DIR = ROOT / 'ceremonies/indian/vocals'
REGISTRY_NAME = 'norse-reference-song-ids.json'
MANIFEST_NAME = 'norse-vocal-variations-manifest.json'
BASE_MANIFEST_NAME = 'norse-vocal-generation-manifest.json'
MODEL_ID = 'music_v2_5'
OUTPUT_FORMAT = 'mp3_48000_192'
MIN_SECONDS, MAX_SECONDS = 120, 300
REFERENCE_SECONDS = 24
CONDITION_STRENGTH = 'medium'
LANGUAGES = ('Norwegian', 'Icelandic', 'Finnish', 'Swedish', 'Danish')
FILENAMES = tuple(f'norse-ref{i:02d}.mp3' for i in range(1, 21))
JOB_IDS = tuple(f'norse{i:02d}-var01' for i in range(1, 21))
THEMES = (
    'the first frost sparkling on a woodland path', 'a distant shore beneath the northern lights',
    'the quiet welcome of a familiar doorway', 'sunlight returning to an old stone circle',
    'gentle waves carrying a promise across the water', 'a birch grove awakening after rain',
    'an evening journey guided by a single star', 'the patient rhythm of a turning tide',
    'wildflowers opening beside an ancient trail', 'a warm fire reflected in a window',
    'two rivers finding their way to the sea', 'a peaceful valley beneath drifting snow',
    'the memory of summer carried through winter', 'the scent of pine after an evening shower',
    'a quiet gathering welcoming the morning', 'the horizon brightening beyond sleeping islands',
    'a lantern glowing softly beside a harbor', 'a hillside sheltered from the passing wind',
    'the return of birds across an open sky', 'a gentle farewell as the last daylight fades',
)
POSITIVE = [
    'Original Norse folk music with an immersive, meditative atmosphere',
    'Let the audio reference strongly inform the musical palette, vocal character, ensemble size and instrumental balance',
    'Take inspiration from the reference tempo, rhythmic energy and groove; retain lively flowing percussion when present',
    'Allow Celtic folk colors when suggested by the reference rather than forcing every piece into the same ritual chant',
    'Create a distinct new melodic theme, fresh phrase shapes and a new arrangement within that musical world',
    'If voices are present, let the reference guide their register and solo or ensemble character; no prescribed singer gender',
    'Instrumental passages, humming and chanting are welcome where natural to the reference',
    'Pleasant sustained listening, warm balanced dynamics, musical momentum and gradual organic development',
    'Natural spacious reverberation, coherent performance and smooth continuous transitions',
]
NEGATIVE = ['English lyrics', 'English speech', 'spoken narration', 'copied reference lyrics',
            'quoted reference melody', 'sudden loud accents', 'screaming', 'abrasive distortion',
            'unrelated genre changes', 'mid-song silence and restart', 'abrupt cutoff']


def now():
    return datetime.now(timezone.utc).isoformat()


def load(path):
    if not path.exists():
        return {'schema_version': 1, 'files': {}}
    data = json.loads(path.read_text(encoding='utf-8-sig'))
    if not isinstance(data, dict) or not isinstance(data.get('files'), dict):
        raise ValueError(f'Invalid registry structure: {path}')
    if any(not isinstance(record, dict) for record in data['files'].values()):
        raise ValueError(f'Invalid registry entries: {path}')
    return data


def save(path, data):
    data['updated_utc'] = now()
    fd, name = tempfile.mkstemp(prefix=path.stem + '-', suffix='.tmp', dir=path.parent)
    with os.fdopen(fd, 'w', encoding='utf-8') as stream:
        json.dump(data, stream, indent=2, ensure_ascii=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    # Close the temporary file before replacing the registry on Windows.
    for attempt in range(21):
        try:
            os.replace(name, path)
            return
        except OSError as exc:
            if (isinstance(exc, PermissionError) or getattr(exc, 'winerror', None) in (5, 32, 33)) and attempt < 20:
                time.sleep(0.5)
                continue
            raise RuntimeError(f'Could not save {path}. Latest registry preserved in {name}; recover it before rerunning.') from exc


@contextmanager
def exclusive_lock(folder):
    # OS-owned lock releases automatically when the process exits.
    with (folder / 'norse-generation.lock').open('a+b') as stream:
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
            raise RuntimeError('Another Norse generator is running. Close it before starting another.') from None
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == 'nt':
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def digest(path):
    with path.open('rb') as stream:
        h = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
        return h.hexdigest()


def rejected(record):
    return record.get('status') == 'copyright_rejected' or 'copyrighted_material_detected' in str(record.get('error', ''))


def reference_range(seconds):
    # Use a later passage than the original batch's centered excerpt.
    # For short references narrow the window so its position can still differ.
    usable = int(seconds * 1000) - 500
    width = min(REFERENCE_SECONDS * 1000, usable // 2)
    if width < 3000:
        raise ValueError('Reference too short for conditioning')
    start = int((usable - width) * .85)
    return {'start_ms': start, 'end_ms': start + width}


def lyric_prompt(language, theme, seconds):
    return (
        f'Create a {seconds}-second composition plan for an original meditative Norse folk piece. '
        f'Write original, meaningful lyrics exclusively in {language}, about {theme}. '
        'Use natural vocabulary and grammatical phrases, not invented pseudo-language. '
        'Write short singable lines and recurring refrains with room for extended musical phrases. '
        'Use a gentle opening, a continuous developing middle, and a peaceful conclusion. '
        'Avoid English lyrics, narration, artist names, quotations and existing songs. '
        'Keep the arrangement flexible: singer gender, vocal register, tempo, instruments and rhythmic '
        'character will be determined later by an audio reference. Do not specify a fixed singer or ensemble. '
        'Some passages may be instrumental or wordless; include original lyrics in several passages. '
        'Use 3 to 6 chunks of 15 to 90 seconds, totaling the requested duration. '
        'Put lyrics in each chunk text field, with only section headings in square brackets. '
        'Do not put English performance instructions into lyric lines.'
    )


def build_plan(raw, record):
    # The planner has no audio reference. Discard its invented instrumentation,
    # tempo and singer directives, retaining lyrics and relative section timing.
    chunks = raw.get('chunks') if isinstance(raw, dict) else None
    if not isinstance(chunks, list) or not 1 <= len(chunks) <= 30:
        raise ValueError('Planner returned no valid v2 chunks; no audio generation attempted')
    weights, texts = [], []
    for c in chunks:
        if not isinstance(c, dict) or not isinstance(c.get('text'), str):
            raise ValueError('Invalid planner chunk')
        weight = c.get('duration_ms')
        if isinstance(weight, bool) or not isinstance(weight, (float, int)) or not math.isfinite(weight) or weight <= 0:
            raise ValueError('Invalid planner duration')
        weights.append(weight)
        # Strip section labels and inline English stage directions, never sing them.
        text = re.sub(r'\[[^\]]*\]|\{[^}]*\}', '', c['text']).strip()
        texts.append(text)
    if not any(texts):
        raise ValueError('Planner returned no lyrics. No audio request sent; rerun to request a new plan.')
    total = record['duration_seconds_requested'] * 1000
    sizes = [int(total * w / sum(weights)) for w in weights]
    sizes[-1] += total - sum(sizes)
    if any(not 3000 <= size <= 120000 for size in sizes):
        raise ValueError('Planner sections cannot fit API duration limits; no audio request sent')
    result = []
    for i, (size, lyrics) in enumerate(zip(sizes, texts)):
        styles = POSITIVE + [f'All sung words must be in {record["language"]}; natural pronunciation and phrasing']
        if i == 0:
            styles += ['A soft musical entrance that establishes the reference-inspired character']
        else:
            styles += ['Continue the same performance, voices and instrumental world seamlessly']
        if i == len(sizes) - 1:
            styles += ['Let the final phrase resolve gently with a natural decaying release; no sudden stop']
        result.append(dict(text=f'[Passage {i+1}]\n{lyrics}', duration_ms=size,
                           positive_styles=styles, negative_styles=NEGATIVE, context_adherence='high'))
    # Only condition the opening. Subsequent chunks follow the newly generated
    # performance, rather than repeatedly pulling back toward the source melody.
    result[0].update(conditioning_ref={'song_id': record['reference_song_id'], 'range': record['reference_range']},
                     condition_strength=record['condition_strength'])
    return {'chunks': result}


def check_audio(path, requested):
    from mutagen.mp3 import MP3
    value = float(MP3(path).info.length)
    if not math.isfinite(value) or abs(value - requested) > max(3.0, requested * .02):
        raise ValueError(f'Requested {requested}s, received {value:.2f}s; downloaded audio retained for review')
    return value


def stored_path(record):
    name = record.get('partial_filename', '')
    if not name or Path(name).name != name or '/' in name or '\\' in name:
        raise ValueError('Invalid partial filename in manifest')
    return OUTPUT_DIR / name


def recover(record, manifest, manifest_path, dry_run=False):
    if record.get('status') not in ('downloaded', 'validated'):
        return False
    part = stored_path(record)
    target = OUTPUT_DIR / record['filename']
    stash = ROOT / 'stash/indian/vocals' / record['filename']
    expected = record.get('audio_sha256')
    if expected:
        for candidate in (target, stash):
            if candidate.exists() and digest(candidate) == expected:
                if not dry_run:
                    record.update(status='completed', recovered_utc=now())
                    save(manifest_path, manifest)
                return True
    if not part.exists():
        raise ValueError(f'{record["filename"]}: downloaded audio missing; inspect manifest before retrying')
    actual = check_audio(part, record['duration_seconds_requested'])
    actual_hash = digest(part)
    if expected and actual_hash != expected:
        raise ValueError('Downloaded audio changed; refusing to install it')
    if target.exists() or stash.exists():
        raise ValueError(f'{record["filename"]}: output already exists; retained download needs review')
    if not dry_run:
        record.update(status='validated', audio_sha256=actual_hash, duration_seconds_actual=actual)
        save(manifest_path, manifest)
        # Windows rename refuses to overwrite; preflight also protects POSIX runs.
        part.rename(target)
        record.update(status='completed', completed_utc=now())
        save(manifest_path, manifest)
    return True


def http_check(response, record, phase, key):
    if response.status_code == 200:
        return
    message = response.text[:6000].replace(key, '[REDACTED]')
    record.update(http_status=response.status_code, error=message,
                  request_id=response.headers.get('request-id') or response.headers.get('x-request-id'))
    if 'copyrighted_material_detected' in message:
        record['status'] = 'copyright_rejected'
    elif phase == 'planning':
        record['status'] = 'plan_failed'
    else:
        record['status'] = 'rejected' if 400 <= response.status_code < 500 else 'uncertain'
    raise RuntimeError(f'HTTP {response.status_code}: {message}')


def run(args):
    import requests
    from mutagen.mp3 import MP3
    registry_path = REFERENCE_DIR / REGISTRY_NAME
    if not registry_path.exists():
        raise ValueError(f'Run upload_norse_references.py first: missing {registry_path}')
    registry = load(registry_path)
    if not args.dry_run:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    lock = nullcontext() if args.dry_run else exclusive_lock(OUTPUT_DIR)
    with lock:
        manifest_path = OUTPUT_DIR / MANIFEST_NAME
        manifest = load(manifest_path)
        base = load(OUTPUT_DIR / BASE_MANIFEST_NAME)  # Read-only; optional.
        jobs, blocked, eligible = [], 0, 0
        for index, name in enumerate(FILENAMES):
            ref = registry['files'].get(name, {})
            if rejected(ref) or not ref.get('song_id') or ref.get('status') not in (None, 'uploaded', 'completed'):
                print(f'SKIP {name}: no successful eligible upload')
                continue
            original = base['files'].get(f'norse{index+1:02d}-vocal', {})
            if rejected(original):
                print(f'SKIP {name}: original generation was rejected for copyright')
                continue
            eligible += 1
            job_id = JOB_IDS[index]
            record = manifest['files'].get(job_id, {})
            if record.get('status') == 'completed':
                print(f'SKIP {job_id}: completed (active or stashed)')
                continue
            try:
                recovered = recover(record, manifest, manifest_path, args.dry_run)
            except ValueError as exc:
                if job_id not in args.retry_uncertain:
                    raise ValueError(f'{job_id}: {exc}. Review the retained audio; to authorize another request, use --retry-uncertain {job_id}') from None
                print(f'REVIEW {job_id}: {exc}. Explicit retry authorized; retaining prior partial.')
                recovered = False
            if recovered:
                print(f'RECOVER {job_id}: completed download; no new request')
                continue
            if rejected(record):
                print(f'SKIP {job_id}: previously rejected for copyright')
                blocked += 1
                continue
            if record.get('status') in ('pending', 'uncertain') and job_id not in args.retry_uncertain:
                print(f'SKIP {job_id}: uncertain audio request. Review before --retry-uncertain {job_id}')
                blocked += 1
                continue
            filename = job_id + '.mp3'
            if (OUTPUT_DIR / filename).exists() or (ROOT / 'stash/indian/vocals' / filename).exists():
                print(f'SKIP {job_id}: existing audio; will not overwrite or regenerate')
                continue
            source = REFERENCE_DIR / name
            if not source.exists():
                print(f'SKIP {name}: local reference removed')
                continue
            raw = source.read_bytes()
            ref_hash = hashlib.sha256(raw).hexdigest()
            if ref_hash != ref.get('sha256'):
                raise ValueError(f'{name}: file changed since upload; rerun uploader first')
            duration = float(MP3(io.BytesIO(raw)).info.length)
            if not math.isfinite(duration):
                raise ValueError(f'{name}: invalid duration')
            if record and (record.get('reference_sha256') != ref_hash or record.get('reference_song_id') != ref['song_id']):
                raise ValueError(f'{job_id}: reference changed since the saved request. Review manifest before replacing it.')
            if not record:
                seconds = random.SystemRandom().randint(MIN_SECONDS, MAX_SECONDS)
                language = LANGUAGES[(index + 1) % len(LANGUAGES)]
                if language == original.get('language'):
                    language = LANGUAGES[(LANGUAGES.index(language) + 1) % len(LANGUAGES)]
                seed = random.SystemRandom().randrange(2147483648)
                if seed == original.get('seed'):
                    seed = (seed + 1) % 2147483648
                record = dict(status='new', filename=filename, reference_filename=name, variation='var01',
                              reference_sha256=ref_hash, reference_song_id=ref['song_id'],
                              reference_range=reference_range(duration), condition_strength=CONDITION_STRENGTH,
                              duration_seconds_requested=seconds, language=language, theme=THEMES[index],
                              lyric_prompt=lyric_prompt(language, THEMES[index], seconds),
                              seed=seed,
                              model_id=MODEL_ID, output_format=OUTPUT_FORMAT, created_utc=now())
            jobs.append((job_id, record))
        if not eligible:
            raise ValueError('No successfully uploaded Norse references found in the registry')
        if args.limit is not None:
            jobs = jobs[:args.limit]
        print(f'\n{len(jobs)} pending tracks; {sum(r["duration_seconds_requested"] for _,r in jobs)/60:.1f} minutes requested.\nOutput: {OUTPUT_DIR}', flush=True)
        if args.dry_run:
            for job_id, r in jobs:
                print(f'{job_id}: {r["duration_seconds_requested"]}s, {r["language"]}, {r["condition_strength"]} reference {r["reference_range"]}\n{r["lyric_prompt"]}')
            return 1 if blocked else 0
        if not jobs:
            return 1 if blocked else 0
        key = (ROOT / 'eleven-labs.txt').read_text(encoding='utf-8-sig').strip()
        if not key:
            raise ValueError('eleven-labs.txt is empty')
        with requests.Session() as session:
            for position, (job_id, record) in enumerate(jobs, 1):
                previous = manifest['files'].get(job_id)
                if previous:
                    manifest.setdefault('history', []).append({'job_id': job_id, 'record': json.loads(json.dumps(previous))})
                manifest['files'][job_id] = record
                print(f'[{position}/{len(jobs)}] {job_id}: {record["duration_seconds_requested"]}s, {record["language"]}', flush=True)
                phase = 'planning'
                try:
                    if not record.get('composition_plan'):
                        record['status'] = 'planning'
                        save(manifest_path, manifest)
                        print('  Writing original lyrics and section plan...', flush=True)
                        with session.post('https://api.elevenlabs.io/v1/music/plan', headers={'xi-api-key': key},
                                          json={'prompt': record['lyric_prompt'], 'music_length_ms': record['duration_seconds_requested'] * 1000,
                                                'model_id': MODEL_ID}, timeout=(30, 300), allow_redirects=False) as response:
                            http_check(response, record, phase, key)
                            raw_plan = response.json()
                        record['raw_lyric_plan'] = raw_plan
                        record['composition_plan'] = build_plan(raw_plan, record)
                        record['status'] = 'planned'
                        save(manifest_path, manifest)
                    phase = 'audio'
                    record.update(status='pending', started_utc=now(),
                                  partial_filename=f'{job_id}-{uuid.uuid4().hex[:12]}.mp3.part')
                    # New partial for each authorized request; never confuse an old
                    # short download with the next attempt's audio.
                    for field in ('audio_sha256', 'duration_seconds_actual', 'generated_song_id', 'error', 'http_status', 'request_id'):
                        record.pop(field, None)
                    save(manifest_path, manifest)
                    print('  Generating reference-inspired music...', flush=True)
                    with session.post('https://api.elevenlabs.io/v1/music',
                                      headers={'xi-api-key': key, 'Accept': 'audio/mpeg'},
                                      params={'output_format': OUTPUT_FORMAT},
                                      json={'model_id': MODEL_ID, 'composition_plan': record['composition_plan'],
                                            'seed': record['seed'], 'store_for_inpainting': True},
                                      timeout=(30, 1800), allow_redirects=False, stream=True) as response:
                        http_check(response, record, phase, key)
                        record['generated_song_id'] = response.headers.get('song-id')
                        save(manifest_path, manifest)
                        with stored_path(record).open('xb') as stream:
                            for block in response.iter_content(1024 * 1024):
                                if block:
                                    stream.write(block)
                            stream.flush()
                            os.fsync(stream.fileno())
                    record['status'] = 'downloaded'
                    save(manifest_path, manifest)
                    recover(record, manifest, manifest_path)
                    print(f'  Saved {record["filename"]} ({record["duration_seconds_actual"]:.1f}s)', flush=True)
                except BaseException as exc:
                    if isinstance(exc, (SystemExit, GeneratorExit)):
                        raise
                    if record.get('status') == 'pending':
                        record['status'] = 'uncertain'
                    elif record.get('status') == 'planning':
                        record['status'] = 'plan_failed'
                    record['error'] = str(exc).replace(key, '[REDACTED]') or 'Interrupted'
                    save(manifest_path, manifest)
                    if isinstance(exc, KeyboardInterrupt):
                        raise
                    raise RuntimeError(f'{job_id}: {record["error"]}\nStopped. Earlier tracks and downloaded audio are preserved.') from None
        print(f'Finished. Manifest: {manifest_path}')
        return 1 if blocked else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--limit', type=int, help='Maximum new tracks this run; use 1 for an audition')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--retry-uncertain', action='append', default=[], choices=JOB_IDS, metavar='JOB_ID')
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error('--limit must be positive')
    try:
        return run(args)
    except KeyboardInterrupt:
        print('\nStopped. Completed tracks are saved; uncertain audio requests are not automatically repeated.', file=sys.stderr)
        return 130
    except Exception as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
