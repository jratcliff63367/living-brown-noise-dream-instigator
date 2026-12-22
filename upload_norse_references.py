#!/usr/bin/env python3
"""Prepare the Nordic folk references for original tracks and variations.

Only the numbered Norse examples are considered. Both Norse generators
read the resulting song IDs, so the same upload can support two different
arrangements. This step does not generate the finished music.

Place beside eleven-labs.txt in the project root; run normally in VS Code.
Dependencies: requests, mutagen (the same environment as previous uploaders).
Registry: ceremonies/indian/vocal-reference/norse-reference-song-ids.json
Completed uploads are reused by filename and SHA256. Missing files are skipped.
Copyright rejections are recorded and not automatically resubmitted.
No automatic paid retries. --retry-uncertain FILENAME explicitly permits retry
of an interrupted request after you have checked its outcome in your account.
--dry-run validates and reports the files without uploads or registry changes.
This script uploads references only; it does not generate vocal tracks.
"""
from __future__ import annotations
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import io
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parent
REFERENCE_DIR = ROOT / 'ceremonies/indian/vocal-reference'
REGISTRY_NAME = 'norse-reference-song-ids.json'
FILENAMES = tuple(f'norse-ref{i:02d}.mp3' for i in range(1, 21))
UPLOAD_URL = 'https://api.elevenlabs.io/v1/music/upload'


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
    with (folder / 'norse-upload.lock').open('a+b') as stream:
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
            raise RuntimeError('Another Norse uploader is running. Close it before starting another.') from None
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == 'nt':
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def run(args):
    import requests
    from mutagen.mp3 import MP3
    folder = REFERENCE_DIR
    if not folder.is_dir():
        raise ValueError(f'Reference folder does not exist: {folder}')
    with exclusive_lock(folder):
        path = folder / REGISTRY_NAME
        registry = load(path)
        old = load(folder / 'reference-song-ids.json')
        prepared, errors = [], []
        missing = 0
        for filename in FILENAMES:
            source = folder / filename
            if not source.exists():
                print(f'SKIP {filename}: file missing (removed or not supplied)', flush=True)
                missing += 1
                continue
            try:
                raw = source.read_bytes()
                duration = float(MP3(io.BytesIO(raw)).info.length)
                if not math.isfinite(duration) or not 10.1 <= duration < 600:
                    raise ValueError(f'duration {duration:.2f}s; use a clip safely over 10 seconds and shorter than 600 seconds')
                prepared.append((filename, raw, duration, hashlib.sha256(raw).hexdigest()))
            except Exception as exc:
                errors.append(f'{filename}: {exc}')
        if errors:
            raise ValueError('No uploads started. Fix these reference files:\n' + '\n'.join(errors))
        if not prepared:
            raise ValueError('No Norse reference files found. Expected norse-ref01.mp3 through norse-ref20.mp3.')
        key = '' if args.dry_run else (ROOT / 'eleven-labs.txt').read_text(encoding='utf-8-sig').strip()
        if not args.dry_run and not key:
            raise ValueError('eleven-labs.txt is empty.')
        print(f'Reference folder: {folder}\nRegistry: {path}\nFiles: {len(prepared)}', flush=True)
        uploaded = skipped = failed = blocked = uncertain = planned = 0
        with requests.Session() as session:
            for filename, raw, duration, digest in prepared:
                current = registry['files'].get(filename, {})
                candidates = (current, old['files'].get(filename, {}))
                reuse = next((r for r in candidates if r.get('song_id') and r.get('sha256') == digest
                              and r.get('status') not in ('copyright_rejected', 'rejected', 'uncertain', 'uploading')), None)
                if reuse:
                    print(f'SKIP {filename}: already uploaded as {reuse["song_id"]}', flush=True)
                    if not args.dry_run and reuse is not current:
                        registry['files'][filename] = dict(reuse)
                        save(path, registry)
                    skipped += 1
                    continue
                rejected = any(r.get('sha256') == digest and
                               (r.get('status') == 'copyright_rejected' or
                                'copyrighted_material_detected' in str(r.get('error', '')))
                               for r in candidates)
                if rejected:
                    print(f'SKIP {filename}: previously rejected for copyright; no upload attempted.', flush=True)
                    blocked += 1
                    continue
                if current.get('status') in ('uploading', 'uncertain') and filename not in args.retry_uncertain:
                    print(f'SKIP {filename}: prior outcome uncertain. Review before using --retry-uncertain {filename}.', flush=True)
                    uncertain += 1
                    continue
                print(f'UPLOAD {filename}: {duration:.2f}s, {len(raw):,} bytes' + (' [dry run]' if args.dry_run else ''), flush=True)
                planned += 1
                if args.dry_run:
                    continue
                if current:
                    registry.setdefault('history', []).append({'filename': filename, 'record': current})
                record = dict(filename=filename, sha256=digest, size_bytes=len(raw), duration_seconds=duration,
                              status='uploading', started_utc=now())
                registry['files'][filename] = record
                save(path, registry)
                try:
                    with session.post(UPLOAD_URL, headers={'xi-api-key': key},
                                      files={'file': (filename, raw, 'audio/mpeg')},
                                      timeout=(30, 600), allow_redirects=False) as response:
                        record['request_id'] = response.headers.get('request-id') or response.headers.get('x-request-id')
                        if response.status_code != 200:
                            message = response.text[:4000].replace(key, '[REDACTED]')
                            record.update(status='rejected' if 400 <= response.status_code < 500 else 'uncertain',
                                          http_status=response.status_code, error=message)
                            if 'copyrighted_material_detected' in message:
                                record['status'] = 'copyright_rejected'
                            save(path, registry)
                            print(f'FAILED {filename}: HTTP {response.status_code}\n{message}', flush=True)
                            failed += 1
                            # Stop on account, credit, rate-limit or server errors.
                            # Ordinary file validation/copyright errors don't stop the batch.
                            if response.status_code not in (400, 422) or any(t in message.lower() for t in
                                    ('quota_exceeded', 'insufficient_credits', 'credit_balance', 'payment_required')):
                                break
                            continue
                        try:
                            song_id = response.json().get('song_id')
                            if not isinstance(song_id, str) or not song_id.strip():
                                raise ValueError('Response has no song_id')
                        except (ValueError, AttributeError):
                            record.update(status='uncertain', error='Success response contained no valid song_id.')
                            save(path, registry)
                            raise RuntimeError(f'{filename}: upload may have succeeded; inspect registry/account before retrying.') from None
                except requests.RequestException as exc:
                    record.update(status='uncertain', error=str(exc).replace(key, '[REDACTED]'))
                    save(path, registry)
                    raise RuntimeError(f'{filename}: connection interrupted; outcome uncertain. Earlier song IDs are saved.') from None
                record.update(status='uploaded', song_id=song_id.strip(), uploaded_utc=now())
                save(path, registry)
                print(f'  song_id={record["song_id"]}', flush=True)
                uploaded += 1
        print(f'Finished. Uploaded: {uploaded}; reused: {skipped}; missing: {missing}; copyright skips: {blocked}; uncertain skips: {uncertain}; failed: {failed}\nRegistry: {path}')
        if args.dry_run:
            print(f'Dry run: {planned} uploads would be attempted. No requests sent.')
        return 1 if failed or uncertain else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--retry-uncertain', action='append', default=[], choices=FILENAMES, metavar='FILENAME')
    args = parser.parse_args()
    try:
        return run(args)
    except KeyboardInterrupt:
        print('\nStopped. Completed song IDs are saved; an in-flight upload may need review.', file=sys.stderr)
        return 130
    except Exception as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
