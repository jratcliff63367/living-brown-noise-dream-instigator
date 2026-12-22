"""Record what happened when the mixer tried to open or play an audio asset.

The playback and guided meditation modules send messages here. A background
listener writes audio-diagnostics.log so disk writes do not hold up playback.
Start with that log when a recording is missing, silent or fails to decode.
"""
import atexit
import functools
import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
import queue
import sys
import threading
import time
import traceback

LOG_PATH = Path(__file__).resolve().parent / "audio-diagnostics.log"
_queue = queue.SimpleQueue()

def note(event, **details):
    # Formatting and disk writes belong to the background writer.
    _queue.put((time.time(), threading.current_thread().name, event, details))

def _writer():
    try:
        handler = RotatingFileHandler(LOG_PATH, maxBytes=8*1024*1024,
                                      backupCount=3, encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(message)s"))
    except Exception as exc:
        print(f"Cannot create diagnostics log {LOG_PATH}: {exc}", file=sys.stderr)
        return
    while True:
        item = _queue.get()
        if item is None:
            break
        stamp, thread, event, details = item
        message = f"{time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(stamp))} [{thread}] {event} {details!r}"
        handler.emit(logging.LogRecord("audio-diagnostics", logging.INFO, "", 0, message, (), None))
    handler.close()

_thread = threading.Thread(target=_writer, name="AudioDiagnostics", daemon=True)
_thread.start()
def _shutdown():
    _queue.put(None)
    _thread.join(timeout=3)
atexit.register(_shutdown)
note("SESSION", python=sys.executable, version=sys.version, cwd=str(Path.cwd()), log=str(LOG_PATH))

def trace(event):
    def decorate(fn):
        @functools.wraps(fn)
        def wrapped(*args, **kwargs):
            start = time.perf_counter()
            note(event + " BEGIN")
            try:
                result = fn(*args, **kwargs)
            except Exception:
                note(event + " FAILED", traceback=traceback.format_exc())
                raise
            note(event + " OK", seconds=round(time.perf_counter()-start, 4))
            return result
        return wrapped
    return decorate

def asset(path, role="audio"):
    # Call only on existing loading threads, never the audio callback.
    p = Path(path).resolve()
    try:
        size = p.stat().st_size
        with p.open("rb") as f:
            header = f.read(160)
        note("ASSET", role=role, path=str(p), bytes=size,
             git_lfs_pointer=header.startswith(b"version https://git-lfs.github.com/spec/v1"))
    except Exception:
        note("ASSET UNAVAILABLE", role=role, path=str(p), traceback=traceback.format_exc())

@trace("AV OPEN")
def open_audio(path, *args, **kwargs):
    import av
    if kwargs.get("mode", args[0] if args else "r") != "w":
        asset(path)
    note("AV OPEN REQUEST", path=str(path), options=repr(kwargs))
    return av.open(path, *args, **kwargs)
