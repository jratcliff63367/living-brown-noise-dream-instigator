"""Living Brown Noise guided sequences. Python 3.10+.

No device or Qt dependency in the conductor. Audio is decoded off the audio
thread, then the same sample-clock conductor serves audition and export.
JSON schema version 1: named scenarios containing sequential voice, physiology,
and pause events. All times are seconds; all paths are relative to the JSON.
"""
from __future__ import annotations

import copy
import json
import math
import queue
from dataclasses import dataclass
from pathlib import Path

import numpy as np


PHYSIOLOGY = {
    "type": "physiology", "duration_seconds": 240.0,
    "fade_in_seconds": 15.0, "fade_out_seconds": 30.0,
    "heart_start_bpm": 110.0, "heart_end_bpm": 50.0,
    "breath_start_bpm": 24.0, "breath_end_bpm": 8.0,
    "heart_level_db": 6.0, "breath_depth_db": 12.0,
    "curve": "ease_out", "curve_strength": 3.0,
}
VOICE = {
    "type": "voice", "mantra": "female-om-chant.mp3",
    "voice": "voice-intro.mp3", "mantra_volume": 1.0,
    "voice_volume": 1.0, "pause_after_mantra_seconds": 3.0,
    "pause_after_voice_seconds": 8.0,
}


def example_document():
    return {
        "version": 1,
        "default_scenario": "General introduction",
        "scenarios": [
            {"name": "General introduction", "events": [copy.deepcopy(VOICE)]},
            {"name": "Exertion cooldown", "events": [
                dict(VOICE, voice="exertion-cooldown-voice-intro.mp3"),
                copy.deepcopy(PHYSIOLOGY),
                {"type": "pause", "duration_seconds": 30.0},
            ]},
        ],
    }


def number(event, key, low, high):
    value = event.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{key} must be a number")
    value = float(value)
    if not math.isfinite(value) or not low <= value <= high:
        raise ValueError(f"{key} must be between {low:g} and {high:g}")
    return value


def validate_event(event):
    if not isinstance(event, dict):
        raise ValueError("Each event must be an object")
    kind = event.get("type")
    defaults = VOICE if kind == "voice" else PHYSIOLOGY if kind == "physiology" else {}
    e = {**defaults, **event}
    if kind == "voice":
        for key in ("mantra", "voice"):
            if not isinstance(e.get(key), str) or not e[key].strip():
                raise ValueError(f"Every voice event needs a {key} filename")
        for key in ("mantra_volume", "voice_volume"):
            e[key] = number(e, key, 0, 2)
        for key in ("pause_after_mantra_seconds", "pause_after_voice_seconds"):
            e[key] = number(e, key, 0, 3600)
    elif kind == "physiology":
        e["duration_seconds"] = number(e, "duration_seconds", 1, 7200)
        for key in ("fade_in_seconds", "fade_out_seconds"):
            e[key] = number(e, key, 0.1, 3600)
        if e["fade_in_seconds"] + e["fade_out_seconds"] > e["duration_seconds"]:
            raise ValueError("Fade-in + fade-out must fit within the total duration")
        for key in ("heart_start_bpm", "heart_end_bpm"):
            e[key] = number(e, key, 30, 180)
        for key in ("breath_start_bpm", "breath_end_bpm"):
            e[key] = number(e, key, 3, 40)
        e["heart_level_db"] = number(e, "heart_level_db", -36, 24)
        e["breath_depth_db"] = number(e, "breath_depth_db", 0, 24)
        e["curve_strength"] = number(e, "curve_strength", 0.1, 8)
        if e["curve"] not in ("linear", "ease_out"):
            raise ValueError("curve must be linear or ease_out")
    elif kind == "pause":
        e["duration_seconds"] = number(e, "duration_seconds", 0.01, 86400)
    else:
        raise ValueError(f"Unknown event type: {kind!r}")
    allowed = set(defaults) if defaults else {"type", "duration_seconds"}
    if set(e) - allowed:
        raise ValueError(f"Unknown {kind} fields: {', '.join(sorted(set(e) - allowed))}")
    return e


def validate_document(document):
    if not isinstance(document, dict) or document.get("version") != 1:
        raise ValueError("Expected guided JSON version 1")
    scenarios = document.get("scenarios")
    if not isinstance(scenarios, list) or not scenarios:
        raise ValueError("scenarios must be a nonempty list")
    result = copy.deepcopy(document)
    names = set()
    for s in result["scenarios"]:
        if not isinstance(s, dict) or not isinstance(s.get("name"), str) or not s["name"].strip():
            raise ValueError("Each scenario needs a name")
        if s["name"] in names:
            raise ValueError("Scenario names must be unique")
        names.add(s["name"])
        if not isinstance(s.get("events"), list) or not s["events"]:
            raise ValueError(f"{s['name']}: events must be a nonempty list")
        s["events"] = [validate_event(e) for e in s["events"]]
    if result.get("default_scenario", result["scenarios"][0]["name"]) not in names:
        raise ValueError("default_scenario is not a scenario name")
    return result


def ease(x):
    return 0.5 - 0.5 * np.cos(np.pi * np.clip(x, 0, 1))


def physiology_curves(event, seconds):
    """Recover to endpoint before exit fade; exit hands control back to baseline."""
    d = event["duration_seconds"]
    fi, fo = event["fade_in_seconds"], event["fade_out_seconds"]
    u = np.clip((seconds - fi) / max(1e-9, d - fi - fo), 0, 1)
    if event["curve"] == "ease_out":
        k = event["curve_strength"]
        u = -np.expm1(-k * u) / -math.expm1(-k)
    weight = ease(seconds / fi) * ease((d - seconds) / fo)
    heart = event["heart_start_bpm"] + u * (event["heart_end_bpm"] - event["heart_start_bpm"])
    breath = event["breath_start_bpm"] + u * (event["breath_end_bpm"] - event["breath_start_bpm"])
    return weight, heart, breath


def decode_audio(path, rate, cancel=None):
    """Worker-only decode; exact sample count, bounded total per unique clip."""
    import av
    chunks = []
    count = 0
    with av.open(str(path)) as container:
        stream = container.streams.audio[0]
        resampler = av.AudioResampler(format="fltp", layout="stereo", rate=rate)
        for frame in container.decode(stream):
            if cancel is not None and cancel.is_set():
                raise InterruptedError("Guided audio preparation cancelled")
            for converted in resampler.resample(frame):
                data = np.ascontiguousarray(converted.to_ndarray().T, dtype=np.float32)
                chunks.append(data)
                count += len(data)
                if count > rate * 1200:
                    raise ValueError(f"Guided clip exceeds the 20-minute limit: {path}")
        for converted in resampler.resample(None):
            chunks.append(np.ascontiguousarray(converted.to_ndarray().T, dtype=np.float32))
    if not chunks:
        raise ValueError(f"Empty audio: {path}")
    audio = np.concatenate(chunks)
    if not np.isfinite(audio).all():
        raise ValueError(f"Non-finite audio: {path}")
    audio.flags.writeable = False
    return audio


@dataclass(frozen=True)
class PreparedEvent:
    kind: str
    frames: int
    spec: dict
    audio: object = None
    label: str = ""


def prepare_events(events, base_directory, sample_rate, cancel=None, decoder=decode_audio):
    """Call on loader/export worker, never GUI/audio callback. Reuses repeated clips."""
    result, cache = [], {}
    total_bytes = 0
    for event in events:
        if cancel is not None and cancel.is_set():
            raise InterruptedError("Cancelled")
        e = validate_event(event)
        if e["type"] == "voice":
            for key, pause in (("mantra", "pause_after_mantra_seconds"), ("voice", "pause_after_voice_seconds")):
                path = (Path(base_directory) / e[key]).resolve()
                if path not in cache:
                    if not path.is_file():
                        raise FileNotFoundError(f"Guided {key} file not found: {path}")
                    cache[path] = decoder(path, sample_rate, cancel)
                    total_bytes += cache[path].nbytes
                    if total_bytes > 512 * 1024 * 1024:
                        raise ValueError("This scenario exceeds the 512 MB guided audio budget; split it into shorter scenarios")
                audio = cache[path]
                result.append(PreparedEvent(key, len(audio), e, audio, path.name))
                if e[pause] > 0:
                    result.append(PreparedEvent("pause", max(1, round(e[pause] * sample_rate)), {}, label="Quiet interval"))
        else:
            result.append(PreparedEvent(e["type"], max(1, round(e["duration_seconds"] * sample_rate)), e, label=e["type"]))
    return tuple(result)


class GuidedEngine:
    """GUI publishes commands; only the audio/export thread owns playback state."""
    def __init__(self, sample_rate):
        self.sample_rate = int(sample_rate)
        self.commands = queue.SimpleQueue()
        self.journal = queue.SimpleQueue()
        self.events = ()
        self.index = self.offset = self.elapsed = self.clock = 0
        self.stopping = None
        self.status = "Ready"
        self.busy = False
        self.revision = 0

    def start(self, events):
        self.commands.put(("start", events))

    def stop(self, seconds=5.0):
        self.commands.put(("stop", max(0.1, float(seconds))))

    def drain_log(self):
        rows = []
        while True:
            try:
                rows.append(self.journal.get_nowait())
            except queue.Empty:
                return rows

    def render(self, count):
        while True:
            try:
                kind, value = self.commands.get_nowait()
            except queue.Empty:
                break
            if kind == "start":
                # GUI prevents replacement while playing: stop/fade before retesting.
                if self.busy:
                    continue
                self.events, self.index, self.offset, self.elapsed = value, 0, 0, 0
                self.stopping = None
                self.busy = bool(value)
                self.revision += 1
            elif self.busy and self.stopping is None:
                self.stopping = [0, max(1, round(value * self.sample_rate))]
        out = np.zeros((count, 2), dtype=np.float32)
        weight = np.zeros(count, dtype=np.float32)
        heart = np.zeros(count, dtype=np.float32)
        breath = np.zeros(count, dtype=np.float32)
        heart_db = np.zeros(count, dtype=np.float32)
        breath_db = np.zeros(count, dtype=np.float32)
        written = 0
        while written < count and self.busy:
            e = self.events[self.index]
            if self.offset == 0:
                self.journal.put((self.clock + written, "GUIDED", e.label))
            n = min(count - written, e.frames - self.offset)
            sl = slice(written, written + n)
            positions = np.arange(self.offset, self.offset + n)
            if e.kind in ("mantra", "voice"):
                gain = e.spec[e.kind + "_volume"]
                if e.kind == "mantra":
                    envelope = ease(positions / max(1, e.frames - 1))
                else:
                    envelope = np.ones(n)
                # 8 ms de-click only; spoken words otherwise retain fixed volume.
                edge = max(1, round(self.sample_rate * 0.008))
                envelope *= np.minimum(1, positions / edge)
                envelope *= np.minimum(1, (e.frames - 1 - positions) / edge)
                out[sl] = e.audio[self.offset:self.offset+n] * (gain * envelope[:, None])
            elif e.kind == "physiology":
                w, h, b = physiology_curves(e.spec, positions / self.sample_rate)
                weight[sl], heart[sl], breath[sl] = w, h, b
                heart_db[sl], breath_db[sl] = e.spec["heart_level_db"], e.spec["breath_depth_db"]
            self.offset += n
            self.elapsed += n
            written += n
            self.status = f"{e.label} — {self.offset/self.sample_rate:.1f} / {e.frames/self.sample_rate:.1f}s"
            if e.kind == "physiology":
                self.status += f" | target heart {heart[written-1]:.1f} BPM; breath {breath[written-1]:.1f}/min"
            if self.offset == e.frames:
                self.index += 1
                self.offset = 0
                if self.index == len(self.events):
                    self.busy = False
                    self.events = ()
                    self.status = "Complete — ordinary brown noise continues"
                    self.journal.put((self.clock + written, "GUIDED", "Complete"))
        if self.stopping is not None:
            pos, length = self.stopping
            release = 1 - ease((pos + np.arange(count)) / length)
            out *= release[:, None]
            weight *= release
            self.stopping[0] += count
            self.status = "Fading back to normal…"
            if self.stopping[0] >= length:
                self.busy = False
                self.events = ()
                self.stopping = None
                self.status = "Stopped — ordinary brown noise continues"
                self.journal.put((self.clock + count, "GUIDED", "Stopped"))
        self.clock += count
        return out, weight, heart, breath, heart_db, breath_db


def create_panel(parent, mixer, start_audio, save_settings, float_control, saved=None):
    """Qt is imported only for the application; the conductor remains testable."""
    from PySide6.QtCore import Qt, QThread, Signal, QTimer
    from PySide6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QFormLayout,
        QCheckBox, QToolButton, QLabel, QPushButton, QComboBox, QLineEdit,
        QFileDialog, QMessageBox, QGroupBox)
    import threading

    class Loader(QThread):
        loaded = Signal(object)
        failed = Signal(str)

        def __init__(self, events, base, owner):
            super().__init__(owner)
            self.events, self.base = events, base
            self.cancel = threading.Event()

        def run(self):
            try:
                self.loaded.emit(prepare_events(self.events, self.base, int(mixer.sample_rate), self.cancel))
            except Exception as exc:
                self.failed.emit(str(exc))

    class Panel(QWidget):
        def __init__(self):
            super().__init__(parent)
            self.loading = False
            self.load_error = None
            self.load_cancelled = False
            self.expected_revision = 0
            self.loader = None
            self.requested = False
            self.saved = saved or {}
            self.base = Path(self.saved.get("base_directory") or (Path(__file__).resolve().parent / "ceremonies/indian/guided-meditation"))
            try:
                self.document = validate_document(self.saved.get("document") or example_document())
            except ValueError:
                self.document = example_document()
            self.current_scenario = self.current_event = 0
            layout = QVBoxLayout(self)
            layout.setContentsMargins(0, 0, 0, 0)
            self.enabled = QCheckBox("Guided meditation mode (pauses random ceremonies and ambients)")
            self.enabled.setChecked(bool(self.saved.get("enabled", False)))
            mixer.guided_enabled = self.enabled.isChecked()
            mixer.guided_mix = float(mixer.guided_enabled)
            layout.addWidget(self.enabled)
            self.expand = QToolButton()
            self.expand.setText("Guided meditation — sequence and interactive tests")
            self.expand.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
            self.expand.setCheckable(True)
            layout.addWidget(self.expand)
            self.body = QWidget()
            layout.addWidget(self.body)
            body = QVBoxLayout(self.body)
            body.setAlignment(Qt.AlignmentFlag.AlignTop)
            layout.setAlignment(Qt.AlignmentFlag.AlignTop)
            note = QLabel("Changes apply on the next test/run. Stop gently before restarting. Each voice gets its complete mantra prelude. Guided mode continues with brown noise after a scenario ends.")
            note.setWordWrap(True)
            body.addWidget(note)
            self.path_label = QLabel()
            self.path_label.setWordWrap(True)
            body.addWidget(self.path_label)
            row = QHBoxLayout()
            for text, fn in (("Load JSON…", self.load), ("Save JSON…", self.save)):
                b = QPushButton(text); b.clicked.connect(fn); row.addWidget(b)
            body.addLayout(row)
            self.scenario = QComboBox()
            self.scenario.addItems([s["name"] for s in self.document["scenarios"]])
            index = self.scenario.findText(self.saved.get("scenario", self.document.get("default_scenario", "")))
            self.scenario.setCurrentIndex(max(0, index))
            self.current_scenario = self.scenario.currentIndex()
            body.addWidget(QLabel("Scenario (also used for export from its beginning):"))
            body.addWidget(self.scenario)
            self.event = QComboBox()
            body.addWidget(QLabel("Event to edit/test:"))
            body.addWidget(self.event)
            self.voice_box = QGroupBox("Voice with mantra prelude")
            vf = QFormLayout(self.voice_box)
            self.files = {}
            for key, title in (("mantra", "Mantra MP3"), ("voice", "Voice MP3")):
                entry = QLineEdit()
                browse = QPushButton("Browse…")
                browse.clicked.connect(lambda checked=False, k=key: self.browse(k))
                r = QHBoxLayout(); r.addWidget(entry); r.addWidget(browse)
                vf.addRow(title, r); self.files[key] = entry
                entry.editingFinished.connect(save_settings)
            self.voice_controls = {}
            for key, title, lo, hi, step, suffix in (
                ("mantra_volume", "Mantra maximum gain", 0, 2, .01, " ×"),
                ("voice_volume", "Voice fixed gain", 0, 2, .01, " ×"),
                ("pause_after_mantra_seconds", "Quiet space before speech", 0, 120, .5, " s"),
                ("pause_after_voice_seconds", "Quiet space after speech", 0, 300, .5, " s")):
                c = float_control(minimum=lo, maximum=hi, value=VOICE[key], step=step, decimals=2,
                                  suffix=suffix, on_change=lambda value: save_settings())
                vf.addRow(title, c); self.voice_controls[key] = c
            body.addWidget(self.voice_box)
            self.phys_box = QGroupBox("Heartbeat and breath transition")
            pf = QFormLayout(self.phys_box)
            self.phys_controls = {}
            for key, title, lo, hi, step, suffix in (
                ("duration_seconds", "Total time (includes both fades)", 1, 1800, 1, " s"),
                ("fade_in_seconds", "Fade into override", .1, 300, .1, " s"),
                ("fade_out_seconds", "Fade back to normal", .1, 300, .1, " s"),
                ("heart_start_bpm", "Starting heart rate", 30, 180, 1, " BPM"),
                ("heart_end_bpm", "Ending heart rate", 30, 180, 1, " BPM"),
                ("breath_start_bpm", "Starting respiration", 3, 40, .1, " /min"),
                ("breath_end_bpm", "Ending respiration", 3, 40, .1, " /min"),
                ("heart_level_db", "Maximum heartbeat level", -36, 24, .5, " dB"),
                ("breath_depth_db", "Maximum breath strength", 0, 24, .5, " dB swing"),
                ("curve_strength", "Ease-out strength", .1, 8, .1, "")):
                c = float_control(minimum=lo, maximum=hi, value=PHYSIOLOGY[key], step=step, decimals=1,
                                  suffix=suffix, on_change=lambda value: save_settings())
                pf.addRow(title, c); self.phys_controls[key] = c
            self.curve = QComboBox(); self.curve.addItems(["ease_out", "linear"])
            self.curve.currentIndexChanged.connect(lambda _: save_settings())
            pf.addRow("Rate transition curve", self.curve)
            detail = QLabel("Breathing uses the existing brown-noise modulation, so its level is a dB swing rather than a separate recording volume. Heartbeat stays at a near, stable position during the exercise. Rates are targets with the existing gentle biological variation.")
            detail.setWordWrap(True); pf.addRow(detail)
            body.addWidget(self.phys_box)
            self.pause = float_control(minimum=.01, maximum=3600, value=30, step=.01,
                                       decimals=2, suffix=" s", on_change=lambda _: save_settings())
            body.addWidget(self.pause)
            self.actions = []
            for text, kind in (("Test mantra + voice only", "voice"),
                               ("Test heartbeat + breath only", "physiology"),
                               ("Run selected scenario", "scenario")):
                b = QPushButton(text); b.clicked.connect(lambda checked=False, k=kind: self.run_test(k))
                body.addWidget(b); self.actions.append(b)
            self.stop_button = QPushButton("Stop guided sequence gently (5 seconds)")
            self.stop_button.clicked.connect(self.stop)
            body.addWidget(self.stop_button)
            self.status = QLabel("Ready"); self.status.setWordWrap(True); body.addWidget(self.status)
            self.expand.toggled.connect(self.toggle_panel)
            self.expand.setChecked(bool(self.saved.get("expanded", True)))
            self.toggle_panel(self.expand.isChecked())
            self.enabled.toggled.connect(self.toggle_mode)
            self.scenario.currentIndexChanged.connect(self.change_scenario)
            self.event.currentIndexChanged.connect(self.change_event)
            self.populate_events()
            self.timer = QTimer(self); self.timer.timeout.connect(self.poll); self.timer.start(100)

        def toggle_panel(self, value):
            self.body.setVisible(value)
            self.expand.setArrowType(Qt.ArrowType.DownArrow if value else Qt.ArrowType.RightArrow)
            save_settings()

        def toggle_mode(self, value):
            mixer.guided_enabled = bool(value)
            if not value:
                self.stop()
            save_settings()

        def read_controls(self, kind):
            if kind == "voice":
                return {"type": kind, **{k: c.text().strip() for k, c in self.files.items()},
                        **{k: c.spin.value() for k, c in self.voice_controls.items()}}
            if kind == "physiology":
                return {"type": kind, **{k: c.spin.value() for k, c in self.phys_controls.items()},
                        "curve": self.curve.currentText()}
            return {"type": "pause", "duration_seconds": self.pause.spin.value()}

        def commit(self):
            events = self.document["scenarios"][self.current_scenario]["events"]
            kind = events[self.current_event]["type"]
            events[self.current_event] = self.read_controls(kind)

        def populate_events(self):
            events = self.document["scenarios"][self.current_scenario]["events"]
            self.event.blockSignals(True); self.event.clear()
            self.event.addItems([f"{i+1}. {e['type']}" for i, e in enumerate(events)])
            self.event.blockSignals(False); self.current_event = 0
            self.show_event()
            self.path_label.setText(f"Audio paths relative to: {self.base}")

        def show_event(self):
            e = self.document["scenarios"][self.current_scenario]["events"][self.current_event]
            kind = e["type"]
            self.voice_box.setVisible(kind == "voice")
            self.phys_box.setVisible(kind == "physiology")
            self.pause.setVisible(kind == "pause")
            if kind == "voice":
                for k, c in self.files.items(): c.setText(e[k])
                for k, c in self.voice_controls.items(): c.set_value(e[k], notify=False)
            elif kind == "physiology":
                for k, c in self.phys_controls.items():
                    # JSON can use the full validated range, beyond the initial slider span.
                    if e[k] > c.maximum:
                        c.maximum = e[k]; c.spin.setMaximum(e[k])
                        c.slider.setMaximum(round((c.maximum-c.minimum)/c.step))
                    c.set_value(e[k], notify=False)
                self.curve.setCurrentText(e["curve"])
            else:
                if e["duration_seconds"] > self.pause.maximum:
                    self.pause.maximum = e["duration_seconds"]
                    self.pause.spin.setMaximum(self.pause.maximum)
                    self.pause.slider.setMaximum(round((self.pause.maximum-self.pause.minimum)/self.pause.step))
                self.pause.set_value(e["duration_seconds"], notify=False)
            self.actions[0].setVisible(kind == "voice")
            self.actions[1].setVisible(kind == "physiology")

        def change_scenario(self, index):
            if index < 0: return
            self.commit(); self.current_scenario = index; self.populate_events(); save_settings()

        def change_event(self, index):
            if index < 0: return
            self.commit(); self.current_event = index; self.show_event(); save_settings()

        def browse(self, key):
            path, _ = QFileDialog.getOpenFileName(self, "Choose guided audio", str(self.base), "Audio (*.mp3 *.wav *.flac);;All files (*)")
            if path:
                try: path = str(Path(path).relative_to(self.base))
                except ValueError: pass
                self.files[key].setText(path); save_settings()

        def snapshot(self):
            self.commit()
            return {"enabled": self.enabled.isChecked(), "expanded": self.expand.isChecked(),
                    "base_directory": str(self.base), "document": copy.deepcopy(self.document),
                    "scenario": self.scenario.currentText()}

        def export_config(self):
            state = self.snapshot()
            if not state["enabled"]: return None
            d = validate_document(state["document"])
            s = next(s for s in d["scenarios"] if s["name"] == state["scenario"])
            return {"name": s["name"], "events": s["events"], "base_directory": str(self.base)}

        def load(self):
            if self.loading or mixer.guided.busy or self.requested: return
            path, _ = QFileDialog.getOpenFileName(self, "Load guided sequence", str(self.base), "JSON (*.json)")
            if not path: return
            try:
                d = validate_document(json.loads(Path(path).read_text(encoding="utf-8-sig")))
                self.document, self.base = d, Path(path).resolve().parent
                self.scenario.blockSignals(True); self.scenario.clear()
                self.scenario.addItems([s["name"] for s in d["scenarios"]])
                i = self.scenario.findText(d.get("default_scenario", ""))
                self.scenario.setCurrentIndex(max(0, i)); self.scenario.blockSignals(False)
                self.current_scenario = self.scenario.currentIndex(); self.populate_events(); save_settings()
            except Exception as exc: QMessageBox.warning(self, "Guided JSON", str(exc))

        def save(self):
            try:
                self.commit(); d = validate_document(self.document)
                path, _ = QFileDialog.getSaveFileName(self, "Save guided sequence", str(self.base / "guided-meditation.json"), "JSON (*.json)")
                if not path: return
                target = Path(path).resolve()
                if not target.suffix: target = target.with_suffix(".json")
                import os
                for s in d["scenarios"]:
                    for e in s["events"]:
                        if e["type"] == "voice":
                            for k in ("mantra", "voice"):
                                absolute = (self.base / e[k]).resolve()
                                try: e[k] = Path(os.path.relpath(absolute, target.parent)).as_posix()
                                except ValueError: e[k] = str(absolute)
                d["default_scenario"] = self.scenario.currentText()
                target.write_text(json.dumps(d, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
                self.document, self.base = d, target.parent
                self.show_event(); self.path_label.setText(f"Audio paths relative to: {self.base}"); save_settings()
            except Exception as exc: QMessageBox.warning(self, "Save guided JSON", str(exc))

        def run_test(self, kind):
            if self.loading or mixer.guided.busy or self.requested: return
            if getattr(parent, "export_worker", None) is not None:
                QMessageBox.information(self, "Export running", "Wait for the current export before live testing."); return
            try:
                self.commit()
                events = (self.document["scenarios"][self.current_scenario]["events"]
                          if kind == "scenario" else [self.read_controls(kind)])
                events = [validate_event(e) for e in events]
                self.load_cancelled = False
                self.load_error = None
                self.loading = True; self.status.setText("Preparing guided audio in the background…")
                self.loader = Loader(copy.deepcopy(events), self.base, self)
                self.loader.loaded.connect(self.loaded)
                self.loader.failed.connect(self.failed)
                self.loader.finished.connect(self.loader.deleteLater)
                self.loader.start()
            except Exception as exc: self.failed(str(exc))

        def loaded(self, events):
            self.loading = False; self.loader = None
            if self.load_cancelled:
                self.status.setText("Preparation cancelled")
                return
            self.enabled.setChecked(True)
            self.requested = True
            self.expected_revision = mixer.guided.revision + 1
            mixer.guided.start(events)
            start_audio()
            save_settings()

        def failed(self, message):
            self.loading = False; self.loader = None
            self.load_error = message
            self.status.setText(message)

        def stop(self):
            self.load_cancelled = True
            if self.loader is not None:
                self.loader.cancel.set()
            mixer.guided.stop(5)

        def poll(self):
            if self.requested and mixer.guided.revision >= self.expected_revision:
                self.requested = False
            if not self.loading and not self.load_error and (mixer.guided.busy or self.requested or mixer.guided.status != "Ready"):
                self.status.setText(mixer.guided.status)
            busy = self.loading or mixer.guided.busy or self.requested
            for b in self.actions: b.setEnabled(not busy)

        def shutdown(self):
            self.load_cancelled = True
            self.timer.stop()
            # A queued success signal can arrive just before QThread.finished.
            # Keep every still-live loader safe through application shutdown.
            for loader in self.findChildren(Loader):
                loader.cancel.set()
                loader.wait()

    return Panel()
