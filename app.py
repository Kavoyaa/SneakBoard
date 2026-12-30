import glob
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from collections import deque

import librosa
import numpy as np
import sounddevice as sd
import soundfile as sf
import webview
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from extractor import SR, BEFORE, LENGTH, describe, extract, find_onsets

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "triggers")
CONFIG = os.path.join(DATA, "config.json")
HISTORY = int(0.5 * SR)
PREP, SECONDS = 3, 60   # countdown, then recording length


class Api:
    def __init__(self):
        os.makedirs(DATA, exist_ok=True)
        self._cfg = {"tolerance": 1.1, "loudness": 0.05, "triggers": {}}
        if os.path.exists(CONFIG):
            with open(CONFIG) as f:
                self._cfg.update(json.load(f))
        self._log = deque(maxlen=30)
        self._thread = None
        self._stop = threading.Event()
        self._window = None
        self._rec = None
        self._rec_stop = threading.Event()
        self._rec_cancel = False
        self._rec_elapsed, self._rec_result = 0, ""

    def _save(self):
        with open(CONFIG, "w") as f:
            json.dump(self._cfg, f, indent=2)

    def _say(self, text):
        self._log.appendleft(f"{time.strftime('%H:%M:%S')}  {text}")

    def _clips(self, name):
        return glob.glob(os.path.join(DATA, name, "*.wav"))

    # called from the UI
    def state(self):
        triggers = [{"name": n, "command": t["command"], "clips": len(self._clips(n))}
                    for n, t in self._cfg["triggers"].items()]
        return {"triggers": triggers, "tolerance": self._cfg["tolerance"],
                "loudness": self._cfg["loudness"],
                "theme": self._cfg.get("theme", "kitty")}

    def status(self):
        alive = bool(self._thread and self._thread.is_alive())
        return {"listening": alive, "log": list(self._log)}

    def create(self, name):
        name = name.strip()
        if not re.fullmatch(r"[\w -]{1,40}", name):
            return "Use letters, numbers, spaces, - or _ (up to 40)."
        if name.lower() in (n.lower() for n in self._cfg["triggers"]):
            return "That trigger already exists."
        self.stop()
        os.makedirs(os.path.join(DATA, name), exist_ok=True)
        self._cfg["triggers"][name] = {"command": ""}
        self._save()
        return ""

    def delete(self, name):
        self.stop()
        if self._cfg["triggers"].pop(name, None) is not None:
            shutil.rmtree(os.path.join(DATA, name), ignore_errors=True)
            self._save()

    def add_data(self, name):
        dialog = getattr(webview, "FileDialog", None)
        kind = dialog.OPEN if dialog else webview.OPEN_DIALOG
        paths = self._window.create_file_dialog(
            kind, allow_multiple=True, file_types=("WAV files (*.wav)",))
        if not paths:
            return ""
        self.stop()
        try:
            results = [extract(p, os.path.join(DATA, name)) for p in paths]
        except Exception as e:
            return f"Could not read that file: {e}"
        kept, bad = (sum(column) for column in zip(*results))
        return f"Added {kept} clips to {name}, set aside {bad} odd ones."

    def record(self, name):
        if self._recording():
            return "Already recording."
        self.stop()
        self._rec_stop = threading.Event()
        self._rec_cancel = False
        self._rec_elapsed, self._rec_result = -PREP, ""
        self._rec = threading.Thread(target=self._record, args=(name,), daemon=True)
        self._rec.start()
        return ""

    def end_recording(self, cancel):
        self._rec_cancel = bool(cancel)
        self._rec_stop.set()

    def record_status(self):
        return {"active": self._recording(), "elapsed": self._rec_elapsed,
                "seconds": SECONDS, "result": self._rec_result}

    def _recording(self):
        return bool(self._rec and self._rec.is_alive())

    def _record(self, name):
        try:
            chunks, total = [], 0
            with sd.InputStream(samplerate=SR, channels=1, dtype="float32") as mic:
                while total < (PREP + SECONDS) * SR and not self._rec_stop.is_set():
                    chunks.append(mic.read(1024)[0][:, 0].copy())
                    total += 1024
                    self._rec_elapsed = total / SR - PREP
            if self._rec_cancel:
                self._rec_result = "Recording discarded."
                return
            # if saved early, drop the end so the button click is not learned
            end = total - int(0.5 * SR) if self._rec_stop.is_set() else total
            audio = np.concatenate(chunks)[PREP * SR:max(end, 0)]
            if len(audio) < SR:
                self._rec_result = "Too short, nothing saved."
                return
            folder = os.path.join(DATA, name, "recordings")
            os.makedirs(folder, exist_ok=True)
            path = os.path.join(folder, f"{time.time_ns()}.wav")
            sf.write(path, audio, SR)
            kept, bad = extract(path, os.path.join(DATA, name))
            self._rec_result = f"Added {kept} clips to {name}, set aside {bad}."
        except Exception as e:
            self._rec_result = f"Recording failed: {e}"

    def open_folder(self, name):
        path = os.path.join(DATA, name)
        try:
            os.makedirs(path, exist_ok=True)
            if sys.platform == "win32":
                os.startfile(path)
            else:
                opener = "open" if sys.platform == "darwin" else "xdg-open"
                subprocess.Popen([opener, path])
        except OSError as e:
            return f"Could not open the folder: {e}"
        return ""

    def set_command(self, name, command):
        self._cfg["triggers"][name]["command"] = command.strip()
        self._save()

    def set_theme(self, theme):
        if theme in ("light", "dark", "kitty"):
            self._cfg["theme"] = theme
            self._save()

    def set_option(self, key, value):
        if key in ("tolerance", "loudness") and float(value) > 0:
            self.stop()
            self._cfg[key] = float(value)
            self._save()

    def start(self):
        if self._recording():
            return "Finish recording first."
        if self.status()["listening"]:
            return ""
        X, labels = [], []
        for name in self._cfg["triggers"]:
            paths = self._clips(name)
            if len(paths) < 2:
                continue
            for p in paths:
                X.append(describe(librosa.load(p, sr=SR)[0]))
                labels.append(name)
        if not X:
            return "Add training data to a trigger first."
        scaler = StandardScaler().fit(X)
        X, labels = scaler.transform(X), np.array(labels)
        limits = {}
        for name in np.unique(labels):
            own = X[labels == name]
            d, _ = NearestNeighbors(n_neighbors=2).fit(own).kneighbors(own)
            limits[name] = np.percentile(d[:, 1], 95) * self._cfg["tolerance"]
        model = (NearestNeighbors(n_neighbors=1).fit(X), scaler, labels, limits)

        describe(np.zeros(LENGTH, dtype="float32"))   # warm up librosa
        find_onsets(np.zeros(SR, dtype="float32"))
        self._stop = threading.Event()
        self._thread = threading.Thread(
            target=self._listen, args=(model, self._stop), daemon=True)
        self._thread.start()
        return ""

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)

    # live microphone
    def _listen(self, model, stop):
        try:
            buf = np.zeros(HISTORY, dtype="float32")
            pos, last_run = HISTORY, {}
            with sd.InputStream(samplerate=SR, channels=1, dtype="float32") as mic:
                self._say("Listening")
                while not stop.is_set():
                    buf = np.append(buf, mic.read(1024)[0][:, 0])
                    loud = np.flatnonzero(np.abs(buf[pos:]) >= self._cfg["loudness"])
                    if not len(loud):
                        buf = buf[-HISTORY:]
                        pos = len(buf)
                        continue
                    trig = pos + loud[0]
                    end = trig + int(0.4 * SR)
                    if len(buf) < end:
                        continue
                    done = self._handle(model, buf[:end], trig, last_run)
                    cut = max(0, done - HISTORY)
                    buf = buf[cut:]
                    pos = min(done - cut, len(buf))
        except Exception as e:
            self._say(f"Stopped: {e}")

    def _handle(self, model, window, trig, last_run):
        nearest, scaler, labels, limits = model
        near = [o for o in find_onsets(window) if abs(o - trig) <= int(0.1 * SR)]
        start = max(0, (near[0] if near else trig) - BEFORE)
        features = scaler.transform([describe(window[start:start + LENGTH])])
        d, i = nearest.kneighbors(features)
        name = str(labels[i[0][0]])
        score = d[0][0] / limits[name] if limits[name] else float("inf")
        if score > 1:
            self._say(f"unfamiliar (closest: {name}, distance {score:.2f})")
        else:
            self._say(f"{name} (distance {score:.2f})")
            command = self._cfg["triggers"][name]["command"]
            if command and time.time() - last_run.get(name, 0) > 1:
                last_run[name] = time.time()
                subprocess.Popen(command, shell=True)
        return start + LENGTH


if __name__ == "__main__":
    api = Api()
    api._window = webview.create_window(
        "SneakBoard", os.path.join(BASE, "ui.html"),
        js_api=api, width=360, height=540, min_size=(320, 420))
    webview.start(gui="qt" if sys.platform.startswith("linux") else None)
    api.stop()