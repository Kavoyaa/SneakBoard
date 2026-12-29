import glob
import json
import os
import re
import shutil
import subprocess
import threading
import time
from collections import deque
 
import librosa
import numpy as np
import sounddevice as sd
import webview
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
 
from extractor import SR, BEFORE, LENGTH, extract, find_onsets
 
BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "triggers")
CONFIG = os.path.join(DATA, "config.json")
HISTORY = int(0.5 * SR)
 
 
def describe(clip):
    clip = librosa.util.fix_length(clip, size=LENGTH)
    mfcc = librosa.feature.mfcc(y=clip, sr=SR, n_mfcc=20)[1:]
    return np.concatenate([mfcc.mean(axis=1), mfcc.std(axis=1)])
 
 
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
                "loudness": self._cfg["loudness"]}
 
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
            count = sum(extract(p, os.path.join(DATA, name)) for p in paths)
        except Exception as e:
            return f"Could not read that file: {e}"
        return f"Added {count} clips to {name}."
 
    def set_command(self, name, command):
        self._cfg["triggers"][name]["command"] = command.strip()
        self._save()
 
    def set_option(self, key, value):
        if key in ("tolerance", "loudness") and float(value) > 0:
            self.stop()
            self._cfg[key] = float(value)
            self._save()
 
    def start(self):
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
        "Sound triggers", os.path.join(BASE, "ui.html"),
        js_api=api, width=640, height=720)
    webview.start(gui="qt")
    api.stop()
 