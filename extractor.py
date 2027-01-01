import os
import time
import librosa
import numpy as np
import soundfile as sf

SR = 44100
BEFORE = int(0.05 * SR)   # keep 50 ms before the onset
LENGTH = int(0.30 * SR)   # each clip is 300 ms
GAP = 0.25                # minimum seconds between sounds


def find_onsets(y):
    return librosa.onset.onset_detect(
        y=y, sr=SR, units="samples", wait=int(GAP * SR / 512))


def extract(path, out_dir):
    """Split a wav file into one clip per sound. Returns how many were saved."""
    y, _ = librosa.load(path, sr=SR)
    y = np.pad(y, (int(0.1 * SR), 0))   # so a sound at the very start is found
    os.makedirs(out_dir, exist_ok=True)
    stamp = time.time_ns()              # keeps names unique across uploads
    saved = 0
    for onset in find_onsets(y):
        start = max(0, onset - BEFORE)
        clip = y[start:start + LENGTH]
        if len(clip) == LENGTH:
            sf.write(os.path.join(out_dir, f"{stamp}_{saved:03d}.wav"), clip, SR)
            saved += 1
    return saved


if __name__ == "__main__":
    filename = input("Enter file to extract clips from (xyz.wav): ")
    name = os.path.splitext(os.path.basename(filename))[0]
    print("saved", extract(filename, f"clips/{name}"), "clips")
