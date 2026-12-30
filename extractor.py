import os
import time
import librosa
import numpy as np
import soundfile as sf

SR = 44100
BEFORE = int(0.05 * SR)   # keep 50 ms before the onset
LENGTH = int(0.30 * SR)   # each clip is 300 ms
GAP = 0.25                # minimum seconds between sounds
QUIET = 0.2               # drop clips quieter than this x the typical peak
ODD = 3.5                 # higher = keeps more unusual-sounding clips


def find_onsets(y):
    return librosa.onset.onset_detect(
        y=y, sr=SR, units="samples", wait=int(GAP * SR / 512))


def describe(clip):
    clip = librosa.util.fix_length(clip, size=LENGTH)
    mfcc = librosa.feature.mfcc(y=clip, sr=SR, n_mfcc=20)[1:]
    return np.concatenate([mfcc.mean(axis=1), mfcc.std(axis=1)])


def good_clips(clips):
    """True for each clip that resembles the rest of the recording."""
    peaks = np.array([np.abs(c).max() for c in clips])
    good = peaks >= QUIET * np.median(peaks)
    if good.sum() < 8:        # too few to judge what is "unusual"
        return good
    F = np.array([describe(c) for c in clips])
    middle = np.median(F[good], axis=0)
    spread = np.median(np.abs(F[good] - middle), axis=0) + 1e-6
    d = np.sqrt(np.mean(((F - middle) / spread) ** 2, axis=1))
    typical = np.median(d[good])
    mad = 1.4826 * np.median(np.abs(d[good] - typical))
    return good & (d <= typical + ODD * mad)


def extract(path, out_dir):
    """Split a wav file into clips. Returns (kept, set_aside)."""
    y, _ = librosa.load(path, sr=SR)
    y = np.pad(y, (int(0.1 * SR), 0))   # so a sound at the very start is found
    clips = [y[max(0, o - BEFORE):][:LENGTH] for o in find_onsets(y)]
    clips = [c for c in clips if len(c) == LENGTH]
    if not clips:
        return 0, 0
    good = good_clips(clips)
    rejected = os.path.join(out_dir, "rejected")
    os.makedirs(rejected, exist_ok=True)
    stamp = time.time_ns()              # keeps names unique across uploads
    for i, (clip, ok) in enumerate(zip(clips, good)):
        folder = out_dir if ok else rejected
        sf.write(os.path.join(folder, f"{stamp}_{i:03d}.wav"), clip, SR)
    return int(good.sum()), int((~good).sum())


if __name__ == "__main__":
    filename = input("Enter file to extract clips from (xyz.wav): ")
    name = os.path.splitext(os.path.basename(filename))[0]
    kept, bad = extract(filename, f"clips/{name}")
    print(f"kept {kept} clips, set aside {bad}")