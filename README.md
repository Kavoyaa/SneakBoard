<div align="center">

<img src="assets/sneakboardbanner.png" alt="SneakBoard banner" width="700">

# SneakBoard

Knock on something. Run anything.

![License](https://img.shields.io/badge/license-GPLv3-blue)
![Python](https://img.shields.io/badge/python-3.10%2B-3776AB)
![ML](https://img.shields.io/badge/model-k--NN-c92f6d)
![scikit-learn](https://img.shields.io/badge/built_with-scikit--learn-F7931E)
![UI](https://img.shields.io/badge/UI-pywebview-6b2142)
![Platform](https://img.shields.io/badge/platform-Linux%20%7C%20macOS-555555)

</div>

---

SneakBoard is a desktop app that turns sounds into shortcuts. Teach it the sounds you want, such as a knock on your table or a tap on metal, and give each one a command. When SneakBoard hears that sound through your microphone, it runs the command. Anything unfamiliar is ignored.

<div align="center">

<img src="assets/sneakboard.png" alt="SneakBoard interface" width="300">

</div>


## Demo
**[Watch SneakBoard DEMO video](https://drive.google.com/drive/folders/1D7vE6u0ahadUI9V9xbNtDTW6e7blBRxO)**


## Features

- **Your own triggers:** train on any short, distinct sound instead of fixed categories.
- **Record or upload:** record 60 seconds in the app with a visual tap cue, or add `.wav` files.
- **Automatic cleanup:** quiet and odd-sounding clips are set aside.
- **Unfamiliar sound rejection:** sounds too far from your training data do nothing.
- **Adjustable detection:** tune tolerance and minimum loudness, and watch the activity log.
- **Three themes:** Kitty, Light and Dark.

## Installation

You need Python 3.10 or later and a working microphone. On macOS, allow microphone access for your terminal when asked. On Linux you also need PortAudio (`sudo dnf install portaudio` on Fedora, `sudo apt install libportaudio2` on Ubuntu).

```bash
git clone https://github.com/Kavoyaa/SneakBoard.git
cd SneakBoard
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

## Usage

1. **Create a trigger** and give it a name.
2. **Add training data** with **Record** or **Add file**. Leave about a second between taps.
3. **Enter a command**, such as `firefox` or `xdg-open https://mail.google.com`.
4. **Start listening** and make the sound.

## How it works

```mermaid
flowchart LR
    A[Audio] --> B[Onset detection]
    B --> C[MFCC features]
    C --> D[Nearest neighbour]
    D --> E{Close enough?}
    E -->|Yes| F[Run command]
    E -->|No| G[Ignore]
```

Each sound is cut into a 0.3 second clip and summarised using MFCCs. A new sound is matched to its single closest training clip (k = 1). It only counts if the distance is within that trigger's limit, which is based on how much its own clips differ from each other.

## Tech stack

| Technology | Purpose |
|---|---|
| Python | Application logic |
| librosa, NumPy | Audio processing and features |
| scikit-learn | Scaling and nearest-neighbour search |
| sounddevice, soundfile | Microphone input and WAV files |
| pywebview | Desktop window |
| HTML, CSS, JavaScript | Interface |

## Project structure

```text
SneakBoard/
├── app.py            # Application and sound recognition
├── extractor.py      # Clip splitting and features
├── evaluate.py       # Model evaluation
├── ui.html           # Interface
├── requirements.txt  # Dependencies
├── assets/           # Banner and screenshots
└── triggers/         # Your training data (created on first run)
```

To run `evaluate.py`, also install matplotlib with `pip install matplotlib`.

## Security

SneakBoard runs the shell commands you configure, with your user's permissions. Only add commands you understand and trust, and remember that a false detection will run the command too.

## License

Released under the [GNU General Public License v3.0](LICENSE).
