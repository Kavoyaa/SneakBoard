# SneakBoard
Run custom scripts based on sound detection.

SneakBoard is a desktop application that listens for user-defined sounds, recognizes them using audio feature extraction and machine learning, and executes commands when a matching sound is detected.

Instead of relying on predefined sound categories, SneakBoard allows you to train your own sound triggers using WAV recordings.

# Demo
<!-- Add your demo video link here -->

**[Watch SneakBoard in Action](YOUR_DEMO_VIDEO_LINK)**

<!-- Add a screenshot or GIF of the application here -->

<!-- ![SneakBoard Demo](assets/demo.gif) -->

## Features

- **Custom Sound Triggers** – Create and manage your own sound categories.
- **Audio Training** – Upload WAV recordings to build a dataset for each trigger.
- **Sound Recognition** – Extract MFCC features and use nearest-neighbor matching to identify sounds.
- **Real-Time Listening** – Detect sounds through your microphone.
- **Command Execution** – Associate shell commands with recognized sounds.
- **Adjustable Detection** – Configure recognition tolerance and minimum loudness.
- **Live Activity Logs** – Monitor detected sounds and recognition results.

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core application logic |
| Librosa | Audio processing and feature extraction |
| NumPy | Numerical computations |
| Scikit-learn | Feature scaling and nearest-neighbor classification |
| SoundDevice | Live microphone input |
| SoundFile | WAV audio handling |
| PyWebView | Desktop application interface |
| HTML, CSS, JavaScript | User interface |

## Project Structure

```text
SneakBoard/
│
├── app.py             # Main application and sound recognition
├── extractor.py      # Audio segmentation and onset detection
├── ui.html           # Desktop application interface
├── requirements.txt  # Python dependencies
└── triggers/         # Generated trigger data and configuration
```

## Installation

### Prerequisites

- Python 3.10 or later
- A working microphone
- A supported desktop environment
- Qt dependencies for the PyWebView interface

### 1. Clone the repository
```bash
git clone https://github.com/Kavoyaa/SneakBoard.git
cd SneakBoard
```

### 2. Create virtual environment
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install required packages
```bash
pip install -r requirements.txt
```
Install the additional application dependencies:

```bash
pip install sounddevice "pywebview[qt]"
```

### 4. Run the program yippieee
```bash
python app.py
```

The SneakBoard desktop interface should open.

## How It Works

1. **Create a Trigger:** Give your custom sound a name.
2. **Add Training Samples:** Upload WAV recordings containing the sound you want to recognize.
3. **Extract Audio Features:** The application segments recordings into individual sound clips and extracts MFCC-based features.
4. **Build the Recognition Model:** The extracted features are standardized and indexed using a nearest-neighbor model.
5. **Start Listening:** SneakBoard monitors live microphone input and detects sound events.
6. **Recognize and Execute:** When a sound matches a trained trigger within the configured threshold, its associated command is executed.

## Configuration

SneakBoard provides two adjustable detection parameters:

| Parameter | Description |
|---|---|
| Tolerance | Controls how closely an incoming sound must match the training samples. |
| Minimum Loudness | Sets the minimum audio amplitude required to consider a sound event. |

Trigger configurations and training samples are stored locally in the `triggers/` directory.

## 🔒 Security Note

SneakBoard can execute user-configured shell commands. Only configure commands that you understand and trust. Commands are executed with the permissions of the current user.














