# VisionAssist 🎯
**Context-Aware Offline AI Assistant for the Visually Impaired**

---

## What This Does
- Detects objects in real-time using YOLOv8
- Converts detections into natural sentences: *"There is a person in front of you and a chair to your right"*
- Listens for voice commands (offline, using Vosk)
- Reads text from the camera using OCR (Tesseract)
- Speaks everything out loud using pyttsx3

---

## Folder Structure
```
visionassist/
├── main.py       ← Run this
├── vision.py     ← YOLOv8 + context engine
├── voice.py      ← Vosk STT + pyttsx3 TTS
├── ocr.py        ← Tesseract OCR
├── setup.bat     ← Windows one-click setup
├── vosk-model/   ← Download this (see below)
└── README.md
```

---

## Setup (Windows)

### Step 1 — Install Python packages
```bash
pip install ultralytics opencv-python pyttsx3 vosk sounddevice pytesseract
```

### Step 2 — Download Vosk model (voice recognition)
1. Go to: https://alphacephei.com/vosk/models
2. Download: **vosk-model-small-en-us-0.15** (~40MB)
3. Extract → rename folder to **vosk-model**
4. Place inside the `visionassist/` folder

### Step 3 — Install Tesseract OCR (for reading text)
1. Go to: https://github.com/UB-Mannheim/tesseract/wiki
2. Download and install the Windows `.exe`
3. Default path: `C:\Program Files\Tesseract-OCR\`

> **Note:** YOLOv8 model (`yolov8n.pt`) downloads automatically (~6MB) on first run.

---

## Run
```bash
python main.py
```

---

## Controls

| Key | Action |
|-----|--------|
| D | Describe the scene |
| R | Read text (OCR) |
| H | Help |
| Q | Quit |

### Voice Commands
| Say | Action |
|-----|--------|
| "what is around me" | Describe scene |
| "describe" | Describe scene |
| "read text" | Read nearby text |
| "what does it say" | Read nearby text |
| "stop" / "exit" | Quit |

---

## Demo Script (for professors)
1. Run `python main.py`
2. Point camera at the room
3. Press **D** → system speaks what it sees
4. Say **"what is around me"** → same via voice
5. Point camera at a signboard → press **R** → it reads the text aloud
6. Done ✅

---

## Tech Stack
| Component | Technology |
|-----------|-----------|
| Object Detection | YOLOv8n (Ultralytics) |
| Context Engine | Rule-based NLP (Python) |
| OCR | Tesseract + pytesseract |
| Speech Recognition | Vosk (offline) |
| Text-to-Speech | pyttsx3 (offline) |
| Video Processing | OpenCV |
| Parallel Processing | Python threading |
| Language | Python 3.10+ |

---

## If Voice Doesn't Work
The system works perfectly with **keyboard controls only**. Voice is a bonus feature.
Just use D / R / Q keys for the demo if Vosk setup has issues.
