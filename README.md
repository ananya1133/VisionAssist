# VisionAssist: AI Assistance for the Visually Impaired

A fully offline, real-time AI assistive system for visually impaired users, 
deployable on Raspberry Pi 3B+ as a portable wearable device.

## Features
- 🎯 Real-time object detection (YOLOv8n) with spatial positioning (left/center/right)
- 📏 Monocular distance estimation (validated 1m–10m)
- 📖 Text reading via Tesseract OCR
- 🗣️ Natural voice output with Piper neural TTS (<500ms latency)
- 🎤 Wake-word voice control ("Vision describe / read / mute")
- 📴 Fully offline — no internet required

## Tech Stack
Python • YOLOv8n • OpenCV • Tesseract OCR • Piper TTS • Vosk STT • Raspberry Pi 3B+

## Setup
Install dependencies:
```bash
pip install -r requirements.txt
```
Run on desktop:
```bash
python main.py
```

## Model Downloads
Download these separately and place in the project folder:
- YOLOv8n: [Ultralytics](https://github.com/ultralytics/ultralytics)
- Vosk model: [alphacephei.com/vosk/models](https://alphacephei.com/vosk/models) (small-en-us)
- Piper TTS: [github.com/rhasspy/piper](https://github.com/rhasspy/piper)
