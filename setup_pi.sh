#!/bin/bash
# ──────────────────────────────────────────────────────────────────────────────
# setup_pi.sh — Full VisionAssist setup for Raspberry Pi 3B+ / 4
#
# Run: chmod +x setup_pi.sh && sudo ./setup_pi.sh
# ──────────────────────────────────────────────────────────────────────────────
set -e

echo "============================================"
echo "  VisionAssist — Raspberry Pi Setup"
echo "============================================"

# 1. System packages
echo "[1/7] Installing system dependencies..."
sudo apt update
sudo apt install -y \
    python3 python3-pip python3-venv python3-dev \
    python3-opencv libopencv-dev \
    tesseract-ocr libtesseract-dev \
    libatlas-base-dev libhdf5-dev \
    libportaudio2 portaudio19-dev \
    espeak-ng libespeak-ng-dev \
    libsndfile1 \
    git wget

# 2. Python virtual environment
echo "[2/7] Creating Python virtual environment..."
cd "$(dirname "$0")"
PROJ_DIR=$(pwd)
python3 -m venv venv --system-site-packages
source venv/bin/activate

# 3. Python packages
echo "[3/7] Installing Python packages..."
pip install --upgrade pip
pip install \
    ultralytics \
    vosk \
    sounddevice \
    numpy \
    piper-tts \
    RPi.GPIO \
    pytesseract \
    picamera2 \
    ncnn

# Note: faster-whisper is too heavy for Pi 3B+ (1GB RAM)
# Using Vosk instead. If you have Pi 4 with 4GB, uncomment:
# pip install faster-whisper

# 4. Download Vosk model (small, ~67MB)
echo "[4/7] Downloading Vosk speech model..."
if [ ! -d "$PROJ_DIR/vosk-model" ]; then
    wget -q https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip \
         -O /tmp/vosk-model.zip
    unzip -q /tmp/vosk-model.zip -d /tmp/
    mv /tmp/vosk-model-small-en-us-0.15 "$PROJ_DIR/vosk-model"
    rm /tmp/vosk-model.zip
    echo "  Vosk model installed."
else
    echo "  Vosk model already exists."
fi

# 5. Download Piper voice model (~60MB)
echo "[5/7] Downloading Piper voice model..."
mkdir -p "$PROJ_DIR/piper-voice"
if [ ! -f "$PROJ_DIR/piper-voice/en_US-amy-medium.onnx" ]; then
    wget -q "https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/amy/medium/en_US-amy-medium.onnx?download=true" \
         -O "$PROJ_DIR/piper-voice/en_US-amy-medium.onnx"
    wget -q "https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/amy/medium/en_US-amy-medium.onnx.json?download=true" \
         -O "$PROJ_DIR/piper-voice/en_US-amy-medium.onnx.json"
    echo "  Piper voice installed."
else
    echo "  Piper voice already exists."
fi

# 6. Download & export YOLO model to NCNN
echo "[6/7] Downloading YOLOv8n and exporting to NCNN..."
if [ ! -d "$PROJ_DIR/yolov8n_ncnn_model" ]; then
    python3 -c "
from ultralytics import YOLO
model = YOLO('yolov8n.pt')
print('Exporting to NCNN (optimized for ARM)...')
model.export(format='ncnn', imgsz=320)
print('Done.')
"
    echo "  YOLOv8n NCNN model ready."
else
    echo "  NCNN model already exists."
fi

# 7. Install systemd service
echo "[7/7] Installing systemd service..."
SERVICE_FILE="/etc/systemd/system/visionassist.service"
sudo tee "$SERVICE_FILE" > /dev/null << SVCEOF
[Unit]
Description=VisionAssist — AI Assistive System
After=multi-user.target sound.target
Wants=sound.target

[Service]
Type=simple
User=$(whoami)
WorkingDirectory=$PROJ_DIR
ExecStart=$PROJ_DIR/venv/bin/python $PROJ_DIR/main.py
Restart=on-failure
RestartSec=5
Environment=PYTHONUNBUFFERED=1

# Audio setup
Environment=PULSE_RUNTIME_PATH=/run/user/$(id -u)/pulse
Environment=XDG_RUNTIME_DIR=/run/user/$(id -u)

[Install]
WantedBy=multi-user.target
SVCEOF

sudo systemctl daemon-reload
sudo systemctl enable visionassist.service
echo "  Service installed and enabled (auto-starts on boot)."

echo ""
echo "============================================"
echo "  Setup complete!"
echo "============================================"
echo ""
echo "  To start now:   sudo systemctl start visionassist"
echo "  To stop:         sudo systemctl stop visionassist"
echo "  View logs:       journalctl -u visionassist -f"
echo "  Run manually:    source venv/bin/activate && python main.py"
echo ""
echo "  GPIO Buttons:"
echo "    Pin 11 (GPIO 17) = Describe scene"
echo "    Pin 13 (GPIO 27) = Read text (OCR)"
echo "    Pin 15 (GPIO 22) = Mute/Unmute"
echo "    Pin 29 (GPIO 5)  = Quit (hold 3 seconds)"
echo "    Wire each button between GPIO pin and any GND pin."
echo ""
echo "  Voice Commands:"
echo "    'vision describe'  'vision read'"
echo "    'vision mute'      'vision quit'"
echo ""
