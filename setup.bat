@echo off
echo ============================================
echo  VisionAssist - Setup Script (Windows)
echo ============================================

echo.
echo [1/4] Installing Python packages...
pip install ultralytics opencv-python pyttsx3 vosk sounddevice pytesseract

echo.
echo [2/4] YOLOv8 model downloads automatically on first run.

echo.
echo [3/4] Vosk model - download manually:
echo   1. Go to: https://alphacephei.com/vosk/models
echo   2. Download: vosk-model-small-en-us-0.15  (approx 40MB)
echo   3. Extract it
echo   4. Rename the extracted folder to: vosk-model
echo   5. Place the vosk-model folder in the SAME folder as main.py
echo.

echo [4/4] Tesseract OCR (optional but recommended):
echo   1. Go to: https://github.com/UB-Mannheim/tesseract/wiki
echo   2. Download and install tesseract-ocr-w64-setup-5.x.x.exe
echo   3. Default install path: C:\Program Files\Tesseract-OCR\
echo.

echo ============================================
echo  Setup complete! Run:  python main.py
echo ============================================
pause
