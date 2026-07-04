"""
config.py — Auto-detect platform (PC vs Raspberry Pi) and set all constants.
"""

import platform
import os

# ── Detect platform ──────────────────────────────────────────────────────────
IS_PI = (
    platform.machine().startswith("arm") or
    platform.machine().startswith("aarch64") or
    os.path.exists("/proc/device-tree/model")
)

PI_MODEL = ""
if IS_PI:
    try:
        with open("/proc/device-tree/model") as f:
            PI_MODEL = f.read().strip()
    except Exception:
        PI_MODEL = "Unknown Pi"

# ── Vision ───────────────────────────────────────────────────────────────────
if IS_PI:
    CAMERA_INDEX     = 0
    DETECT_WIDTH     = 320          # low res on Pi to save RAM + CPU
    DETECT_HEIGHT    = 240
    DISPLAY_WIDTH    = 320
    DISPLAY_HEIGHT   = 240
    SKIP_FRAMES      = 2
    MODEL_NAME       = "yolov8n.onnx"
    IMGSZ            = 320
    IOU_THRESHOLD    = 0.45
    YOLO_CONF        = 0.35
    HEADLESS         = True
    FOCAL_PX_AT_640  = 700
    CAM_FPS          = 15
    USE_PICAMERA     = False        # USB camera — use OpenCV (set True for CSI)
else:
    CAMERA_INDEX     = 0
    DETECT_WIDTH     = 640
    DETECT_HEIGHT    = 480
    DISPLAY_WIDTH    = 960
    DISPLAY_HEIGHT   = 720
    SKIP_FRAMES      = 2
    MODEL_NAME       = "yolov8n.pt"
    IMGSZ            = 480
    IOU_THRESHOLD    = 0.45
    YOLO_CONF        = 0.35
    HEADLESS         = False
    FOCAL_PX_AT_640  = 700
    CAM_FPS          = 30
    USE_PICAMERA     = False

# ── Voice ────────────────────────────────────────────────────────────────────
if IS_PI:
    VOICE_INPUT      = False         # no microphone on Pi standalone
    VOICE_ENGINE     = "vosk"
    WHISPER_MODEL    = "tiny.en"
    VOSK_MODEL       = "./vosk-model"
    REQUIRE_WAKE     = True
    PIPER_MODEL      = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                     "piper-voice", "en_US-amy-medium.onnx")
else:
    VOICE_INPUT      = True          # mic enabled on desktop
    VOICE_ENGINE     = "whisper"
    WHISPER_MODEL    = "base.en"
    VOSK_MODEL       = "./vosk-model"
    REQUIRE_WAKE     = True
    PIPER_MODEL      = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                     "piper-voice", "en_US-amy-medium.onnx")

# ── Timing ───────────────────────────────────────────────────────────────────
if IS_PI:
    ANNOUNCE_INTERVAL = 6
    CHANGE_COOLDOWN   = 3
    KEY_COOLDOWN      = 1.0
else:
    ANNOUNCE_INTERVAL = 15
    CHANGE_COOLDOWN   = 6
    KEY_COOLDOWN      = 0.5

# ── GPIO (Pi only) ───────────────────────────────────────────────────────────
GPIO_MUTE     = 2       # physical pin 3
GPIO_DESCRIBE = 3       # physical pin 5

# ── Print config ─────────────────────────────────────────────────────────────
def print_config():
    if IS_PI:
        print(f"  Platform:  Raspberry Pi ({PI_MODEL})")
        print(f"  RAM:       ~1GB (optimized)")
    else:
        print(f"  Platform:  Desktop ({platform.system()} {platform.machine()})")
    print(f"  Vision:    {MODEL_NAME} @ {DETECT_WIDTH}x{DETECT_HEIGHT}, "
          f"skip={SKIP_FRAMES}, imgsz={IMGSZ}")
    print(f"  Voice:     {VOICE_ENGINE} {'(' + WHISPER_MODEL + ')' if VOICE_ENGINE == 'whisper' else ''}")
    print(f"  Headless:  {HEADLESS}")
    print(f"  Announce:  every {ANNOUNCE_INTERVAL}s, cooldown {CHANGE_COOLDOWN}s")
