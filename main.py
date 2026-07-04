"""
main.py — VisionAssist: Context-Aware AI Assistant for the Visually Impaired

Works on both Desktop (Windows/Linux) and Raspberry Pi 3B+/4.
Auto-detects platform and adjusts settings.

Desktop controls:
  Keyboard: D=describe  R=read  M=mute  H=help  Q=quit
  Voice:    "vision describe" / "vision read" / "vision mute" / "vision quit"

Raspberry Pi controls:
  GPIO buttons: pin 11=describe  pin 13=read  pin 15=mute  pin 29=quit(hold 3s)
  Voice:        "vision describe" / "vision read" / "vision mute" / "vision quit"
"""

import os
import sys
import time
import threading

# ── Platform-aware config ────────────────────────────────────────────────────
from config import (
    IS_PI, CAMERA_INDEX, YOLO_CONF, HEADLESS, REQUIRE_WAKE,
    ANNOUNCE_INTERVAL, CHANGE_COOLDOWN, KEY_COOLDOWN,
    VOSK_MODEL, WHISPER_MODEL, VOICE_ENGINE, VOICE_INPUT,
    GPIO_MUTE, GPIO_DESCRIBE,
    print_config,
)

# ── Lazy imports (some packages only exist on certain platforms) ──────────────
if not HEADLESS:
    import cv2

from vision import VisionSystem
from ocr import read_text_from_frame, get_ocr_status
from voice import (
    TTSEngine, VoiceSystem, VOICE_AVAILABLE,
    WHISPER_AVAILABLE, VOSK_AVAILABLE, play_chime,
)

# GPIO (Pi only)
GPIO_ACTIVE = False
if IS_PI:
    from gpio_buttons import GPIOButtons, GPIO_AVAILABLE
    GPIO_ACTIVE = GPIO_AVAILABLE
else:
    GPIO_AVAILABLE = False

# Keyboard (Desktop only)
KEYBOARD_AVAILABLE = False
if not IS_PI:
    try:
        import keyboard as kbd
        KEYBOARD_AVAILABLE = True
    except ImportError:
        print("[Main] 'keyboard' not installed. Global hotkeys disabled.",
              flush=True)


def handle_command(cmd, tts, vision, _quit):
    try:
        if cmd == "describe":
            play_chime("ack")
            vision.set_status("Describing...")
            sentence = vision.get_sentence()
            print(f"[CMD] Describe -> {sentence}", flush=True)
            tts.speak(sentence, force=True)
            vision.set_status("Ready")

        elif cmd == "ocr":
            play_chime("ack")
            vision.set_status("Reading text...")
            frame = vision.get_raw_frame()
            if frame is None:
                tts.speak("Camera not ready.", force=True)
                return
            tts.speak("Reading.", force=True)
            text = read_text_from_frame(frame)
            print(f"[CMD] OCR -> {text}", flush=True)
            play_chime("ok")
            tts.speak(text, force=True)
            vision.set_status("Ready")

        elif cmd in ("quiet", "mute_toggle"):
            play_chime("ack")
            if tts.is_muted():
                tts.unmute()
                vision.set_status("Ready")
                tts.speak("Unmuted. Now narrating.", force=True)
                print("[CMD] Unmuted.", flush=True)
            else:
                tts.mute()
                vision.set_status("MUTED")
                tts.speak("Muted.", force=True)
                print("[CMD] Muted.", flush=True)

        elif cmd == "loud":
            play_chime("ack")
            tts.unmute()
            vision.set_status("Ready")
            tts.speak("Unmuted. Now narrating.", force=True)
            print("[CMD] Unmuted.", flush=True)

        elif cmd == "help":
            play_chime("ack")
            if IS_PI:
                tts.speak("Press the describe button, read button, or mute button. "
                          "Or say vision describe, vision read, vision mute.",
                          force=True)
            else:
                tts.speak("Press D to describe. R to read text. "
                          "M to mute. Q to quit. "
                          "Or say vision describe, vision read, vision mute.",
                          force=True)

        elif cmd == "stop":
            tts.speak("Goodbye.", force=True)
            time.sleep(1)
            _quit.set()

    except Exception as e:
        print(f"[ERROR] {cmd}: {e}", flush=True)
        play_chime("err")


def main():
    print("=" * 55, flush=True)
    print("  VisionAssist — Standalone Build", flush=True)
    print("=" * 55, flush=True)
    print_config()
    print(f"  OCR:       {get_ocr_status()}", flush=True)
    print(f"  Input:     ", end="", flush=True)
    inputs = []
    if GPIO_ACTIVE:    inputs.append("GPIO buttons")
    if KEYBOARD_AVAILABLE: inputs.append("Keyboard hotkeys")
    if VOICE_AVAILABLE:    inputs.append(f"Voice ({VOICE_ENGINE})")
    print(", ".join(inputs) if inputs else "None!", flush=True)
    print("=" * 55, flush=True)

    tts = TTSEngine()
    vision = VisionSystem(camera_index=CAMERA_INDEX, confidence=YOLO_CONF,
                          headless=HEADLESS, draw_overlay=not HEADLESS)
    vision.start()
    _quit = threading.Event()
    tts.speak("Vision Assist starting.", force=True)

    # ── Voice (only if enabled — disabled on standalone Pi) ──────────────
    voice = None
    if VOICE_INPUT and VOICE_AVAILABLE:
        voice = VoiceSystem(
            model_path=VOSK_MODEL,
            command_callback=lambda cmd: handle_command(cmd, tts, vision, _quit),
            tts_engine=tts,
            require_wake_word=REQUIRE_WAKE,
            whisper_model=WHISPER_MODEL,
        )
        voice.start()
        tts.speak("Voice ready.", force=True)

    # ── GPIO buttons (Pi) ────────────────────────────────────────────────
    gpio = None
    if GPIO_ACTIVE:
        gpio = GPIOButtons(
            command_callback=lambda cmd: handle_command(cmd, tts, vision, _quit),
            pin_mute=GPIO_MUTE,
            pin_describe=GPIO_DESCRIBE,
        )
        if gpio.start():
            tts.speak("Buttons ready.", force=True)
        else:
            gpio = None

    # ── Keyboard hotkeys (Desktop only) ─────────────────────────────────
    last_key_time = [0.0]
    def on_hotkey(cmd_name):
        now = time.time()
        if now - last_key_time[0] < KEY_COOLDOWN:
            return
        last_key_time[0] = now
        handle_command(cmd_name, tts, vision, _quit)

    if KEYBOARD_AVAILABLE and not IS_PI:
        try:
            kbd.add_hotkey('d', lambda: on_hotkey("describe"), suppress=False)
            kbd.add_hotkey('r', lambda: on_hotkey("ocr"), suppress=False)
            kbd.add_hotkey('m', lambda: on_hotkey("mute_toggle"), suppress=False)
            kbd.add_hotkey('h', lambda: on_hotkey("help"), suppress=False)
            kbd.add_hotkey('q', lambda: _quit.set(), suppress=False)
            print("[Hotkeys] D=describe  R=read  M=mute  H=help  Q=quit",
                  flush=True)
        except Exception as e:
            print(f"[Hotkeys] Failed: {e}  (try running as admin)", flush=True)

    tts.speak("Vision Assist ready.", force=True)

    # ── Main loop ────────────────────────────────────────────────────────
    last_announce = time.time()
    last_change   = 0.0

    while not _quit.is_set():
        now = time.time()

        try:
            if vision.has_scene_changed() and (now - last_change > CHANGE_COOLDOWN):
                labels = vision.get_labels()
                if labels:
                    sentence = vision.get_sentence()
                    print(f"[Auto] Changed -> {sentence}", flush=True)
                    tts.speak(sentence)
                    last_announce = now
                    last_change = now

            elif now - last_announce > ANNOUNCE_INTERVAL:
                labels = vision.get_labels()
                if labels:
                    tts.speak(vision.get_sentence())
                last_announce = now
        except Exception as e:
            print(f"[ERROR] Auto: {e}", flush=True)

        if not HEADLESS:
            frame = vision.get_frame()
            if frame is not None:
                cv2.imshow("VisionAssist", frame)
            key = cv2.waitKey(80) & 0xFF
            if key == ord('q') or key == ord('Q'):
                _quit.set()
            elif now - last_key_time[0] > KEY_COOLDOWN:
                if key == ord('d') or key == ord('D'):
                    on_hotkey("describe")
                elif key == ord('r') or key == ord('R'):
                    on_hotkey("ocr")
                elif key == ord('m') or key == ord('M'):
                    on_hotkey("mute_toggle")
                elif key == ord('h') or key == ord('H'):
                    on_hotkey("help")
        else:
            time.sleep(0.1)

    # ── Shutdown ─────────────────────────────────────────────────────────
    print("\n[Main] Shutting down...", flush=True)
    if KEYBOARD_AVAILABLE:
        try:
            kbd.unhook_all()
        except Exception:
            pass
    vision.stop()
    if voice:
        voice.stop()
    if gpio:
        gpio.stop()
    tts.stop()
    if not HEADLESS:
        cv2.destroyAllWindows()
    print("[Main] Done.", flush=True)


if __name__ == "__main__":
    main()
