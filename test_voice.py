"""
test_voice.py — Standalone microphone + Whisper test.
"""
import sounddevice as sd
import numpy as np
from faster_whisper import WhisperModel

SAMPLE_RATE = 16000
DURATION = 5

print("Loading Whisper tiny.en...")
model = WhisperModel("tiny.en", device="cpu", compute_type="int8")
print("Loaded.\n")

print(f"Recording {DURATION}s. Say 'vision describe' clearly NOW...")
audio = sd.rec(int(SAMPLE_RATE * DURATION), samplerate=SAMPLE_RATE,
               channels=1, dtype="float32", blocking=True)
print("Recording done.\n")

flat = audio[:, 0].astype(np.float32)
peak = float(np.max(np.abs(flat)))
rms = float(np.sqrt(np.mean(flat ** 2)))
print(f"Peak amplitude: {peak:.4f}")
print(f"Mean RMS:       {rms:.4f}")

if peak < 0.01:
    print("\n!!! Mic NOT picking up sound !!!")
else:
    print("\nTranscribing with Whisper...")
    segments, info = model.transcribe(flat, language="en", beam_size=1,
                                       without_timestamps=True)
    text = " ".join(s.text for s in segments).strip()
    print(f"\n>>> Whisper heard: '{text}'")
    print(f"    Lang: {info.language} (prob: {info.language_probability:.2f})")
