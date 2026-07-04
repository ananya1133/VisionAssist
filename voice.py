"""
voice.py — faster-whisper STT + Piper neural TTS + audio chimes
Falls back: Whisper→Vosk for STT, Piper→pyttsx3 for TTS.
"""

import threading
import queue
import json
import time
import sys
import os
import numpy as np

# STT primary: faster-whisper
try:
    from faster_whisper import WhisperModel
    WHISPER_AVAILABLE = True
except ImportError:
    WHISPER_AVAILABLE = False

# STT fallback: vosk
try:
    import vosk
    VOSK_AVAILABLE = True
except ImportError:
    VOSK_AVAILABLE = False

# TTS primary: piper (neural, smooth)
try:
    from piper import PiperVoice
    PIPER_AVAILABLE = True
except ImportError:
    PIPER_AVAILABLE = False

# TTS fallback: pyttsx3 (SAPI)
try:
    import pyttsx3
    PYTTSX3_AVAILABLE = True
except ImportError:
    PYTTSX3_AVAILABLE = False

try:
    import sounddevice as sd
    AUDIO_AVAILABLE = True
except ImportError:
    AUDIO_AVAILABLE = False
    print("[Voice] sounddevice not installed. Voice input disabled.")

from config import PIPER_MODEL as PIPER_MODEL_PATH

# Public availability flag used by main.py
VOICE_AVAILABLE = AUDIO_AVAILABLE and (WHISPER_AVAILABLE or VOSK_AVAILABLE)


def play_chime(kind: str = "ack"):
    try:
        if sys.platform == "win32":
            import winsound
            if kind == "ack":
                winsound.Beep(880, 80)
            elif kind == "ok":
                winsound.Beep(660, 100)
                winsound.Beep(880, 100)
            elif kind == "err":
                winsound.Beep(330, 200)
        else:
            print("\a", end="", flush=True)
    except Exception:
        pass


class TTSEngine:
    """Threaded TTS. Uses Piper (neural, smooth) if available, else pyttsx3."""

    def __init__(self, voice_name_pref: str = "Zira",
                 piper_model_path: str = PIPER_MODEL_PATH):
        self._queue      = queue.Queue()
        self._running    = True
        self._muted      = False
        self._speaking   = False
        self._voice_pref = voice_name_pref
        self._piper_path = piper_model_path
        self._piper      = None
        self._backend    = None
        self._thread     = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    @property
    def is_speaking(self) -> bool:
        return self._speaking

    def speak(self, text: str, force: bool = False):
        if self._muted and not force:
            print(f"[TTS] (muted) {text}", flush=True)
            return
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        self._queue.put(text)

    def mute(self):    self._muted = True
    def unmute(self):  self._muted = False
    def is_muted(self) -> bool: return self._muted

    def _init_piper(self):
        if not PIPER_AVAILABLE:
            return False
        if not os.path.exists(self._piper_path):
            print(f"[TTS] Piper model not found at {self._piper_path}",
                  flush=True)
            return False
        try:
            print("[TTS] Loading Piper neural voice...", flush=True)
            t0 = time.time()
            self._piper = PiperVoice.load(self._piper_path)
            print(f"[TTS] Piper loaded in {time.time()-t0:.1f}s.", flush=True)
            return True
        except Exception as e:
            print(f"[TTS] Piper load failed: {e}", flush=True)
            return False

    def _speak_piper(self, text: str):
        chunks = []
        for chunk in self._piper.synthesize(text):
            chunks.append(np.frombuffer(chunk.audio_int16_bytes, dtype=np.int16))
        if not chunks:
            return
        if not self._queue.empty():
            print(f"[TTS] Skipping stale: {text}", flush=True)
            return
        audio = np.concatenate(chunks)
        sd.play(audio, self._piper.config.sample_rate)
        sd.wait()

    def _speak_pyttsx3(self, text: str):
        engine = pyttsx3.init()
        engine.setProperty("rate", 170)
        engine.setProperty("volume", 1.0)
        try:
            voices = engine.getProperty("voices")
            for v in voices:
                if self._voice_pref.lower() in (v.name or "").lower():
                    engine.setProperty("voice", v.id)
                    break
        except Exception:
            pass
        engine.say(text)
        engine.runAndWait()
        try:
            engine.stop()
            del engine
        except Exception:
            pass

    def _run(self):
        # Try Piper first
        if self._init_piper():
            self._backend = "piper"
        elif PYTTSX3_AVAILABLE:
            self._backend = "pyttsx3"
        else:
            print("[TTS] No TTS backend available!", flush=True)
            return
        print(f"[TTS] Engine ready (backend: {self._backend}).", flush=True)

        while self._running:
            try:
                text = self._queue.get(timeout=1.0)
            except queue.Empty:
                continue
            if text is None:
                break
            try:
                self._speaking = True
                print(f"[TTS] Speaking: {text}", flush=True)
                if self._backend == "piper":
                    self._speak_piper(text)
                else:
                    self._speak_pyttsx3(text)
                self._speaking = False
            except Exception as e:
                self._speaking = False
                print(f"[TTS] ERROR: {e}", flush=True)
        print("[TTS] Stopped.", flush=True)

    def stop(self):
        self._running = False
        self._queue.put(None)


# ── Fuzzy matching helpers ───────────────────────────────────────────────────

def _sim(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    a, b = a.lower(), b.lower()
    if a == b:
        return 1.0
    if a in b or b in a:
        return 0.85
    def bigrams(s):
        return set(s[i:i+2] for i in range(len(s)-1))
    ba, bb = bigrams(a), bigrams(b)
    if not ba or not bb:
        return 0.0
    return 2.0 * len(ba & bb) / (len(ba) + len(bb))


WAKE_WORDS = {
    "vision", "visions", "version", "versions", "fishing", "fission",
    "mission", "visual", "visit", "prison", "listen", "wishing",
    "dishing", "vishnu", "virgin", "pigeon", "physician", "position",
    "edition", "addition", "condition", "permission", "submission",
    "decision", "revision", "television", "division",
    "hey vision", "assistant", "hey assistant",
}

COMMAND_GROUPS = [
    (["describe", "the scribe", "this tribe", "the sky", "disc ride",
      "what is around", "what's around", "look around", "look",
      "what do you see", "tell me", "scene"], "describe"),
    (["read text", "read this", "read", "reading", "reed", "red",
      "what does it say", "text"], "ocr"),
    (["mute", "muted", "moot", "mew", "mutes", "mewing", "mu",
      "stop talking", "be quiet", "quiet", "shut up", "silence",
      "hush"], "quiet"),
    (["unmute", "on mute", "un mute", "start talking", "talk",
      "speak", "resume", "loud"], "loud"),
    (["stop", "exit", "quit", "shutdown", "close", "shut down",
      "goodbye", "bye"], "stop"),
    (["help", "what can you do", "commands", "options"], "help"),
]

COMMANDS_EXACT = {}
for phrases, cmd in COMMAND_GROUPS:
    for phrase in phrases:
        COMMANDS_EXACT[phrase] = cmd


def _find_wake_word(text: str):
    text = text.lower().strip()
    for w in sorted(WAKE_WORDS, key=len, reverse=True):
        if w in text:
            remaining = text.replace(w, "", 1).strip()
            return True, remaining
    words = text.split()
    for i, word in enumerate(words):
        for w in WAKE_WORDS:
            if _sim(word, w) >= 0.65:
                remaining = " ".join(words[:i] + words[i+1:]).strip()
                return True, remaining
    return False, text


def _find_command(text: str):
    text = text.lower().strip()
    for phrase in sorted(COMMANDS_EXACT.keys(), key=len, reverse=True):
        if phrase in text:
            return COMMANDS_EXACT[phrase]
    words = text.split()
    best_cmd = None
    best_score = 0.0
    for phrases, cmd in COMMAND_GROUPS:
        for phrase in phrases:
            for word in words:
                score = _sim(word, phrase)
                if score > best_score and score >= 0.6:
                    best_score = score
                    best_cmd = cmd
            score = _sim(text, phrase)
            if score > best_score and score >= 0.55:
                best_score = score
                best_cmd = cmd
    return best_cmd


def _match_command(text: str, require_wake: bool = True):
    text = text.lower().strip()
    if not text:
        return None
    if require_wake:
        found, remaining = _find_wake_word(text)
        if not found:
            return None
        if not remaining:
            return "describe"
        cmd = _find_command(remaining)
        if cmd:
            return cmd
        cmd = _find_command(text)
        return cmd
    else:
        return _find_command(text)


# ── Voice System ─────────────────────────────────────────────────────────────

class VoiceSystem:
    """
    Speech recognition with faster-whisper (primary) or Vosk (fallback).

    Audio is captured in chunks via sounddevice. A simple voice activity
    detector (RMS energy threshold) buffers speech until silence, then
    transcribes the chunk and matches against commands.
    """

    SAMPLE_RATE     = 16000
    CHUNK_DURATION  = 0.05       # 50ms chunks (was 100ms — twice as responsive)
    SILENCE_RMS     = 0.003      # below this = silence
    MIN_SPEECH_SEC  = 0.2        # min duration before considering a phrase
    MAX_SPEECH_SEC  = 4.0        # cut off after this
    SILENCE_TAIL    = 0.35       # silence to end phrase (was 0.8s — much snappier)
    DEBUG_LEVELS    = False      # off for speed

    def __init__(self, model_path: str, command_callback,
                 tts_engine=None, sample_rate: int = 16000,
                 require_wake_word: bool = True,
                 whisper_model: str = "tiny.en"):
        self.model_path        = model_path
        self.command_callback  = command_callback
        self.tts               = tts_engine
        self.sample_rate       = sample_rate
        self.require_wake_word = require_wake_word
        self.whisper_model     = whisper_model
        self._running          = False
        self._thread           = None
        self._engine_name      = None
        self._whisper          = None    # pre-loaded model

    def start(self):
        if not AUDIO_AVAILABLE:
            print("[Voice] sounddevice missing — voice disabled.", flush=True)
            return
        if not (WHISPER_AVAILABLE or VOSK_AVAILABLE):
            print("[Voice] Neither faster-whisper nor vosk installed.", flush=True)
            return
        # Pre-load whisper SYNCHRONOUSLY so listening starts only when ready
        if WHISPER_AVAILABLE:
            print(f"[Voice] Loading Whisper '{self.whisper_model}' "
                  "(first run downloads ~75MB)...", flush=True)
            t0 = time.time()
            try:
                self._whisper = WhisperModel(self.whisper_model,
                                             device="cpu",
                                             compute_type="int8")
                print(f"[Voice] Whisper ready in {time.time()-t0:.1f}s.",
                      flush=True)
            except Exception as e:
                print(f"[Voice] Whisper load failed: {e}", flush=True)
                self._whisper = None
        self._running = True
        self._thread  = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False

    # ── Main loop dispatcher ─────────────────────────────────────────────
    def _loop(self):
        if WHISPER_AVAILABLE and self._whisper is not None:
            self._engine_name = "faster-whisper"
            try:
                self._loop_whisper(self._whisper)
                return
            except Exception as e:
                print(f"[Voice] Whisper failed: {e}", flush=True)
                if not VOSK_AVAILABLE:
                    return
        if VOSK_AVAILABLE:
            self._engine_name = "vosk"
            try:
                self._loop_vosk()
            except Exception as e:
                print(f"[Voice] Vosk failed: {e}", flush=True)

    # ── faster-whisper streaming loop ────────────────────────────────────
    def _loop_whisper(self, model):
        wake_msg = " (wake: 'vision')" if self.require_wake_word else ""
        print(f"[Voice] >>> LISTENING NOW{wake_msg}. Speak clearly.",
              flush=True)

        chunk_samples = int(self.SAMPLE_RATE * self.CHUNK_DURATION)
        max_samples   = int(self.SAMPLE_RATE * self.MAX_SPEECH_SEC)
        tail_chunks   = int(self.SILENCE_TAIL / self.CHUNK_DURATION)
        min_samples   = int(self.SAMPLE_RATE * self.MIN_SPEECH_SEC)

        buffer        = []
        silence_count = 0
        in_speech     = False

        with sd.InputStream(samplerate=self.SAMPLE_RATE, channels=1,
                            dtype="float32", blocksize=chunk_samples) as stream:
            while self._running:
                # Skip while TTS speaks
                if self.tts and self.tts.is_speaking:
                    # Drain stream so we don't lag
                    stream.read(chunk_samples)
                    buffer.clear()
                    silence_count = 0
                    in_speech = False
                    continue

                data, _ = stream.read(chunk_samples)
                audio = data[:, 0]
                rms = float(np.sqrt(np.mean(audio ** 2)))

                if rms >= self.SILENCE_RMS:
                    in_speech = True
                    buffer.append(audio)
                    silence_count = 0
                elif in_speech:
                    buffer.append(audio)
                    silence_count += 1

                buf_samples = sum(len(b) for b in buffer)

                # End of phrase: enough silence OR too long
                end_of_phrase = (
                    in_speech and (
                        silence_count >= tail_chunks or buf_samples >= max_samples
                    )
                )

                if end_of_phrase:
                    if buf_samples >= min_samples:
                        full = np.concatenate(buffer).astype(np.float32)
                        # Transcribe in background thread so capture continues
                        threading.Thread(
                            target=self._transcribe_and_dispatch,
                            args=(model, full),
                            daemon=True,
                        ).start()
                    buffer.clear()
                    silence_count = 0
                    in_speech = False

        print("[Voice] Stopped.", flush=True)

    def _transcribe_and_dispatch(self, model, audio: np.ndarray):
        try:
            segments, _ = model.transcribe(
                audio,
                language="en",
                beam_size=1,
                best_of=1,
                temperature=0.0,
                vad_filter=False,
                without_timestamps=True,
                condition_on_previous_text=False,
            )
            text = " ".join(s.text for s in segments).strip()
        except Exception as e:
            print(f"[Voice] Transcribe error: {e}", flush=True)
            return

        if not text:
            return
        print(f"[Voice] Heard: '{text}'", flush=True)
        cmd = _match_command(text, self.require_wake_word)
        if cmd:
            print(f"[Voice] >> '{text}' -> {cmd}", flush=True)
            play_chime("ack")
            self.command_callback(cmd)
        else:
            print(f"[Voice] (no match) '{text}'", flush=True)

    # ── Vosk fallback loop ───────────────────────────────────────────────
    def _loop_vosk(self):
        if not os.path.isdir(self.model_path):
            print(f"[Voice] Vosk model not found at {self.model_path}", flush=True)
            return
        print("[Voice] Using Vosk fallback...", flush=True)
        model      = vosk.Model(self.model_path)
        recognizer = vosk.KaldiRecognizer(model, self.sample_rate)
        with sd.RawInputStream(samplerate=self.sample_rate, blocksize=8000,
                               dtype="int16", channels=1) as stream:
            while self._running:
                data, _ = stream.read(4000)
                if self.tts and self.tts.is_speaking:
                    continue
                if recognizer.AcceptWaveform(bytes(data)):
                    result = json.loads(recognizer.Result())
                    text   = result.get("text", "")
                    if text:
                        print(f"[Voice] Heard: '{text}'", flush=True)
                        cmd = _match_command(text, self.require_wake_word)
                        if cmd:
                            print(f"[Voice] >> '{text}' -> {cmd}", flush=True)
                            play_chime("ack")
                            self.command_callback(cmd)
                        else:
                            print(f"[Voice] (no match) '{text}'", flush=True)
        print("[Voice] Stopped.", flush=True)
