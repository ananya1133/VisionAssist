"""
gpio_buttons.py — Two physical buttons for Raspberry Pi.
  GPIO 2 (pin 3) — Mute/Unmute toggle
  GPIO 3 (pin 5) — Describe (instant speak)

Wiring: Connect each button between GPIO pin and GND (pin 6 or 9).
GPIO 2 & 3 have hardware pull-ups — no resistors needed.
"""

import time

try:
    import RPi.GPIO as GPIO
    GPIO_AVAILABLE = True
except ImportError:
    GPIO_AVAILABLE = False


class GPIOButtons:
    def __init__(self, command_callback, pin_mute=2, pin_describe=3, debounce_ms=300):
        self.callback     = command_callback
        self.pin_mute     = pin_mute
        self.pin_describe = pin_describe
        self.debounce_ms  = debounce_ms
        self._last_press  = {}
        self._running     = False

    def start(self):
        if not GPIO_AVAILABLE:
            print("[GPIO] RPi.GPIO not available. Buttons disabled.", flush=True)
            return False

        GPIO.setmode(GPIO.BCM)
        GPIO.setwarnings(False)

        for pin in [self.pin_mute, self.pin_describe]:
            GPIO.setup(pin, GPIO.IN, pull_up_down=GPIO.PUD_UP)

        try:
            GPIO.add_event_detect(
                self.pin_mute, GPIO.FALLING,
                callback=lambda ch: self._on_press(ch, "mute_toggle"),
                bouncetime=self.debounce_ms,
            )
            GPIO.add_event_detect(
                self.pin_describe, GPIO.FALLING,
                callback=lambda ch: self._on_press(ch, "describe"),
                bouncetime=self.debounce_ms,
            )
        except RuntimeError as e:
            print(f"[GPIO] Edge detection failed: {e}", flush=True)
            print("[GPIO] Try running with sudo.", flush=True)
            GPIO.cleanup()
            return False

        self._running = True
        print(f"[GPIO] Buttons ready:", flush=True)
        print(f"  GPIO {self.pin_mute} (pin 3) = Mute/Unmute", flush=True)
        print(f"  GPIO {self.pin_describe} (pin 5) = Describe", flush=True)
        return True

    def stop(self):
        self._running = False
        if GPIO_AVAILABLE:
            try:
                GPIO.cleanup()
            except Exception:
                pass

    def _on_press(self, channel, cmd):
        now = time.time()
        last = self._last_press.get(channel, 0)
        if now - last < self.debounce_ms / 1000.0:
            return
        self._last_press[channel] = now
        print(f"[GPIO] Button: GPIO {channel} -> {cmd}", flush=True)
        try:
            self.callback(cmd)
        except Exception as e:
            print(f"[GPIO] Callback error: {e}", flush=True)
