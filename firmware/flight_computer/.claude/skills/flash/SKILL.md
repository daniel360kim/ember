---
name: flash
description: Build the flight computer firmware, optionally flash it to a connected Teensy 4.1, and open the serial monitor. Use when the user asks to build, flash, upload, or run the firmware, or to see live serial output.
---

# Build / flash / monitor

PlatformIO binary: `~/.platformio/penv/bin/pio` (not on PATH globally).

1. **Build only** (default — do this first, always):
   ```
   ~/.platformio/penv/bin/pio run
   ```
   Report compile errors/warnings; fix and rebuild before proposing upload.

2. **Flash to hardware** — only after a clean build, and only if a Teensy
   4.1 is actually connected. Confirm with the user before uploading if it
   isn't obvious they expect hardware to be flashed right now (physical
   device side-effect: it interrupts whatever the board is currently
   doing, and if pyro channels are wired live, an upload mid-flight-prep
   is not something to do casually):
   ```
   ~/.platformio/penv/bin/pio run -t upload
   ```

3. **Serial monitor** — run in the background/foreground per user need,
   115200 baud (matches `Serial.begin(115200)` in `src/main.cpp`):
   ```
   ~/.platformio/penv/bin/pio device monitor -b 115200
   ```
   This blocks until Ctrl-C; if launching for the user to watch, tell them
   how to exit rather than leaving it running silently.

4. **Unit tests** (`test/`):
   ```
   ~/.platformio/penv/bin/pio test
   ```
