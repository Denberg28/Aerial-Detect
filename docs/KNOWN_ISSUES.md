# Aerial Detect — Known Issues & Limitations

## Current Limitations (v0.2.0-rc.1)

1. **Windows Live Hardware Validation (Gate E — BLOCKED in build environment)**:
   - Live Windows WASAPI/DirectShow/MSMF microphone and webcam capture, plus real-world outdoor acoustic range and camera-tracking performance, have **not** yet been validated on physical Windows hardware in this Linux CI/dev VM.
   - *Impact*: Release is capped at **Test Candidate (`v0.2.0-rc.1`)** until the operator completes the HIL checklist in [`docs/TESTING.md`](TESTING.md#3-windows-hardware-in-the-loop-hil-procedure-gate-e).

2. **Single-Channel Acoustic Input (No 3D Acoustic Direction-of-Arrival)**:
   - Standard PC/laptop microphones provide mono or non-calibrated stereo audio, so v0.1 reports **presence, profile identity, fundamental rotor frequency, SNR, and confidence**, not acoustic azimuth/elevation bearing.
   - *Mitigation*: Visual tracking supplies 2D normalized frame coordinates `(x, y)` and velocity vectors; multi-mic phased-array DOA is deferred to a future release.

3. **Sound Profile Format Support**:
   - Built-in offline sound profile ingestion supports uncompressed PCM/float `.wav` files (zero external `ffmpeg` dependency). `.mp3`/`.m4a`/`.ogg` files must be converted to `.wav` before upload.

4. **Classical CPU-Only Visual Detector Trade-Offs**:
   - Optimized for small moving aerial targets against sky, clouds, or low-clutter backgrounds on CPU without a GPU.
   - Heavy foreground clutter (dense moving foliage or heavy rain across the whole frame) can degrade automatic visual acquisition; operators should draw **Exclusion Zones** over persistent ground clutter or use **Click-to-Lock**.

5. **Unsigned Windows Portable Executable**:
   - The CI-built PyInstaller Windows bundle is unsigned; Windows SmartScreen may prompt on first run until signed with a code-signing certificate.
