# Changelog

All notable changes to **Aerial Detect** are documented in this file.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and semantic versioning.

## [0.1.0-rc.1] - 2026-12-14 (Test Candidate — Pending Windows HIL Validation)

### Added
- **Acoustic Detection & Uploaded Sound Profile Engine**:
  - Offline `.wav` sound profile upload, resampling to 16 kHz mono, signature extraction (32-band log-mel envelope + rotor harmonic comb profile + spectral stats), and local JSON persistence.
  - Real-time 2048-point FFT (32 ms hop) dual-tier harmonic comb detector (adaptive-floor arrival tier + non-adaptive hover tier so hovering drones are never absorbed into the noise floor).
  - RPM/Doppler shift-tolerant (±15%) log-frequency profile matching.
  - Audio environmental awareness: ambient noise dBFS, manual 3 s noise calibration, wind-rumble index, impulse/clipping gating, and environment health classification.
- **CPU-Only Visual Detection & Robust Multi-Target Tracking**:
  - Scene environment analyzer: luminance/day-night classification, clutter complexity, `cv2.phaseCorrelate` global camera-shake compensation, and user-editable normalized exclusion zones.
  - Stabilized frame-difference + morphological top-hat contrast detector with max-channel + MAD adaptive thresholding (works across daylight sky, overcast clouds, and dark night nav-lights).
  - Multi-target constant-velocity Kalman filter + speed-gated center-distance association + Normalized Cross-Correlation (NCC) template verification + blind-track ROI rescue + honest `TENTATIVE` / `CONFIRMED` / `COASTING` / `LOST` states + manual Click-to-Lock.
- **Sensor Fusion & Inter-System Operation**:
  - Multi-modal `CLEAR` / `ACOUSTIC_CUE` / `VISUAL_TRACK` / `FUSED_CONFIRMED` alert state machine with bird/clutter separation.
  - Rotating local NDJSON event log (`data/logs/events.ndjson`) and optional schema-v1.0 UDP JSON telemetry broadcaster (`127.0.0.1:9750`).
  - Bounded capture workers with stale-frame watchdogs and exponential-backoff fault recovery.
- **Offline Tactical Dashboard, CLI & CI/CD**:
  - Self-contained offline FastAPI + WebSocket + MJPEG monitoring UI (`http://127.0.0.1:8765`, zero CDN assets) with live spectrogram, profile uploader, exclusion-zone painter, click-to-lock box selector, and environment HUD.
  - Deterministic synthetic drone audio+video simulator and offline file replay mode.
  - Windows PyInstaller packaging script (`scripts/build_windows.py`) and GitHub Actions CI (`ubuntu-latest` + `windows-latest`).

### Known Limitations
- Windows live hardware validation (Gate E — microphone + webcam + real/played drone target) is **BLOCKED** in the Linux build environment; execute the HIL checklist in `docs/TESTING.md` before promoting to `v0.1.0`.
