# Changelog

All notable changes to **Aerial Detect** are documented in this file.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and semantic versioning.

## [0.2.0-rc.1] - 2026-12-24 (Test Candidate — Pending Windows HIL Validation)

### Added
- **Cepstral Pitch Corroboration & Doppler Trend (`acoustic/dsp.py`, `acoustic/detector.py`)**:
  - Real-cepstrum periodicity verification across rotor quefrencies corroborating harmonic combs.
  - Rolling $f_0$ linear-regression Doppler slope estimator reporting `APPROACHING`, `HOVERING`, or `RECEDING`.
  - Adaptive **50/60 Hz & 100/120 Hz AC mains-hum jitter guard** rejecting zero-jitter power-grid/transformer hum.
- **Negative ("Ignore") Uploaded Sound Profiles (`acoustic/profiles.py`, UI & CLI)**:
  - Upload `.wav` nuisance clips (`profile_role: "ignore"`, `--role ignore`) to suppress recurring local site noise (HVAC, generators, ceiling fans) offline without degrading target drone recall.
- **Automatic Horizon / Sky-Region Prior (`visual/environment.py`, `visual/detector.py`)**:
  - Fast vertical luminance transition horizon estimation that down-weights below-horizon ground clutter while preserving full open-sky sensitivity.
- **Lucas-Kanade Optical-Flow Assist & Kinematic Bird-vs-Drone Classifier (`visual/tracker.py`, `fusion.py`)**:
  - Sparse LK optical flow micro-tracking assist for slow/hovering targets.
  - Trajectory smoothness, turning-angle jitter, and aspect-ratio stability classifier (`DRONE_LIKE`, `HOVERING`, `ERRATIC_BIO`) with fusion weighting that deprioritizes erratic bird-like visual tracks.
- **Cursor-on-Target (CoT / ATAK) XML UDP Export & Bounded Incident Snapshots (`telemetry.py`, `web/app.py`)**:
  - Optional CoT v2.0 XML (`type="a-u-A-M-H-Q"`) UDP broadcaster (`--cot-enabled --cot-port 4242`).
  - Automatic rate-limited, ring-bounded annotated JPEG + JSON incident evidence snapshots in `data/incidents/` exposed at `GET /api/incidents`.
  - Telemetry schema upgraded additively from `1.0` to `1.1` (backward-compatible).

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
