# Aerial Detect — Architecture & Specification

## 1. Executive Summary & Design Inspiration

**Aerial Detect** is a local-offline, CPU-only Windows drone detection and monitoring application built for standard PCs and laptops (zero GPU, zero cloud, zero license fees).

Its architecture synthesizes proven techniques from three references:
1. **Reddit C-UAS / Acoustic Community (notably [VolAnti](https://github.com/agamrossen/VolAnti) on `r/robotics` & `r/esp32`, Sept 2026)**:
   - Fiber-optic and autonomous drones emit no RF link; passive acoustic monitoring of rotor **harmonic combs** ($f_0 \in [70, 500]\text{ Hz}$ plus evenly spaced harmonics) detects drones regardless of radio link.
   - A 2048-point FFT at 16 kHz (7.8125 Hz bins, 32 ms hop) with **parallel dual-tier detection** (an adaptive-noise-floor transient tier + a non-adaptive sustained/hover tier) solves the classic bug where a hovering drone gets absorbed into an adaptive background floor.
   - Aerial Detect extends this with **User-Uploaded Sound Profile Matching** (`.wav` uploads converted to compact offline JSON acoustic signatures with log-frequency Doppler/RPM shift tolerance of ±15%) and **environmental wind/impulse awareness**.
2. **[Womprat](https://github.com/punklabs-ai/womprat) (Apache 2.0, CPU-only classical CV tracker)**:
   - Top-hat morphological contrast + max-channel / MAD adaptive thresholding detects small distant aerial targets (daytime sky, overcast clouds, and dark night nav-lights) without a GPU.
   - Center-distance Kalman association with speed-adaptive gating and **blind-track local ROI rescue** maintains locks on small targets where IoU fails.
3. **[Sky Tracker](https://sky-tracker.deneb-systems.com/) (Deneb Systems)**:
   - Fast CPU correlation-template tracking with **honest `COASTING` / `LOST` reporting** (never silently drifting onto empty clouds), click-to-lock manual target selection, and identity-preserving multi-target coasting when tracks cross.

---

## 2. Scope, MVP Essentials, and Non-Goals

### MVP Essentials
- **Local Offline Windows Application**: Runs completely offline on Windows 10/11 x64 PC/laptop via Python 3.11+ or portable PyInstaller bundle.
- **Uploaded Sound Profile Library**: Upload `.wav` drone recordings, auto-extract normalized spectral + harmonic signatures, store locally as JSON, enable/disable/delete profiles, and match live or replayed audio in real time.
- **Enhanced Environmental Awareness**:
  - *Audio*: Ambient noise floor dBFS, manual 3-second noise calibration, wind-rumble index (20–100 Hz vs. rotor band), impulse/clipping gate, and environment health state (`QUIET`, `MODERATE`, `NOISY`, `WINDY_DEGRADED`).
  - *Visual*: Scene luminance/day-night classification, background clutter complexity, **global camera shake compensation** (`cv2.phaseCorrelate` shift registration before frame differencing), and user-editable **exclusion zones** (ignore swaying trees, fans, roads).
- **Live Visual Detection & Robust Tracking**:
  - Auto-detection (stabilized motion + morphological top-hat contrast) AND interactive **Click-to-Lock** ROI selection.
  - Multi-target constant-velocity Kalman filter + Normalized Cross-Correlation (NCC) template verification + blind-track ROI rescue + honest `TENTATIVE` -> `CONFIRMED` -> `COASTING` -> `LOST` lifecycle.
- **Acoustic + Visual Sensor Fusion**:
  - Combines acoustic cues with visual tracks (`CLEAR` -> `ACOUSTIC_CUE` -> `VISUAL_TRACK` -> `FUSED_CONFIRMED`) to boost early warning and reject birds (visual without rotor comb) and ground machinery (noise without sky track).
- **Inter-System Operation**:
  - Local rotating NDJSON event/track log (`data/logs/`).
  - Optional UDP JSON telemetry output (`127.0.0.1:9750` by default, schema-versioned) for downstream tools (e.g., local monitors, TAK bridges, logging scripts).
  - Loopback-bound local REST + WebSocket tactical dashboard (`http://127.0.0.1:8765`).
- **Offline Simulation / Replay Mode**: Built-in deterministic synthetic drone audio+video simulator and `.wav`/`.mp4` file replay so operators can validate configuration and tests without live hardware.

### Explicit Non-Goals
- No RF spectrum scanning / SDR demodulation in v0.1.
- No active countermeasures (no jamming, spoofing, turret actuation, or interception).
- No cloud APIs, external telemetry, or mandatory GPU / deep-learning runtime.
- No multi-microphone phased-array 3D beamforming in v0.1 (single standard PC/laptop mic or summed mono input first; optional multi-channel extension later).

---

## 3. System Architecture & Module Boundaries

Directional dependencies (strictly acyclic):

```
config.py, models.py
   │
   ├── acoustic/
   │     ├── profiles.py     (WAV ingestion, feature extraction, JSON store)
   │     └── detector.py     (FFT, wind/noise env, dual-tier comb + profile matcher)
   │
   ├── visual/
   │     ├── environment.py  (luminance, clutter, camera shake stabilization, exclusion masks)
   │     ├── detector.py     (top-hat + stabilized motion blob detector)
   │     └── tracker.py      (Kalman + distance assoc + NCC template verify + ROI rescue + lock)
   │
   ├── fusion.py             (multi-modal alert state machine + threat scoring)
   ├── telemetry.py          (NDJSON rotating logger + optional UDP JSON publisher)
   ├── simulation.py         (deterministic synthetic drone audio/video generator)
   ├── capture.py            (bounded audio/video workers, reconnect backoff, watchdogs)
   ├── engine.py             (central MonitoringEngine orchestrating state & snapshots)
   ├── web/
   │     ├── app.py          (FastAPI REST + WebSocket + MJPEG server, loopback-only default)
   │     └── static/         (100% offline HTML/CSS/JS tactical dashboard)
   └── cli.py                (Windows/cross-platform CLI launcher & profile/replay commands)
```

### State Ownership
- [`MonitoringEngine`](../src/aerial_detect/engine.py) is the single owner of live pipeline state, latest telemetry snapshot, active exclusion zones, and start/stop/source lifecycle.
- DSP (`AcousticDetector`), CV (`VisualEnvironmentAnalyzer`, `VisualDetector`, `MultiTargetTracker`), and `FusionEngine` are pure stateful processors with **no threads, no sockets, and no filesystem side effects** — making them 100% deterministic and unit-testable.
- `AudioCaptureWorker` and `VideoCaptureWorker` own hardware handles and push frames into bounded (`maxsize=2`, drop-oldest) slots so slow CPUs never stall or leak memory.

---

## 4. User Flows

1. **First Launch (Windows PC/Laptop)**:
   - Run `aerial-detect` (or `AerialDetect.exe`).
   - App loads `config.json` (or authoritative defaults), loads saved sound profiles from `data/profiles/`, starts local server on `http://127.0.0.1:8765`, and opens the offline Tactical Console.
   - If no camera or microphone is connected (or in simulation mode), app starts cleanly in `DEGRADED` or `SIMULATION` mode rather than crashing.
2. **Upload Drone Sound Profile**:
   - Operator drags/uploads a `.wav` file (1–60 s, PCM 8/16/24/32-bit or float32) with a profile name and drone class tag.
   - Backend validates file size (<= 25 MB) and audio headers, resamples to 16 kHz mono, extracts spectral envelope + harmonic comb signature, persists `data/profiles/<id>.json`, and hot-reloads the acoustic matcher immediately.
3. **Environment Calibration & Exclusion Zones**:
   - Operator clicks **Calibrate Noise (3s)** to snapshot baseline ambient noise floor.
   - Operator draws rectangular exclusion zones on the live video canvas (e.g., over swaying trees or roadways); detections inside masked regions are suppressed.
4. **Live Detection, Click-to-Lock & Monitoring**:
   - Acoustic engine monitors live mic (or audio file/sim) every 32 ms, updating live spectrum bar, SNR, wind index, and best profile match score.
   - Visual engine processes frames with camera-shake stabilization, runs detection + Kalman/NCC tracking, and streams annotated MJPEG + JSON WebSocket telemetry.
   - Operator can click-and-drag on the video feed to manually **Lock Target** (`POST /api/lock`), or click **Clear Lock**.
5. **Inter-System Consumption**:
   - External tools read `data/logs/events.ndjson` or listen on UDP `127.0.0.1:9750` for JSON telemetry packets (`schema_version: "1.0"`).

---

## 5. Interfaces & Telemetry Schema

### Local HTTP / WebSocket API (`127.0.0.1:8765`)
| Endpoint | Method | Purpose |
| --- | --- | --- |
| `/` | GET | Offline Tactical Console UI |
| `/api/status` | GET | Health, sensor states, watchdogs, active config, version |
| `/api/telemetry` | GET | Latest fused snapshot (acoustic, visual tracks, env health) |
| `/ws/telemetry` | WS | Real-time JSON telemetry stream (~10–20 Hz) |
| `/api/video/stream` | GET | Annotated MJPEG video stream with track boxes, trails, exclusion zones |
| `/api/profiles` | GET / POST | List profiles / upload `.wav` to create sound profile |
| `/api/profiles/{id}` | PATCH / DELETE | Enable/disable profile / delete profile |
| `/api/calibrate/noise` | POST | Trigger ambient noise floor calibration |
| `/api/exclusion-zones` | GET / PUT | Get or update normalized `[x, y, w, h]` visual exclusion zones |
| `/api/lock` | POST / DELETE | Manual click-to-lock ROI `(x, y, w, h)` / clear manual lock |
| `/api/source` | POST | Switch between `simulation`, `live` (camera+mic), or `replay` (video/audio files) |
| `/api/events` | GET | Recent alert/event history |

### Inter-System UDP JSON Packet (`schema_version: "1.0"`)
```json
{
  "schema_version": "1.0",
  "seq": 142,
  "timestamp_utc": "2026-12-14T22:30:00.123Z",
  "monotonic_s": 42.15,
  "alert_level": "FUSED_CONFIRMED",
  "threat_score": 0.89,
  "sensor_health": {"audio": "OK", "video": "OK"},
  "environment": {
    "audio_status": "MODERATE",
    "ambient_dbfs": -48.2,
    "wind_index": 0.14,
    "scene_lighting": "DAYLIGHT",
    "camera_shake_px": 0.4,
    "clutter_index": 0.22
  },
  "acoustic": {
    "detected": true,
    "score": 0.84,
    "matched_profile": "fpv-5in-quad",
    "fundamental_hz": 187.5,
    "tier": "PROFILE+COMB"
  },
  "tracks": [
    {
      "id": 1,
      "state": "CONFIRMED",
      "source": "AUTO",
      "bbox": [312.0, 140.0, 28.0, 24.0],
      "norm_center": [0.509, 0.317],
      "velocity_px_s": [42.1, -8.4],
      "confidence": 0.88,
      "ncc_score": 0.91
    }
  ]
}
```

---

## 6. Failure, Fault, and Recovery Behavior

| Fault Scenario | Expected Behavior | Recovery Path |
| --- | --- | --- |
| Microphone missing / unplugged / busy | Audio worker logs error, marks `audio = DEGRADED`, continues visual-only monitoring | Bounded exponential backoff reconnect (1s -> 2s -> 4s -> max 10s, up to 20 retries) + manual `/api/source` reconnect |
| Camera missing / unplugged / frozen frames | Video worker detects stale frame (> 2.5 s watchdog) or read failure, marks `video = DEGRADED`, continues acoustic-only monitoring | Re-opens capture device with bounded backoff; UI displays clear degraded banner |
| Corrupt / oversized / non-WAV profile upload | Rejected with HTTP `400`/`413` and descriptive error; existing profile store untouched | Operator uploads valid `.wav` file |
| Heavy wind / clipping impulse | Wind index elevates (`WINDY_DEGRADED`), acoustic sensitivity adjusts & impulse frames gated to avoid false alarms | Automatic recovery once wind/clipping subsides |
| Sudden camera bump / tripod shake | Phase-correlation global shift > threshold triggers shake-suppression gate for that frame while tracks coast via Kalman | Tracks re-associate cleanly when camera stabilizes |
| Slow CPU / consumer lag | Drop-oldest bounded queue (`maxsize=2`) discards stale frames; processing stays real-time without memory growth | Self-stabilizing |
| UDP target unreachable / permission error | Logged once with rate limiting; never blocks engine loop | Re-enabled when config updated |
| Process shutdown (SIGINT / window close) | Stops capture threads with timeout, releases camera/mic handles, flushes NDJSON log, closes UDP socket | Clean exit code 0 |

---

## 7. Measurable Acceptance Criteria

| ID | Criterion | Target Metric | Verification Method |
| --- | --- | --- | --- |
| AC-1 | Uploaded sound profile recall | Match score >= 0.65 on target rotor signature (including ±10% RPM shift) | Automated unit + integration test (`test_acoustic.py`) |
| AC-2 | False-alarm rejection (wind/pink noise/speech-like broadband) | False positive rate <= 5% on synthetic wind & broadband noise frames | Automated unit test (`test_acoustic.py`) |
| AC-3 | Hovering drone persistence | Dual-tier comb detector maintains detection over 10+ s continuous hover without adaptive-floor drop | Automated unit test (`test_acoustic.py`) |
| AC-4 | Visual small-target tracking & honest lost state | Tracks 12–24 px moving aerial target across >= 85% frames, holds across 4-frame occlusion via coasting, reports `LOST` within `max_age` after target exits | Automated unit test (`test_visual_tracker.py`) |
| AC-5 | Camera shake & exclusion zone robustness | Synthetic 8 px global camera jolt does not create false confirmed tracks; objects inside exclusion zones produce 0 detections | Automated unit test (`test_visual_environment.py`) |
| AC-6 | Sensor fusion elevation | Concurrent acoustic match + visual track transitions to `FUSED_CONFIRMED` with higher score than single modality | Automated unit test (`test_fusion.py`) |
| AC-7 | Real-time CPU budget | Acoustic frame processing < 10 ms/frame; Visual 640x360 frame pipeline < 25 ms/frame on CPU | Automated perf benchmark test (`test_performance.py`) |
| AC-8 | Inter-system & fault recovery | UDP JSON packets parse cleanly against schema v1.0; simulated audio/video device dropouts recover without crash | Automated integration test (`test_integration.py`) |
| AC-9 | Windows live HIL validation | Live mic + webcam + real/speaker drone test on Windows 10/11 PC/laptop | Manual HIL procedure in `docs/TESTING.md` (BLOCKED in Linux VM) |
