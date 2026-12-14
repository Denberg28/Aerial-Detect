# Aerial Detect — Testing, QA Gates & Hardware-in-the-Loop (HIL) Guide

## 1. Quick Verification Commands

```bash
# Lint & style check
.venv/bin/python -m ruff check src tests

# Full automated test suite (unit, integration, fault-recovery, CPU perf)
.venv/bin/python -m pytest -v

# Build wheel + sdist package
.venv/bin/python -m build
```

On Windows PowerShell:
```powershell
.\.venv\Scripts\python -m ruff check src tests
.\.venv\Scripts\python -m pytest -v
.\.venv\Scripts\python -m build
```

---

## 2. QA Gates Matrix

| Gate | Scope | Pass Condition |
| --- | --- | --- |
| **Gate A — Source / Build** | Lint (`ruff`), package build (`python -m build`), secret/hygiene scan, config validation | Zero lint errors, clean wheel/sdist build, no committed secrets |
| **Gate B — Behavior** | Acoustic profile extraction/matching (AC-1..3), visual scene/detector/tracker (AC-4..5), sensor fusion (AC-6), CPU timing budget (AC-7) | All acceptance tests pass deterministically |
| **Gate C — Regression** | Startup/shutdown lifecycle, profile CRUD & persistence, noise calibration, exclusion zone suppression, click-to-lock & clear, schema stability | Zero regressions across repeated runs |
| **Gate D — Integration** | End-to-end simulation pipeline, FastAPI REST + WebSocket endpoints, MJPEG stream, NDJSON rotating event log, localhost UDP telemetry packet reception (AC-8) | End-to-end tests pass without leaked threads/sockets |
| **Gate E — Windows HIL** | Live Windows 10/11 PC/laptop microphone + webcam + real/played drone audio & moving visual target + device unplug/replug fault test (AC-9) | Operator runs Section 3 checklist on target Windows machine |
| **Gate F — Delivery** | Versioned artifact (`v0.1.0-rc.1`), SHA-256 checksums, changelog, README install/upgrade/rollback, CI workflow verified | Candidate bundle & docs complete and consistent |

---

## 3. Windows Hardware-in-the-Loop (HIL) Procedure (Gate E)

Execute on a Windows 10/11 (x64) PC or laptop before promoting a test candidate (`v0.1.0-rc.1`) to stable (`v0.1.0`):

### Prerequisites
- Windows 10/11 x64 PC or laptop with built-in or USB microphone and webcam (or RTSP camera).
- Sample drone audio recording (`.wav`, 3–15 s) and either a real drone flying safely in an open area or a speaker playing a drone audio clip + a moving visual target across the camera view.
- Safety note: Keep at least safe legal clearance from spinning propellers; Aerial Detect is passive monitoring only.

### Test Steps
1. **Install & Cold Start**:
   - Unpack the Windows portable zip or install via `pip install -e ".[windows]"`.
   - Launch `aerial-detect --source live` (or `AerialDetect.exe --source live`).
   - *Expected*: Console opens at `http://127.0.0.1:8765` within 5 s; both `AUDIO: OK` and `VIDEO: OK` appear in the HUD; CPU utilization stays moderate (< 40% on a typical quad-core laptop).
2. **Environment Calibration**:
   - In a quiet/ambient room or outdoor site, click **Calibrate Noise (3s)**.
   - *Expected*: Ambient dBFS baseline updates; status shows `QUIET` or `MODERATE`; false alarm count stays 0 over 30 s of normal ambient noise/speech.
3. **Sound Profile Upload & Live Acoustic Match**:
   - Upload your drone `.wav` file via the **Sound Profiles** panel.
   - Play the drone audio from a phone/speaker (or hover a drone outdoors at 5–20 m).
   - *Expected*: Profile badge lights up with match score >= 0.65, fundamental frequency readout matches rotor pitch, and alert escalates to `ACOUSTIC_CUE`. Keep sound steady for > 10 s and verify hover detection does **not** fade out.
4. **Visual Detection, Exclusion Zones & Click-to-Lock**:
   - Draw an exclusion zone over a moving background distractor (e.g., monitor/fan/trees). Verify no detections fire inside the shaded zone.
   - Move a small dark/bright object across a plain sky/wall background (or fly drone in view). Verify a tracked box appears (`CONFIRMED`), coasts briefly across a quick hand occlusion (`COASTING`), and transitions cleanly to `LOST` when removed.
   - Drag a box with the mouse to test **Click-to-Lock** and verify the locked target holds across movement; click **Clear Lock**.
5. **Acoustic + Visual Fusion**:
   - Simultaneously play the uploaded drone audio profile AND move the target in camera view.
   - *Expected*: Alert state escalates to `FUSED_CONFIRMED` and an entry is appended to `data/logs/events.ndjson`.
6. **Inter-System UDP Telemetry Check**:
   - Run a local UDP listener on port `9750`:
     ```powershell
     python -c "import socket; s=socket.socket(socket.AF_INET,socket.SOCK_DGRAM); s.bind(('127.0.0.1',9750)); print(s.recvfrom(65535)[0].decode())"
     ```
   - Enable UDP telemetry in config (`--udp-enabled`).
   - *Expected*: Valid JSON packet with `schema_version: "1.0"`, active track, and environment telemetry is received.
7. **Fault & Recovery Injection**:
   - Unplug USB webcam or mute/disable mic in Windows Sound Settings while running.
   - *Expected*: App stays responsive, marks the disconnected sensor `DEGRADED`, continues operating the remaining sensor, and automatically recovers within 10 s after re-enabling/replugging.
   - Press `Ctrl+C` (or close window) and verify clean shutdown with camera LED turning off.

---

## 4. Verification Evidence Ledger

Verified on `v0.1.0-rc.1` source (`ubuntu-24.04`, Python 3.12.16, CPU-only headless Linux VM):

| Gate | Status | Evidence Label | Environment | Notes & Observed Results |
| --- | --- | --- | --- | --- |
| **Gate A — Source/build** | **PASS** | build verified | Linux VM (Python 3.12.16) | `ruff check src tests scripts`: 0 errors; `ruff format --check`: 27 files formatted; `python -m build`: built `.whl` + `.tar.gz` cleanly; secret scan clean |
| **Gate B — Behavior** | **PASS** | simulator tested | Linux VM (Python 3.12.16) | `pytest -v`: 15/15 passed — AC-1 (44.1 kHz resample + ±10% RPM shift profile match), AC-2 (wind <= 5% FP + clipping gate), AC-3 (11 s hover persistence), AC-4 (small-target track >= 85%, 4-frame coasting, cloud-edge rejection, honest `LOST`, night Click-to-Lock), AC-5 (exclusion zones + 12 px camera shake suppression), AC-6 (fusion elevation + bird separation), AC-7 (1.38 ms/frame acoustic; 19.84 ms/frame / 50.4 FPS 640×360 visual) |
| **Gate C — Regression** | **PASS** | simulator tested | Linux VM (Python 3.12.16) | Config round-trip & invalid-bound rejection, profile CRUD & corrupt WAV HTTP 400 handling, exclusion zones PUT/GET, Click-to-Lock & clear, schema v1.0 stability |
| **Gate D — Integration** | **PASS** | simulator tested | Linux VM (Python 3.12.16) | End-to-end synthetic audio+video fusion (`FUSED_CONFIRMED`), localhost UDP JSON packet reception & schema v1.0 validation, rotating local NDJSON event log, FastAPI REST + WebSocket `/ws/telemetry`, graceful `DEGRADED` fault recovery on missing replay devices, CLI `add-profile`/`list-profiles`/`benchmark` |
| **Gate E — Windows HIL** | **BLOCKED** | reviewed (procedure only) | Windows 10/11 hardware unavailable in remote Linux VM | Physical Windows PC/laptop mic + webcam + real/played drone validation required before stable `v0.1.0`; executable HIL steps in Section 3 |
| **Gate F — Delivery** | **PASS (Test Candidate)** | build verified | Linux VM + GitHub Actions `ci.yml` | Versioned wheel + sdist + SHA-256 checksums built locally; portable Windows x64 PyInstaller build automated in `.github/workflows/ci.yml`; release tier explicitly capped at **Test Candidate (`v0.1.0-rc.1`)** pending Gate E |
