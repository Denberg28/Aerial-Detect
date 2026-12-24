# Aerial Detect

**Local-offline, CPU-only Windows drone acoustic profile & live visual detection/tracking monitor.**

> [!IMPORTANT]
> **Passive Monitoring Only**: Aerial Detect performs acoustic/visual detection, tracking, and local alerting only. It does **not** perform RF jamming, spoofing, targeting, or physical countermeasures, and is not a certified life-safety system.
>
> **Current Tier**: `v0.2.0-rc.1` (**Test Candidate** — automated Linux/Windows CI, unit/integration/perf gates verified; physical Windows microphone+webcam HIL pending user execution per [`docs/TESTING.md`](docs/TESTING.md)).

---

## Why Aerial Detect?

Designed for standard Windows PCs and laptops with **zero GPU, zero cloud dependencies, and zero licensing cost**, synthesizing three proven open approaches plus advanced CPU-only hardening:

1. **Uploaded Target & Ignore Sound Profiles + Dual-Tier Rotor Harmonic Comb + Cepstrum** *(inspired by Reddit's [VolAnti](https://github.com/agamrossen/VolAnti))*:
   - Upload `.wav` drone recordings (`target`) to match live audio with **±15% RPM/Doppler shift tolerance**, AND upload local nuisance recordings (`ignore` — HVAC, generators, ceiling fans) to suppress recurring false alarms offline.
   - Runs **two parallel harmonic-comb tiers** (2048-pt FFT @ 16 kHz) corroborated by **real-cepstrum pitch periodicity**, **50/60 Hz & 100/120 Hz AC mains-hum jitter rejection**, and rolling **Doppler pitch-slope tracking** (`APPROACHING` / `HOVERING` / `RECEDING`).
   - **Audio Environment Awareness**: live ambient dBFS, manual 3-second noise calibration, wind-rumble index (< 95 Hz ratio), and impulse/clipping gating.
2. **CPU-Only Small-Target Visual Detection, Horizon Prior & Blind-Track ROI Rescue** *(inspired by [punklabs-ai/womprat](https://github.com/punklabs-ai/womprat))*:
   - Camera-stabilized motion differencing + separable dual white/black top-hat contrast + MAD adaptive thresholding detects small aerial targets across daylight sky, overcast clouds, and dark night navigation lights on CPU.
   - **Visual Environment Awareness**: `cv2.phaseCorrelate` global camera-shake compensation & tripod-jolt suppression, **automatic horizon/sky-region prior** (down-weighting below-horizon ground clutter), lighting/clutter classification, and user-drawable **Exclusion Zones**.
3. **Robust Multi-Target Tracking, LK Optical Flow & Bird-vs-Drone Kinematics** *(inspired by [Sky Tracker](https://sky-tracker.deneb-systems.com/))*:
   - Constant-velocity Kalman filter + speed-gated Hungarian association + contrast-guarded NCC template verification + **Lucas-Kanade sparse optical-flow assist** for slow/hovering targets + crossing anti-swap coasting + **Click-to-Lock**.
   - **Kinematic Bird-vs-Drone Classifier** (`DRONE_LIKE` / `HOVERING` / `ERRATIC_BIO`) evaluates trajectory straightness, turn jitter, and aspect-ratio stability.
4. **Sensor Fusion, CoT/ATAK Inter-System Export & Incident Snapshots**:
   - Multi-modal state machine (`CLEAR` -> `ACOUSTIC_CUE` / `VISUAL_TRACK` -> `FUSED_CONFIRMED`) suppresses erratic bio/bird tracks and ground machinery.
   - Outputs local rotating NDJSON event logs (`data/logs/events.ndjson`), bounded annotated JPEG + JSON **incident evidence snapshots** (`data/incidents/`), optional schema-v1.1 **UDP JSON telemetry** (`127.0.0.1:9750`), optional **Cursor-on-Target (CoT / ATAK) XML over UDP** (`127.0.0.1:4242`), and a 100% offline loopback web console (`http://127.0.0.1:8765`).

---

## Quick Start (Windows 10/11 & Linux)

### Option A — Python Installation (Recommended for Development & Custom Tuning)

Requires **Python 3.11+**:

```powershell
# Windows PowerShell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[audio]"

# Launch immediately in built-in offline Simulation mode (opens http://127.0.0.1:8765)
aerial-detect --source simulation

# Launch with live Windows microphone + webcam
aerial-detect --source live --camera 0

# Launch with live hardware + UDP JSON + ATAK/WinTAK CoT XML telemetry
aerial-detect --source live --udp-enabled --cot-enabled --cot-port 4242 --callsign NODE-01
```

### Option B — Portable Windows x64 Test Candidate (No Python Required)

Download `AerialDetect-v0.2.0-rc.1-win64.zip` from the GitHub Releases page (or build locally on Windows with `pip install -e ".[windows]" && python scripts/build_windows.py`):

1. Verify checksum against `AerialDetect-v0.2.0-rc.1-win64.zip.sha256`.
2. Extract to a local folder (e.g., `C:\Tools\AerialDetect\`).
3. Run `AerialDetect.exe --source live` (or `--source simulation` to verify offline first).
   *(Note: unsigned test candidate — Windows SmartScreen may ask for confirmation on first run.)*

---

## CLI Commands

```bash
# Run offline dashboard (simulation / live / replay)
aerial-detect --source simulation --no-browser

# Ingest a target drone .wav profile OR a site nuisance "ignore" profile from CLI
aerial-detect add-profile path/to/fpv_quad.wav --name "FPV 5in Triblade" --class fpv-quad --role target
aerial-detect add-profile path/to/hvac_unit.wav --name "Roof HVAC" --class hvac --role ignore

# List stored local profiles
aerial-detect list-profiles

# Benchmark acoustic + visual CPU latency on your machine
aerial-detect benchmark
```

---

## Documentation & Manual Tuning

- **Architecture, Interfaces & Failure Modes**: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)
- **Manual Code Edit & Tuning Guide**: [`docs/CODE_EDIT_GUIDE.md`](docs/CODE_EDIT_GUIDE.md)
- **QA Gates, Automated Tests & Windows HIL Checklist**: [`docs/TESTING.md`](docs/TESTING.md)
- **Known Issues & Limitations**: [`docs/KNOWN_ISSUES.md`](docs/KNOWN_ISSUES.md)
- **Changelog**: [`CHANGELOG.md`](CHANGELOG.md)
- **Example Configuration**: [`config.example.json`](config.example.json)

---

## Upgrade & Rollback

- **Data compatibility**: Local sound profiles (`data/profiles/*.json`) and logs (`data/logs/events.ndjson`) are stored outside the executable/package directory and use schema version `1.0`.
- **Upgrade**: Back up `config.json` and `data/profiles/`, then install the new wheel or extract the new portable zip into a fresh folder.
- **Rollback**: Stop `AerialDetect`, restore the prior portable folder or reinstall the previous git tag/wheel (`pip install aerial-detect==<prev>`), and keep your `data/profiles/` intact.
