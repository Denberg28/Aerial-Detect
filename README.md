# Aerial Detect

**Local-offline, CPU-only Windows drone acoustic profile & live visual detection/tracking monitor.**

> [!IMPORTANT]
> **Passive Monitoring Only**: Aerial Detect performs acoustic/visual detection, tracking, and local alerting only. It does **not** perform RF jamming, spoofing, targeting, or physical countermeasures, and is not a certified life-safety system.
>
> **Current Tier**: `v0.1.0-rc.1` (**Test Candidate** — automated Linux/unit/integration/perf gates verified; Windows live microphone+webcam HIL pending user execution per [`docs/TESTING.md`](docs/TESTING.md)).

---

## Why Aerial Detect?

Designed for standard Windows PCs and laptops with **zero GPU, zero cloud dependencies, and zero licensing cost**, synthesizing three proven open approaches:

1. **Uploaded Sound Profile Matching + Dual-Tier Rotor Harmonic Comb** *(inspired by Reddit's [VolAnti](https://github.com/agamrossen/VolAnti) community insights)*:
   - Upload your own `.wav` drone recordings offline; Aerial Detect extracts a compact JSON signature (32-band log-frequency envelope + rotor fundamental $f_0$ + harmonic ratios) and matches live audio with **±15% RPM/Doppler shift tolerance**.
   - Runs **two parallel harmonic-comb tiers** (2048-pt FFT @ 16 kHz): an adaptive-floor arrival tier **and** a non-adaptive hover tier so hovering drones are never absorbed into the noise floor.
   - **Audio Environment Awareness**: live ambient dBFS, manual 3-second noise calibration, wind-rumble index (< 95 Hz ratio), and impulse/clipping gating.
2. **CPU-Only Small-Target Visual Detection & Blind-Track ROI Rescue** *(inspired by [punklabs-ai/womprat](https://github.com/punklabs-ai/womprat))*:
   - Camera-stabilized motion differencing + dual white/black top-hat morphological contrast + MAD adaptive thresholding detects small aerial targets across daylight sky, overcast clouds, and dark night navigation lights on CPU.
   - **Visual Environment Awareness**: `cv2.phaseCorrelate` global camera-shake compensation & tripod-jolt suppression, day/overcast/night lighting classification, clutter complexity index, and user-drawable **Exclusion Zones** (mask swaying trees, roads, fans).
3. **Robust Multi-Target Tracking & Honest Coasting** *(inspired by [Sky Tracker](https://sky-tracker.deneb-systems.com/))*:
   - Constant-velocity Kalman filter + speed-gated Hungarian center-distance association + Normalized Cross-Correlation (NCC) template verification + crossing-target anti-swap coasting + **Click-to-Lock** manual target selection.
   - Honestly transitions `CONFIRMED` -> `COASTING` -> `LOST` instead of drifting onto empty clouds.
4. **Sensor Fusion & Offline Inter-System Operation**:
   - Multi-modal state machine (`CLEAR` -> `ACOUSTIC_CUE` / `VISUAL_TRACK` -> `FUSED_CONFIRMED`) suppresses birds (visual without rotor comb) and ground machinery (hum without sky track).
   - Outputs local rotating NDJSON event logs (`data/logs/events.ndjson`), optional schema-v1.0 UDP JSON telemetry (`127.0.0.1:9750`), and a 100% offline loopback web console (`http://127.0.0.1:8765`).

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

# Launch with live hardware + inter-system UDP JSON telemetry on 127.0.0.1:9750
aerial-detect --source live --udp-enabled --udp-port 9750
```

### Option B — Portable Windows x64 Test Candidate (No Python Required)

Download `AerialDetect-v0.1.0-rc.1-win64.zip` from GitHub Actions artifacts (or build locally on Windows with `pip install -e ".[windows]" && python scripts/build_windows.py`):

1. Verify checksum against `AerialDetect-v0.1.0-rc.1-win64.zip.sha256`.
2. Extract to a local folder (e.g., `C:\Tools\AerialDetect\`).
3. Run `AerialDetect.exe --source live` (or `--source simulation` to verify offline first).
   *(Note: unsigned test candidate — Windows SmartScreen may ask for confirmation on first run.)*

---

## CLI Commands

```bash
# Run offline dashboard (simulation / live / replay)
aerial-detect --source simulation --no-browser

# Ingest a custom drone .wav sound profile from CLI
aerial-detect add-profile path/to/fpv_quad.wav --name "FPV 5in Triblade" --class fpv-quad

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
