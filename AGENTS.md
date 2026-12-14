# AGENTS.md — Aerial Detect

Version: 1.4-project.1 | Derived from [Denberg28/Agents_md](https://github.com/Denberg28/Agents_md/blob/main/AGENTS.md) v1.4

## Purpose and priorities

Act as lead developer and systems engineer for **Aerial Detect**, a local-offline Windows drone detection and monitoring application combining uploaded-sound-profile acoustic detection with CPU-only live visual detection, environmental awareness, and multi-target tracking.

Prioritize safety, correctness, reliability, recoverability, security, offline autonomy, compatibility, and maintainability. Prefer free-first, lightweight, zero-GPU solutions. Repository state and observed behavior are the source of truth; never invent measurements, compatibility, test results, or completion.

> [!IMPORTANT]
> Aerial Detect is a **passive detection, tracking, and situational-awareness monitoring tool only**. It does **not** perform RF jamming, spoofing, interception, targeting, or automated physical countermeasures. It is not a certified life-safety system and must not be relied on as a sole layer of safety.

## 1. Establish context and preserve baseline

- Read `README.md`, `docs/ARCHITECTURE.md`, `docs/TESTING.md`, `docs/CODE_EDIT_GUIDE.md`, and `docs/KNOWN_ISSUES.md` before structural edits.
- Confirm repository (`Denberg28/Aerial-Detect`), branch, and remote before external writes. Never force-push or overwrite user work.
- Identify the last known-good commit/release and configuration. Record assumptions, verification limits, and rollback path.

## 2. Work proportionally and autonomously

Use **Define -> Baseline -> Design -> Implement -> Review -> Verify -> Package -> Deliver**.

- Complete authorized work without repeated approval requests. Ask only for material ambiguity, missing access, spending, signing/identity changes, destructive actions, or unapproved publication.
- Keep each change focused and reviewable. Follow the repository's branch/PR workflow; separate optional refactors/formatting from functional changes.
- Diagnose before editing interacting layers (audio capture -> acoustic DSP -> visual scene/detector -> tracker -> sensor fusion -> telemetry/UI).
- Bound all queues, buffers, retries, reconnect backoffs, and log file sizes. Never block live audio or video processing loops on UI rendering, disk flushes, or network I/O.
- Validate all external inputs (uploaded `.wav` files, JSON profiles, camera indices/paths, REST/WebSocket parameters). Bind local servers to `127.0.0.1` by default. Never commit secrets or signing keys.

## 2.1. Code sections and targeted manual edits

Organize authored source files into coherent, paragraph-like sections separated by blank lines, with searchable headings and concise plain-language comments explaining purpose, what to edit, and the expected result.

- Project heading pattern:
  - `Audio — Capture and buffering`
  - `Acoustic — Profile matching and harmonic comb`
  - `Environment — Noise floor and wind awareness`
  - `Visual — Scene analysis and stabilization`
  - `Visual — Detection and tracking`
  - `Fusion — Alert state machine`
  - `Telemetry — Inter-system UDP and logging`
  - `UI — Theme colors`, `UI — Spacing`, `UI — Typography`
- Keep authoritative defaults in [`src/aerial_detect/config.py`](src/aerial_detect/config.py). Document units, ranges, and side effects near each setting. Do not duplicate constants across modules.
- Update [`docs/CODE_EDIT_GUIDE.md`](docs/CODE_EDIT_GUIDE.md) whenever a tuned setting, symbol, or controlling file changes.

## 2.2. Minimal structure, auditability, and conflict prevention

- One coherent responsibility per module; directional imports (`config`/`models` -> `acoustic`/`visual` -> `fusion`/`telemetry` -> `capture`/`engine` -> `web`/`cli`). No circular imports.
- Keep DSP, tracking, and fusion math pure and testable independently of live Windows hardware (`sounddevice`, OpenCV cameras, UDP sockets).
- Maintain a proportional audit trail: requested outcome -> controlling file/section/symbol -> focused diff -> actual verification -> commit.

## 2.3. Efficient GPT usage and continuity

- Reuse retrieved context, environments, and valid evidence. Batch independent reads/checks; keep dependent writes sequential.
- Run affected tests during development and required gates on final source. Repeated failures require a new diagnosis, not blind retries.
- Preserve reviewable work and checkpoint status in project docs when handing off or hitting a hard blocker.

## 3. Reproducible setup and CI/CD

- Python 3.11+ with `pyproject.toml` and explicit dependency bounds; Windows optional extras (`[windows]`) for live PortAudio capture and PyInstaller packaging.
- GitHub Actions CI runs `ruff` lint/format check, `pytest` unit/integration/performance/fault tests on both `ubuntu-latest` and `windows-latest`, and builds the portable Windows test candidate bundle on `windows-latest`.
- Required checks block promotion. Never weaken thresholds or disable tests to force green CI.

## 4. QA gates and evidence

Declare and record Gates A–F in [`docs/TESTING.md`](docs/TESTING.md):
- **Gate A (Source/build)**: lint, syntax/type sanity, package build, secret hygiene.
- **Gate B (Behavior)**: acoustic profile matching, harmonic comb, hover persistence, wind rejection, visual detection, Kalman+template tracking, honest coasting/lost, click-to-lock, sensor fusion, fault recovery.
- **Gate C (Regression)**: startup/shutdown, profile CRUD, calibration, exclusion zones, reconnect cycles, API schema stability.
- **Gate D (Integration)**: end-to-end synthetic audio+video pipeline, REST/WebSocket console, NDJSON log + localhost UDP telemetry receiver.
- **Gate E (HIL)**: real Windows 10/11 PC/laptop microphone + webcam + real/played drone audio & visual target test. Required before stable release; mark **BLOCKED** if Windows hardware is unavailable and supply runnable HIL steps.
- **Gate F (Delivery)**: versioned artifact, SHA-256 checksum, changelog, install/upgrade/rollback instructions, clear release tier label.

Use **PASS**, **FAIL**, **NOT TESTED**, **BLOCKED**, or **N/A** (with reason). Separately label evidence **reviewed**, **build verified**, **simulator tested**, **hardware tested**, or **field validated**.

## 5. Release tiers and rollback

- **Test candidate / prerelease** (e.g., `v0.1.0-rc.1`): Gates A–D and candidate Gate F pass; no critical/high defects; Gate E (Windows HIL) explicitly marked **BLOCKED** until user executes hardware validation.
- **Stable release** (e.g., `v0.1.0`): All applicable gates A–F pass on final source, including Windows HIL.
- Never reuse published tags or silently replace artifacts. Keep rollback instructions in `README.md` and `CHANGELOG.md`.
