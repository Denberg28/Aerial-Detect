"""Local offline sound profile ingestion and JSON storage.

Converts uploaded .wav recordings of drones into compact Acoustic Signature
Profiles stored in data/profiles/*.json so detection runs fully offline.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from aerial_detect.acoustic.dsp import EPS, SpectralAnalyzer, decode_wav_bytes
from aerial_detect.config import AcousticConfig
from aerial_detect.models import SoundProfile

_SLUG_RE = re.compile(r"[^a-z0-9_-]+")


# Acoustic — Uploaded .wav sound profile store (local offline JSON library)
# Profiles are stored as individual JSON files under profiles_dir.
class SoundProfileStore:
    """Manages persistent offline drone sound profiles."""

    def __init__(self, profiles_dir: str | Path, cfg: AcousticConfig) -> None:
        self.profiles_dir = Path(profiles_dir)
        self.profiles_dir.mkdir(parents=True, exist_ok=True)
        self.cfg = cfg
        self._analyzer = SpectralAnalyzer(cfg)
        self._profiles: dict[str, SoundProfile] = {}
        self.reload()

    def reload(self) -> list[SoundProfile]:
        """Reload all valid profile JSON files from disk."""
        loaded: dict[str, SoundProfile] = {}
        for file_path in sorted(self.profiles_dir.glob("*.json")):
            try:
                data = json.loads(file_path.read_text(encoding="utf-8"))
                profile = SoundProfile.from_dict(data)
                loaded[profile.profile_id] = profile
            except Exception:
                # Skip corrupt profile files without crashing monitoring startup
                continue
        self._profiles = loaded
        return self.list_profiles()

    def list_profiles(self, enabled_only: bool = False) -> list[SoundProfile]:
        items = list(self._profiles.values())
        if enabled_only:
            items = [p for p in items if p.enabled]
        return sorted(items, key=lambda p: p.name.lower())

    def get(self, profile_id: str) -> SoundProfile | None:
        return self._profiles.get(profile_id)

    def ingest_wav_bytes(
        self,
        wav_bytes: bytes,
        name: str,
        drone_class: str = "multirotor",
        source_filename: str = "upload.wav",
        notes: str = "",
        profile_role: str = "target",
    ) -> SoundProfile:
        """Extract acoustic signature from uploaded WAV bytes and persist locally."""
        clean_name = name.strip()
        if not clean_name:
            raise ValueError("Profile name must not be empty")
        role = profile_role.strip().lower() or "target"
        if role not in {"target", "ignore"}:
            raise ValueError("profile_role must be 'target' or 'ignore'")

        samples, duration_s = decode_wav_bytes(
            wav_bytes,
            target_sample_rate=self.cfg.sample_rate_hz,
            max_bytes=self.cfg.max_upload_bytes,
        )

        # Verify clip is not near-silent before creating a profile
        rms = float(np.sqrt(np.mean(samples * samples)))
        if rms < 1e-4:
            raise ValueError("Uploaded WAV clip is effectively silent")

        filtered = self._analyzer.highpass(samples)
        envelopes: list[np.ndarray] = []
        f0_votes: list[tuple[float, float]] = []
        harmonic_accum: list[list[float]] = []
        centroids: list[float] = []
        tonalities: list[float] = []

        fft_size = self.cfg.fft_size
        hop = self.cfg.hop_size
        if filtered.size < fft_size:
            frame_starts = [0]
        else:
            frame_starts = list(range(0, filtered.size - fft_size + 1, hop))

        # Keep the active (upper 65% RMS) frames so leading/trailing silence is excluded
        frame_energies = [float(np.mean(filtered[s : s + fft_size] ** 2)) for s in frame_starts]
        energy_cutoff = float(np.percentile(frame_energies, 35)) if len(frame_energies) > 3 else 0.0

        for start, energy in zip(frame_starts, frame_energies, strict=True):
            if energy < energy_cutoff and len(frame_starts) > 3:
                continue
            frame = filtered[start : start + fft_size]
            pspec = self._analyzer.power_spectrum(frame)
            envelopes.append(self._analyzer.log_band_envelope(pspec))
            comb_score, f0_hz, ratios = self._analyzer.harmonic_comb_score(pspec)
            f0_votes.append((f0_hz, comb_score))
            harmonic_accum.append(ratios)
            c_hz, ton = self._analyzer.spectral_centroid_and_tonality(pspec)
            centroids.append(c_hz)
            tonalities.append(ton)

        if not envelopes:
            raise ValueError("Failed to extract spectral frames from audio clip")

        mean_env = np.mean(np.stack(envelopes, axis=0), axis=0)
        # Store weighted-median / highest-confidence fundamental frequency
        f0_votes_sorted = sorted(f0_votes, key=lambda pair: pair[1], reverse=True)
        top_n = max(1, len(f0_votes_sorted) // 3)
        dominant_f0 = float(np.median([f for f, _ in f0_votes_sorted[:top_n]]))
        mean_ratios = np.mean(np.asarray(harmonic_accum, dtype=np.float32), axis=0)
        mean_ratios = mean_ratios / max(float(np.max(mean_ratios)), EPS)

        profile_id = self._unique_id(clean_name)
        profile = SoundProfile(
            profile_id=profile_id,
            name=clean_name,
            drone_class=drone_class.strip() or ("nuisance" if role == "ignore" else "custom"),
            sample_rate_hz=self.cfg.sample_rate_hz,
            duration_s=round(duration_s, 3),
            fundamental_hz=round(dominant_f0, 2),
            harmonic_ratios=[round(float(v), 3) for v in mean_ratios],
            log_band_envelope=[round(float(v), 3) for v in mean_env],
            spectral_centroid_hz=round(float(np.mean(centroids)), 1),
            tonality=round(float(np.mean(tonalities)), 3),
            profile_role=role,
            enabled=True,
            created_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            source_filename=Path(source_filename).name,
            notes=notes.strip(),
        )
        self._save_profile(profile)
        return profile

    def ingest_wav_file(
        self,
        wav_path: str | Path,
        name: str | None = None,
        drone_class: str = "multirotor",
        notes: str = "",
        profile_role: str = "target",
    ) -> SoundProfile:
        path = Path(wav_path)
        return self.ingest_wav_bytes(
            wav_bytes=path.read_bytes(),
            name=name or path.stem,
            drone_class=drone_class,
            source_filename=path.name,
            notes=notes,
            profile_role=profile_role,
        )

    def set_enabled(self, profile_id: str, enabled: bool) -> SoundProfile:
        profile = self._profiles.get(profile_id)
        if profile is None:
            raise KeyError(f"Unknown profile_id: {profile_id}")
        profile.enabled = bool(enabled)
        self._save_profile(profile)
        return profile

    def delete(self, profile_id: str) -> bool:
        if profile_id not in self._profiles:
            return False
        self._profiles.pop(profile_id, None)
        path = self._profile_path(profile_id)
        if path.exists():
            path.unlink()
        return True

    def _unique_id(self, name: str) -> str:
        slug = _SLUG_RE.sub("-", name.lower()).strip("-") or "profile"
        slug = slug[:40]
        candidate = slug
        suffix = 2
        while candidate in self._profiles or self._profile_path(candidate).exists():
            candidate = f"{slug}-{suffix}"
            suffix += 1
        return candidate

    def _profile_path(self, profile_id: str) -> Path:
        safe_id = _SLUG_RE.sub("", profile_id.lower())
        if not safe_id:
            raise ValueError("Invalid profile identifier")
        return self.profiles_dir / f"{safe_id}.json"

    def _save_profile(self, profile: SoundProfile) -> None:
        target = self._profile_path(profile.profile_id)
        tmp = target.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(profile.to_dict(), indent=2), encoding="utf-8")
        tmp.replace(target)
        self._profiles[profile.profile_id] = profile
