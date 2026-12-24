"""Multi-modal acoustic + visual sensor fusion and threat state machine."""

from __future__ import annotations

from collections.abc import Sequence

from aerial_detect.config import FusionConfig
from aerial_detect.models import (
    AcousticResult,
    AlertLevel,
    TrackInfo,
    TrackState,
)


# Fusion — Multi-modal alert state machine with hysteresis hold timers
class FusionEngine:
    """Combines acoustic detections and visual tracks into a unified threat state."""

    def __init__(self, cfg: FusionConfig) -> None:
        self.cfg = cfg
        self._last_acoustic_hit_s: float = -1e9
        self._last_acoustic_score: float = 0.0
        self._last_profile_name: str | None = None
        self._last_visual_hit_s: float = -1e9
        self._last_visual_score: float = 0.0

    def reset(self) -> None:
        self._last_acoustic_hit_s = -1e9
        self._last_acoustic_score = 0.0
        self._last_profile_name = None
        self._last_visual_hit_s = -1e9
        self._last_visual_score = 0.0

    @property
    def acoustic_warm(self) -> bool:
        return self._last_acoustic_score > 0.0

    def update(
        self,
        now_s: float,
        acoustic: AcousticResult | None,
        tracks: Sequence[TrackInfo],
    ) -> tuple[AlertLevel, float, str, int]:
        """Compute current (alert_level, threat_score, reason, active_track_count)."""
        # Update acoustic hold window
        if acoustic is not None and acoustic.detected:
            self._last_acoustic_hit_s = now_s
            self._last_acoustic_score = acoustic.score
            self._last_profile_name = acoustic.matched_profile_name
        elif (now_s - self._last_acoustic_hit_s) > self.cfg.acoustic_hold_s:
            self._last_acoustic_score = 0.0
            self._last_profile_name = None

        acoustic_active = (now_s - self._last_acoustic_hit_s) <= self.cfg.acoustic_hold_s
        acoustic_age_decay = (
            max(
                0.4,
                1.0
                - 0.5 * (now_s - self._last_acoustic_hit_s) / max(self.cfg.acoustic_hold_s, 0.1),
            )
            if acoustic_active
            else 0.0
        )
        eff_acoustic = self._last_acoustic_score * acoustic_age_decay

        # Evaluate active confirmed/coasting visual tracks
        active_tracks = [
            t for t in tracks if t.state in {TrackState.CONFIRMED, TrackState.COASTING}
        ]
        confirmed_tracks = [t for t in active_tracks if t.state == TrackState.CONFIRMED]
        best_class_hint = "UNKNOWN"
        if active_tracks:
            scored_tracks = []
            for trk in active_tracks:
                eff = trk.confidence
                if trk.class_hint == "ERRATIC_BIO" and trk.source != "MANUAL_LOCK":
                    eff *= self.cfg.bio_visual_penalty
                scored_tracks.append((eff, trk))
            best_vis, best_trk = max(scored_tracks, key=lambda item: item[0])
            best_class_hint = best_trk.class_hint
            # Manual locks and confirmed tracks carry full confidence; coasting decays slightly
            if not confirmed_tracks:
                best_vis *= 0.85
            self._last_visual_hit_s = now_s
            self._last_visual_score = best_vis
        elif (now_s - self._last_visual_hit_s) > self.cfg.visual_hold_s:
            self._last_visual_score = 0.0

        visual_active = bool(active_tracks) or (
            (now_s - self._last_visual_hit_s) <= self.cfg.visual_hold_s
            and self._last_visual_score > 0.0
        )
        eff_visual = self._last_visual_score if visual_active else 0.0

        # Compute fused threat score and alert state
        if acoustic_active and visual_active:
            fused = (
                self.cfg.acoustic_weight * eff_acoustic
                + self.cfg.visual_weight * eff_visual
                + self.cfg.fused_bonus
            )
            score = min(1.0, max(0.0, fused))
            if score >= self.cfg.fused_alert_threshold:
                prof_label = (
                    f"profile '{self._last_profile_name}'"
                    if self._last_profile_name
                    else "rotor harmonic comb"
                )
                return (
                    AlertLevel.FUSED_CONFIRMED,
                    score,
                    f"Acoustic ({prof_label}) corroborated by {len(active_tracks)} visual track(s)",
                    len(active_tracks),
                )

        if visual_active and active_tracks:
            score = min(0.85, max(0.0, eff_visual * 0.85))
            hint_note = f" [{best_class_hint}]" if best_class_hint != "UNKNOWN" else ""
            return (
                AlertLevel.VISUAL_TRACK,
                score,
                f"Visual tracking active ({len(active_tracks)} target(s){hint_note}); "
                f"no acoustic rotor match",
                len(active_tracks),
            )

        if acoustic_active:
            score = min(0.80, max(0.0, eff_acoustic * 0.85))
            prof_label = (
                f"profile '{self._last_profile_name}'"
                if self._last_profile_name
                else "harmonic rotor comb"
            )
            return (
                AlertLevel.ACOUSTIC_CUE,
                score,
                f"Acoustic cue detected ({prof_label}); scanning visually",
                len(active_tracks),
            )

        return AlertLevel.CLEAR, 0.0, "Airspace clear", 0
