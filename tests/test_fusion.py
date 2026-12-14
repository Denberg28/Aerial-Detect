"""Acceptance test AC-6: Acoustic + Visual sensor fusion alert state machine."""

from __future__ import annotations

from aerial_detect.config import FusionConfig
from aerial_detect.fusion import FusionEngine
from aerial_detect.models import (
    AcousticResult,
    AlertLevel,
    AudioEnvironmentStatus,
    TrackInfo,
    TrackState,
)


def _make_acoustic(
    detected: bool, score: float = 0.82, profile: str | None = "FPV Quad"
) -> AcousticResult:
    return AcousticResult(
        timestamp_s=1.0,
        detected=detected,
        score=score,
        comb_score=score,
        hover_comb_score=score,
        profile_score=score if profile else 0.0,
        matched_profile_id="fpv" if profile else None,
        matched_profile_name=profile,
        fundamental_hz=190.0 if detected else 0.0,
        snr_db=12.0 if detected else 0.0,
        ambient_dbfs=-55.0,
        signal_dbfs=-35.0,
        wind_index=0.1,
        clipped=False,
        tier="PROFILE+COMB" if detected else "NONE",
        env_status=AudioEnvironmentStatus.MODERATE,
    )


def _make_track(conf: float = 0.85, state: TrackState = TrackState.CONFIRMED) -> TrackInfo:
    return TrackInfo(
        track_id=1,
        state=state,
        source="AUTO",
        bbox=(200.0, 120.0, 22.0, 18.0),
        norm_center=(0.33, 0.36),
        velocity_px_s=(30.0, -5.0),
        confidence=conf,
        ncc_score=0.88,
        age_frames=10,
        hits=10,
        misses=0,
    )


def test_ac6_fusion_transitions_and_bird_separation() -> None:
    fusion = FusionEngine(FusionConfig(acoustic_hold_s=2.0, visual_hold_s=1.0))

    # 1. Baseline CLEAR
    level, score, _, _ = fusion.update(0.0, _make_acoustic(False, 0.1), [])
    assert level == AlertLevel.CLEAR
    assert score == 0.0

    # 2. Visual-only (e.g., bird with no rotor sound) stays VISUAL_TRACK, not FUSED_CONFIRMED
    level_vis, score_vis, _, cnt = fusion.update(1.0, _make_acoustic(False, 0.1), [_make_track()])
    assert level_vis == AlertLevel.VISUAL_TRACK
    assert cnt == 1

    # 3. Acoustic-only (after visual hold expires) is ACOUSTIC_CUE
    level_ac, score_ac, _, _ = fusion.update(5.0, _make_acoustic(True, 0.84), [])
    assert level_ac == AlertLevel.ACOUSTIC_CUE

    # 4. Concurrent acoustic + visual escalates to FUSED_CONFIRMED with higher score
    level_fused, score_fused, reason, _ = fusion.update(
        5.5, _make_acoustic(True, 0.84), [_make_track(0.86)]
    )
    assert level_fused == AlertLevel.FUSED_CONFIRMED
    assert score_fused > score_vis
    assert score_fused > score_ac
    assert "FPV Quad" in reason

    # 5. Returns cleanly to CLEAR after hold windows expire
    level_end, _, _, _ = fusion.update(10.0, _make_acoustic(False, 0.1), [])
    assert level_end == AlertLevel.CLEAR
