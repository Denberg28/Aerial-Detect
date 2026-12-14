"""Acceptance test AC-5: visual environment, camera shake suppression, and exclusion zones."""

from __future__ import annotations

from aerial_detect.config import TrackerConfig, VisualConfig
from aerial_detect.models import ExclusionZone, SceneLighting, TrackState
from aerial_detect.simulation import render_sky_frame
from aerial_detect.visual.detector import VisualDetector
from aerial_detect.visual.environment import VisualEnvironmentAnalyzer
from aerial_detect.visual.tracker import MultiTargetTracker


def test_ac5_lighting_classification_and_exclusion_zone_masking() -> None:
    vcfg = VisualConfig()
    env_an = VisualEnvironmentAnalyzer(vcfg)
    det = VisualDetector(vcfg)

    night_frame = render_sky_frame(night_mode=True, target_xy=(220.0, 120.0))
    env_n, _, _, _ = env_an.analyze(night_frame)
    assert env_n.lighting == SceneLighting.NIGHT

    env_an.reset()
    # Target moving entirely inside exclusion zone [0.20..0.50, 0.20..0.55]
    zones = [ExclusionZone(x=0.20, y=0.20, w=0.30, h=0.35, label="Tree")]
    mask = env_an.build_exclusion_mask(vcfg.process_width, vcfg.process_height, zones)

    total_dets = 0
    for i in range(10):
        frame = render_sky_frame(target_xy=(170.0 + i * 7.0, 125.0))
        env, gray, prev, valid = env_an.analyze(frame)
        dets = det.detect(frame, gray, prev, valid, mask, env)
        total_dets += len(dets)

    assert total_dets == 0


def test_ac5_camera_shake_jolt_suppresses_false_confirmed_tracks() -> None:
    """A sudden 12 px camera jolt on a textured scene must not spawn confirmed false tracks."""
    vcfg = VisualConfig(shake_suppress_px=5.0)
    env_an = VisualEnvironmentAnalyzer(vcfg)
    det = VisualDetector(vcfg)
    tracker = MultiTargetTracker(TrackerConfig())
    mask = env_an.build_exclusion_mask(vcfg.process_width, vcfg.process_height, [])

    # Render textured background with NO drone, injecting a sudden 12 px jolt on frame 5
    shifts = [(0.0, 0.0)] * 5 + [(12.0, -5.0)] + [(12.0, -5.0)] * 6
    shake_flagged = False
    confirmed_false = 0

    for idx, shift in enumerate(shifts):
        frame = render_sky_frame(target_xy=None, camera_shift_xy=shift)
        env, gray, prev, valid = env_an.analyze(frame)
        if idx == 5 and env.shake_suppressed:
            shake_flagged = True
        dets = det.detect(frame, gray, prev, valid, mask, env)
        tracks = tracker.update(frame, gray, prev, mask, dets, det, dt=0.05)
        confirmed_false += sum(1 for t in tracks if t.state == TrackState.CONFIRMED)

    assert shake_flagged is True
    assert confirmed_false == 0
