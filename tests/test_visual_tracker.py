"""Acceptance test AC-4: small-target tracking, coasting, honest LOST, and Click-to-Lock."""

from __future__ import annotations

import math

from aerial_detect.config import TrackerConfig, VisualConfig
from aerial_detect.models import TrackState
from aerial_detect.simulation import render_sky_frame
from aerial_detect.visual.detector import VisualDetector
from aerial_detect.visual.environment import VisualEnvironmentAnalyzer
from aerial_detect.visual.tracker import MultiTargetTracker


def test_ac4_small_target_track_coast_reacquire_and_honest_lost() -> None:
    """AC-4: Tracks small drone >=85% frames, coasts over 4-frame occlusion, reports LOST."""
    vcfg = VisualConfig()
    tcfg = TrackerConfig(n_init_hits=3, max_coast_frames=8)
    env_an = VisualEnvironmentAnalyzer(vcfg)
    det = VisualDetector(vcfg)
    tracker = MultiTargetTracker(tcfg)
    mask = env_an.build_exclusion_mask(vcfg.process_width, vcfg.process_height, [])

    visible_frames = 0
    tracked_visible_frames = 0
    saw_coasting = False
    saw_reacquired = False
    saw_lost = False
    tracked_id: int | None = None

    # Frames 0..24: target flies across sky
    # Frames 25..28: 4-frame cloud occlusion (must COAST without losing ID)
    # Frames 29..36: target re-emerges (must re-acquire as CONFIRMED)
    # Frames 37..52: target gone (must transition honestly to LOST)
    for i in range(53):
        tx = 80.0 + i * 9.0
        ty = 150.0 + 22.0 * math.sin(i * 0.15)
        if 25 <= i <= 28 or i >= 37:
            target = None
        else:
            target = (tx, ty)

        frame = render_sky_frame(target_xy=target, target_radius=7)
        env, gray, prev, valid = env_an.analyze(frame)
        dets = det.detect(frame, gray, prev, valid, mask, env)
        tracks = tracker.update(frame, gray, prev, mask, dets, det, dt=0.05)

        if 4 <= i <= 24:
            visible_frames += 1
            active = [t for t in tracks if t.state == TrackState.CONFIRMED]
            if active:
                tracked_visible_frames += 1
                tracked_id = active[0].track_id
        elif 25 <= i <= 28:
            if any(t.state == TrackState.COASTING for t in tracks):
                saw_coasting = True
        elif 29 <= i <= 36:
            if any(
                t.state == TrackState.CONFIRMED and (tracked_id is None or t.track_id == tracked_id)
                for t in tracks
            ):
                saw_reacquired = True
        elif i >= 37:
            if any(t.state == TrackState.LOST for t in tracks) or tracker.recently_lost_ids:
                saw_lost = True

    assert tracked_visible_frames / max(1, visible_frames) >= 0.85
    assert saw_coasting is True
    assert saw_reacquired is True
    assert saw_lost is True


def test_click_to_lock_and_night_nav_light_tracking() -> None:
    """Manual Click-to-Lock tracks a target via NCC correlation even in dark night scenes."""
    vcfg = VisualConfig()
    tcfg = TrackerConfig()
    env_an = VisualEnvironmentAnalyzer(vcfg)
    det = VisualDetector(vcfg)
    tracker = MultiTargetTracker(tcfg)
    mask = env_an.build_exclusion_mask(vcfg.process_width, vcfg.process_height, [])

    frame0 = render_sky_frame(target_xy=(200.0, 140.0), target_radius=8, night_mode=True)
    _, gray0, _, _ = env_an.analyze(frame0)
    locked = tracker.lock_target(gray0, (188.0, 128.0, 24.0, 24.0))
    assert locked.source == "MANUAL_LOCK"
    assert locked.state == TrackState.CONFIRMED

    # Move target across 12 night frames and verify manual lock follows closely
    last_center = (200.0, 140.0)
    for step in range(1, 13):
        tx = 200.0 + step * 6.0
        ty = 140.0 - step * 2.0
        frame = render_sky_frame(target_xy=(tx, ty), target_radius=8, night_mode=True)
        env, gray, prev, valid = env_an.analyze(frame)
        dets = det.detect(frame, gray, prev, valid, mask, env)
        tracks = tracker.update(frame, gray, prev, mask, dets, det, dt=0.05)
        lock_tracks = [t for t in tracks if t.source == "MANUAL_LOCK"]
        assert lock_tracks
        last_center = (
            lock_tracks[0].bbox[0] + lock_tracks[0].bbox[2] * 0.5,
            lock_tracks[0].bbox[1] + lock_tracks[0].bbox[3] * 0.5,
        )

    assert math.hypot(last_center[0] - 272.0, last_center[1] - 116.0) < 25.0
    assert tracker.clear_lock() == 1
