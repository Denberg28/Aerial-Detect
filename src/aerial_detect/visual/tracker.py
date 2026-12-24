"""Robust CPU multi-target tracker combining Kalman filtering, NCC template matching,
blind-track ROI rescue, anti-swap crossing coasting, and click-to-lock selection.

Inspired by punklabs-ai/womprat (speed-gated distance association, ROI rescue) and
Deneb Systems Sky Tracker (correlation verification, honest COASTING/LOST states).
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Sequence

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from aerial_detect.config import TrackerConfig
from aerial_detect.models import (
    ExclusionZone,
    TrackInfo,
    TrackState,
    VisualDetection,
    VisualEnvironment,
)
from aerial_detect.visual.detector import VisualDetector


# Visual — Constant-velocity 2D Kalman filter for small aerial targets
class _KalmanBox:
    """4-state [cx, cy, vx, vy] linear Kalman filter with smoothed box size."""

    def __init__(
        self,
        bbox: tuple[float, float, float, float],
        q_pos: float,
        q_vel: float,
        r_meas: float,
    ) -> None:
        x, y, w, h = bbox
        self.state = np.array([x + w * 0.5, y + h * 0.5, 0.0, 0.0], dtype=np.float64)
        self.P = np.diag([10.0, 10.0, 40.0, 40.0])
        self.q_pos = q_pos
        self.q_vel = q_vel
        self.R = np.diag([r_meas, r_meas])
        self.H = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
        self.w = max(8.0, float(w))
        self.h = max(8.0, float(h))

    def predict(self, dt: float) -> tuple[float, float]:
        dt_c = max(1e-3, min(dt, 0.5))
        F = np.array(
            [
                [1.0, 0.0, dt_c, 0.0],
                [0.0, 1.0, 0.0, dt_c],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        Q = np.diag([self.q_pos * dt_c, self.q_pos * dt_c, self.q_vel * dt_c, self.q_vel * dt_c])
        self.state = F @ self.state
        self.P = F @ self.P @ F.T + Q
        return float(self.state[0]), float(self.state[1])

    def update(self, bbox: tuple[float, float, float, float], size_alpha: float = 0.25) -> None:
        x, y, w, h = bbox
        z = np.array([x + w * 0.5, y + h * 0.5], dtype=np.float64)
        y_res = z - self.H @ self.state
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.state = self.state + K @ y_res
        self.P = (np.eye(4) - K @ self.H) @ self.P
        self.w = (1.0 - size_alpha) * self.w + size_alpha * max(8.0, float(w))
        self.h = (1.0 - size_alpha) * self.h + size_alpha * max(8.0, float(h))

    @property
    def center(self) -> tuple[float, float]:
        return float(self.state[0]), float(self.state[1])

    @property
    def velocity(self) -> tuple[float, float]:
        return float(self.state[2]), float(self.state[3])

    @property
    def bbox(self) -> tuple[float, float, float, float]:
        cx, cy = self.center
        return (cx - self.w * 0.5, cy - self.h * 0.5, self.w, self.h)


class _Track:
    def __init__(
        self,
        track_id: int,
        bbox: tuple[float, float, float, float],
        confidence: float,
        source: str,
        cfg: TrackerConfig,
        template: np.ndarray | None,
    ) -> None:
        self.track_id = track_id
        self.source = source
        self.kf = _KalmanBox(bbox, cfg.kalman_q_pos, cfg.kalman_q_vel, cfg.kalman_r_meas)
        self.state = TrackState.CONFIRMED if source == "MANUAL_LOCK" else TrackState.TENTATIVE
        self.confidence = confidence
        self.ncc_score = 1.0 if template is not None else 0.0
        self.age_frames = 1
        self.hits = cfg.n_init_hits if source == "MANUAL_LOCK" else 1
        self.misses = 0
        self.template: np.ndarray | None = template
        self.trail: deque[tuple[float, float]] = deque(maxlen=cfg.trail_length)
        self.trail.append(self.kf.center)
        self.aspect_history: deque[float] = deque(maxlen=15)
        self.aspect_history.append(self.kf.w / max(self.kf.h, 1.0))
        self.kinematic_score: float = 0.55
        self.class_hint: str = "UNKNOWN"


# Visual — Multi-target tracker with NCC correlation, ROI rescue, and Click-to-Lock
class MultiTargetTracker:
    """Maintains persistent identities across motion, occlusion, and manual lock."""

    def __init__(self, cfg: TrackerConfig) -> None:
        self.cfg = cfg
        self._tracks: list[_Track] = []
        self._next_id = 1
        self._last_lost_events: list[int] = []

    def reset(self) -> None:
        self._tracks.clear()
        self._next_id = 1
        self._last_lost_events.clear()

    @property
    def recently_lost_ids(self) -> list[int]:
        return list(self._last_lost_events)

    def lock_target(
        self, frame_gray: np.ndarray, bbox: tuple[float, float, float, float]
    ) -> TrackInfo:
        """Manually lock onto a user-selected bounding box (Sky Tracker / Womprat style)."""
        h, w = frame_gray.shape[:2]
        x, y, bw, bh = bbox
        x = max(0.0, min(float(w - 8), float(x)))
        y = max(0.0, min(float(h - 8), float(y)))
        bw = max(10.0, min(float(w) - x, float(bw)))
        bh = max(10.0, min(float(h) - y, float(bh)))

        # Replace any previous manual lock so operator focus stays unambiguous
        self._tracks = [t for t in self._tracks if t.source != "MANUAL_LOCK"]
        clamped = (x, y, bw, bh)
        tpl = _extract_patch(frame_gray, clamped)
        track = _Track(
            track_id=self._next_id,
            bbox=clamped,
            confidence=0.95,
            source="MANUAL_LOCK",
            cfg=self.cfg,
            template=tpl,
        )
        self._next_id += 1
        self._tracks.append(track)
        return self._to_info(track, w, h)

    def clear_lock(self) -> int:
        before = len(self._tracks)
        self._tracks = [t for t in self._tracks if t.source != "MANUAL_LOCK"]
        return before - len(self._tracks)

    def update(
        self,
        frame_bgr: np.ndarray,
        gray: np.ndarray,
        aligned_prev_gray: np.ndarray | None,
        exclusion_mask: np.ndarray,
        detections: Sequence[VisualDetection],
        detector: VisualDetector | None,
        dt: float = 1.0 / 20.0,
    ) -> list[TrackInfo]:
        """Advance all tracks by one frame, performing association, NCC, and ROI rescue."""
        h, w = gray.shape[:2]
        self._last_lost_events = []

        # 1. Predict all existing tracks
        for trk in self._tracks:
            trk.kf.predict(dt)
            trk.age_frames += 1

        # 2. Identify crossing pairs that should coast if detections become ambiguous
        crossing_ids = self._find_crossing_tracks()

        # 3. Speed-gated center-distance Hungarian association
        matched_tracks: set[int] = set()
        matched_dets: set[int] = set()
        dets = list(detections)

        if self._tracks and dets:
            cost = np.full((len(self._tracks), len(dets)), 1e6, dtype=np.float64)
            for ti, trk in enumerate(self._tracks):
                px, py = trk.kf.center
                vx, vy = trk.kf.velocity
                speed_step = math.hypot(vx, vy) * dt
                gate = self.cfg.dist_gate_px + speed_step * self.cfg.speed_gate_mult
                if trk.track_id in crossing_ids:
                    gate = min(gate, self.cfg.crossing_coast_px)
                for di, det in enumerate(dets):
                    dist = math.hypot(det.cx - px, det.cy - py)
                    if dist <= gate:
                        cost[ti, di] = dist

            row_idx, col_idx = linear_sum_assignment(cost)
            for ti, di in zip(row_idx, col_idx, strict=True):
                if cost[ti, di] < 1e5:
                    trk = self._tracks[ti]
                    det = dets[di]
                    # Verify appearance if crossing to avoid ID swap
                    if trk.track_id in crossing_ids and trk.template is not None:
                        cand_patch = _extract_patch(gray, det.bbox)
                        if (
                            cand_patch is not None
                            and _patch_ncc(trk.template, cand_patch) < self.cfg.ncc_min_score
                        ):
                            continue
                    self._apply_measurement(trk, det.bbox, det.confidence, gray, update_tpl=True)
                    matched_tracks.add(ti)
                    matched_dets.add(di)

        # 4. For unmatched CONFIRMED / COASTING / MANUAL_LOCK tracks:
        #    try NCC template correlation first (Sky Tracker), then ROI rescue (Womprat)
        for ti, trk in enumerate(self._tracks):
            if ti in matched_tracks:
                continue

            recovered = False
            if (
                trk.state in {TrackState.CONFIRMED, TrackState.COASTING}
                and trk.template is not None
            ):
                ncc_bbox, ncc_score = _search_template(
                    gray=gray,
                    template=trk.template,
                    pred_bbox=trk.kf.bbox,
                    search_pad=self.cfg.ncc_search_pad_px,
                    min_score=self.cfg.ncc_min_score,
                )
                if ncc_bbox is not None:
                    # Reject template matches inside exclusion zones
                    cx = int(np.clip(ncc_bbox[0] + ncc_bbox[2] * 0.5, 0, w - 1))
                    cy = int(np.clip(ncc_bbox[1] + ncc_bbox[3] * 0.5, 0, h - 1))
                    if exclusion_mask[cy, cx] > 0:
                        trk.ncc_score = ncc_score
                        self._apply_measurement(
                            trk,
                            ncc_bbox,
                            confidence=max(0.55, ncc_score),
                            gray=gray,
                            update_tpl=ncc_score >= 0.78,
                        )
                        recovered = True

            if (
                not recovered
                and self.cfg.enable_lk_flow_assist
                and aligned_prev_gray is not None
                and trk.template is not None
                and trk.state in {TrackState.CONFIRMED, TrackState.COASTING}
            ):
                lk_bbox, lk_ncc = _lk_flow_step(
                    prev_gray=aligned_prev_gray,
                    gray=gray,
                    prev_bbox=trk.kf.bbox,
                    template=trk.template,
                    min_ncc=max(0.68, self.cfg.ncc_min_score),
                )
                if lk_bbox is not None:
                    cx = int(np.clip(lk_bbox[0] + lk_bbox[2] * 0.5, 0, w - 1))
                    cy = int(np.clip(lk_bbox[1] + lk_bbox[3] * 0.5, 0, h - 1))
                    if exclusion_mask[cy, cx] > 0:
                        trk.ncc_score = lk_ncc
                        self._apply_measurement(
                            trk,
                            lk_bbox,
                            confidence=max(0.58, lk_ncc),
                            gray=gray,
                            update_tpl=False,
                        )
                        recovered = True

            if (
                not recovered
                and self.cfg.enable_roi_rescue
                and detector is not None
                and trk.state in {TrackState.CONFIRMED, TrackState.COASTING}
            ):
                bx, by, bw, bh = trk.kf.bbox
                pad = self.cfg.ncc_search_pad_px
                roi = (int(bx - pad), int(by - pad), int(bw + 2 * pad), int(bh + 2 * pad))
                rescue_dets = detector.detect_in_roi(
                    frame_bgr, gray, aligned_prev_gray, exclusion_mask, roi
                )
                if rescue_dets:
                    px, py = trk.kf.center
                    best = min(rescue_dets, key=lambda d: math.hypot(d.cx - px, d.cy - py))
                    if math.hypot(best.cx - px, best.cy - py) <= self.cfg.dist_gate_px * 1.4:
                        self._apply_measurement(
                            trk, best.bbox, best.confidence, gray, update_tpl=False
                        )
                        recovered = True

            if not recovered:
                trk.misses += 1
                trk.ncc_score *= 0.85
                trk.confidence = max(0.1, trk.confidence * 0.90)
                if trk.state in {TrackState.CONFIRMED, TrackState.COASTING}:
                    if trk.misses > self.cfg.max_coast_frames or _out_of_frame(trk.kf.center, w, h):
                        trk.state = TrackState.LOST
                        self._last_lost_events.append(trk.track_id)
                    else:
                        trk.state = TrackState.COASTING
                        trk.trail.append(trk.kf.center)
                else:
                    # Unconfirmed tentative tracks drop quickly on miss
                    if trk.misses >= 2:
                        trk.state = TrackState.LOST

        # 5. Spawn new TENTATIVE tracks from unmatched detections
        for di, det in enumerate(dets):
            if di in matched_dets:
                continue
            tpl = _extract_patch(gray, det.bbox)
            trk = _Track(
                track_id=self._next_id,
                bbox=det.bbox,
                confidence=det.confidence,
                source="AUTO",
                cfg=self.cfg,
                template=tpl,
            )
            self._next_id += 1
            self._tracks.append(trk)

        # 6. Collect snapshots (include newly LOST tracks once so observers see the LOST state)
        output = [
            self._to_info(t, w, h)
            for t in self._tracks
            if t.state != TrackState.TENTATIVE or t.hits >= 2
        ]
        # Prune LOST tracks after reporting
        self._tracks = [t for t in self._tracks if t.state != TrackState.LOST]
        return output

    def _apply_measurement(
        self,
        trk: _Track,
        bbox: tuple[float, float, float, float],
        confidence: float,
        gray: np.ndarray,
        update_tpl: bool,
    ) -> None:
        trk.kf.update(bbox)
        trk.hits += 1
        trk.misses = 0
        trk.confidence = float(np.clip(0.6 * trk.confidence + 0.4 * confidence, 0.1, 1.0))
        trk.trail.append(trk.kf.center)
        trk.aspect_history.append(bbox[2] / max(bbox[3], 1.0))
        trk.kinematic_score, trk.class_hint = classify_track_kinematics(
            list(trk.trail), list(trk.aspect_history)
        )

        if trk.state == TrackState.TENTATIVE and trk.hits >= self.cfg.n_init_hits:
            trk.state = TrackState.CONFIRMED
        elif trk.state == TrackState.COASTING:
            trk.state = TrackState.CONFIRMED

        if update_tpl:
            new_patch = _extract_patch(gray, trk.kf.bbox)
            if new_patch is not None:
                if trk.template is None or trk.template.shape != new_patch.shape:
                    trk.template = new_patch
                else:
                    # Slow template blend keeps appearance fresh without drifting onto background
                    trk.template = (0.85 * trk.template + 0.15 * new_patch).astype(np.float32)
                trk.ncc_score = max(trk.ncc_score, _patch_ncc(trk.template, new_patch))

    def _find_crossing_tracks(self) -> set[int]:
        crossing: set[int] = set()
        confirmed = [
            t for t in self._tracks if t.state in {TrackState.CONFIRMED, TrackState.COASTING}
        ]
        for i in range(len(confirmed)):
            for j in range(i + 1, len(confirmed)):
                c1 = confirmed[i].kf.center
                c2 = confirmed[j].kf.center
                if math.hypot(c1[0] - c2[0], c1[1] - c2[1]) < self.cfg.crossing_coast_px * 2.0:
                    crossing.add(confirmed[i].track_id)
                    crossing.add(confirmed[j].track_id)
        return crossing

    def _to_info(self, trk: _Track, frame_w: int, frame_h: int) -> TrackInfo:
        cx, cy = trk.kf.center
        return TrackInfo(
            track_id=trk.track_id,
            state=trk.state,
            source=trk.source,
            bbox=trk.kf.bbox,
            norm_center=(cx / max(frame_w, 1), cy / max(frame_h, 1)),
            velocity_px_s=trk.kf.velocity,
            confidence=trk.confidence,
            ncc_score=trk.ncc_score,
            age_frames=trk.age_frames,
            hits=trk.hits,
            misses=trk.misses,
            kinematic_score=trk.kinematic_score,
            class_hint=trk.class_hint,
            trail=list(trk.trail),
        )


def _extract_patch(gray: np.ndarray, bbox: tuple[float, float, float, float]) -> np.ndarray | None:
    h, w = gray.shape[:2]
    x, y, bw, bh = bbox
    x0 = max(0, int(round(x)))
    y0 = max(0, int(round(y)))
    x1 = min(w, int(round(x + bw)))
    y1 = min(h, int(round(y + bh)))
    if (x1 - x0) < 6 or (y1 - y0) < 6:
        return None
    patch = gray[y0:y1, x0:x1]
    resized = cv2.resize(patch, (20, 20), interpolation=cv2.INTER_AREA)
    return resized.astype(np.float32)


def _patch_ncc(a: np.ndarray, b: np.ndarray) -> float:
    a0 = a - float(np.mean(a))
    b0 = b - float(np.mean(b))
    denom = float(np.linalg.norm(a0) * np.linalg.norm(b0))
    if denom < 1e-5:
        return 0.0
    return float(np.clip(np.sum(a0 * b0) / denom, -1.0, 1.0))


def _search_template(
    gray: np.ndarray,
    template: np.ndarray,
    pred_bbox: tuple[float, float, float, float],
    search_pad: int,
    min_score: float,
) -> tuple[tuple[float, float, float, float] | None, float]:
    h, w = gray.shape[:2]
    px, py, bw, bh = pred_bbox
    tw = max(8, min(48, int(round(bw))))
    th = max(8, min(48, int(round(bh))))
    tpl_scaled = cv2.resize(template, (tw, th), interpolation=cv2.INTER_AREA).astype(np.float32)
    tpl_std = float(np.std(tpl_scaled))
    if tpl_std < 3.0:
        return None, 0.0

    sx0 = max(0, int(round(px)) - search_pad)
    sy0 = max(0, int(round(py)) - search_pad)
    sx1 = min(w, int(round(px + tw)) + search_pad)
    sy1 = min(h, int(round(py + th)) + search_pad)
    if (sx1 - sx0) <= tw + 2 or (sy1 - sy0) <= th + 2:
        return None, 0.0

    roi = gray[sy0:sy1, sx0:sx1].astype(np.float32)
    res = cv2.matchTemplate(roi, tpl_scaled, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, max_loc = cv2.minMaxLoc(res)
    score = float(max_val)
    if score < min_score:
        return None, score

    # Guard against scale-invariant NCC locking onto flat sky gradients or soft cloud edges
    mx, my = max_loc
    matched_patch = roi[my : my + th, mx : mx + tw]
    patch_std = float(np.std(matched_patch))
    if patch_std < max(5.0, 0.45 * tpl_std) or patch_std > 2.2 * tpl_std:
        return None, 0.0

    found_x = float(sx0 + mx)
    found_y = float(sy0 + my)
    return (found_x, found_y, float(tw), float(th)), score


def classify_track_kinematics(
    trail: Sequence[tuple[float, float]],
    aspect_history: Sequence[float],
) -> tuple[float, str]:
    """Classify track trajectory kinematics into DRONE_LIKE, HOVERING, ERRATIC_BIO, or UNKNOWN.

    Drones fly on smooth trajectories (high path straightness, low turn jitter, stable
    bounding-box aspect ratio) or hold tight hovers; flapping birds oscillate erratically.
    """
    pts = list(trail[-14:])
    if len(pts) < 5:
        return 0.55, "UNKNOWN"

    deltas = [(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1]) for i in range(len(pts) - 1)]
    step_lens = [math.hypot(dx, dy) for dx, dy in deltas]
    path_len = sum(step_lens)
    net_disp = math.hypot(pts[-1][0] - pts[0][0], pts[-1][1] - pts[0][1])
    mean_step = path_len / max(len(step_lens), 1)

    # Tight stationary hover in open sky is strongly indicative of a multirotor
    if mean_step < 1.8 and net_disp < 12.0 and len(pts) >= 6:
        return 0.86, "HOVERING"

    straightness = net_disp / max(path_len, 1e-3)

    # Mean turning angle between consecutive movement vectors
    turns: list[float] = []
    for i in range(len(deltas) - 1):
        d1, d2 = deltas[i], deltas[i + 1]
        m1, m2 = step_lens[i], step_lens[i + 1]
        if m1 < 1.0 or m2 < 1.0:
            continue
        cos_a = max(-1.0, min(1.0, (d1[0] * d2[0] + d1[1] * d2[1]) / (m1 * m2)))
        turns.append(math.acos(cos_a))
    mean_turn = float(np.mean(turns)) if turns else 0.0

    aspect_cv = 0.0
    if len(aspect_history) >= 5:
        arr = np.asarray(aspect_history[-12:], dtype=np.float64)
        aspect_cv = float(np.std(arr) / max(float(np.mean(arr)), 0.1))

    smooth_term = float(np.clip((straightness - 0.35) / 0.60, 0.0, 1.0))
    turn_term = float(np.clip(1.0 - (mean_turn / 1.4), 0.0, 1.0))
    aspect_term = float(np.clip(1.0 - (aspect_cv / 0.45), 0.0, 1.0))
    score = float(np.clip(0.45 * smooth_term + 0.35 * turn_term + 0.20 * aspect_term, 0.05, 0.98))

    if straightness < 0.62 or mean_turn > 0.72 or aspect_cv > 0.35:
        return min(score, 0.45), "ERRATIC_BIO"
    if score >= 0.68:
        return score, "DRONE_LIKE"
    return score, "UNKNOWN"


def _lk_flow_step(
    prev_gray: np.ndarray,
    gray: np.ndarray,
    prev_bbox: tuple[float, float, float, float],
    template: np.ndarray,
    min_ncc: float,
) -> tuple[tuple[float, float, float, float] | None, float]:
    """Track a slow or hovering confirmed target using sparse Lucas-Kanade optical flow."""
    h, w = gray.shape[:2]
    px, py, bw, bh = prev_bbox
    cx, cy = px + bw * 0.5, py + bh * 0.5
    if cx < 8 or cy < 8 or cx > w - 8 or cy > h - 8:
        return None, 0.0

    # 5-point cross centered on the target
    dx = max(2.0, bw * 0.22)
    dy = max(2.0, bh * 0.22)
    p0 = np.array(
        [[[cx, cy]], [[cx - dx, cy]], [[cx + dx, cy]], [[cx, cy - dy]], [[cx, cy + dy]]],
        dtype=np.float32,
    )
    p1, status, _ = cv2.calcOpticalFlowPyrLK(
        prev_gray,
        gray,
        p0,
        None,
        winSize=(15, 15),
        maxLevel=2,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03),
    )
    if p1 is None or status is None:
        return None, 0.0
    valid = status.reshape(-1) == 1
    if int(np.sum(valid)) < 3:
        return None, 0.0

    shifts = (p1.reshape(-1, 2) - p0.reshape(-1, 2))[valid]
    med_dx = float(np.median(shifts[:, 0]))
    med_dy = float(np.median(shifts[:, 1]))
    if math.hypot(med_dx, med_dy) > 22.0:
        return None, 0.0

    cand_bbox = (px + med_dx, py + med_dy, bw, bh)
    cand_patch = _extract_patch(gray, cand_bbox)
    if cand_patch is None:
        return None, 0.0
    tpl_std = float(np.std(template))
    patch_std = float(np.std(cand_patch))
    if patch_std < max(5.0, 0.45 * tpl_std) or patch_std > 2.2 * tpl_std:
        return None, 0.0

    ncc = _patch_ncc(template, cand_patch)
    if ncc < min_ncc:
        return None, ncc
    return cand_bbox, ncc


def _out_of_frame(center: tuple[float, float], w: int, h: int) -> bool:
    margin = 16.0
    return (
        center[0] < -margin
        or center[1] < -margin
        or center[0] > w + margin
        or center[1] > h + margin
    )


# Visual — Tactical frame overlay renderer for live dashboard MJPEG stream
def annotate_frame(
    frame_bgr: np.ndarray,
    tracks: Sequence[TrackInfo],
    exclusion_zones: Sequence[ExclusionZone],
    env: VisualEnvironment | None,
    alert_level: str,
) -> np.ndarray:
    """Draw horizon guide, exclusion zones, track boxes, trails, and HUD badges."""
    canvas = frame_bgr.copy()
    h, w = canvas.shape[:2]

    # Subtle estimated horizon line separating sky prior from ground clutter zone
    if env is not None and 0.25 < env.horizon_ratio < 0.91:
        hy = int(env.horizon_ratio * h)
        for x_dash in range(0, w, 18):
            cv2.line(canvas, (x_dash, hy), (min(w - 1, x_dash + 9), hy), (95, 115, 130), 1)

    # Exclusion zones (translucent dark-red hatched overlay)
    if exclusion_zones:
        overlay = canvas.copy()
        for zone in exclusion_zones:
            cz = zone.clamped()
            x0, y0 = int(cz.x * w), int(cz.y * h)
            x1, y1 = int((cz.x + cz.w) * w), int((cz.y + cz.h) * h)
            cv2.rectangle(overlay, (x0, y0), (x1, y1), (45, 45, 130), -1)
            cv2.rectangle(canvas, (x0, y0), (x1, y1), (80, 90, 220), 1)
            cv2.putText(
                canvas,
                f"EXCL: {zone.label}",
                (x0 + 4, min(h - 6, y0 + 14)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                (160, 175, 255),
                1,
                cv2.LINE_AA,
            )
        cv2.addWeighted(overlay, 0.25, canvas, 0.75, 0, canvas)

    # Track bounding boxes, corner reticles, velocity vectors, and trails
    state_colors = {
        TrackState.CONFIRMED: (90, 230, 120),  # emerald BGR
        TrackState.COASTING: (60, 195, 255),  # amber BGR
        TrackState.TENTATIVE: (180, 180, 180),  # slate BGR
        TrackState.LOST: (80, 80, 240),  # red BGR
    }
    for trk in tracks:
        color = (
            (255, 220, 60)
            if trk.source == "MANUAL_LOCK"
            else state_colors.get(trk.state, (200, 200, 200))
        )
        bx, by, bw, bh = trk.bbox
        x0, y0, x1, y1 = int(bx), int(by), int(bx + bw), int(by + bh)
        thickness = 2 if trk.state in {TrackState.CONFIRMED, TrackState.COASTING} else 1
        cv2.rectangle(canvas, (x0, y0), (x1, y1), color, thickness)

        # Trajectory trail
        if len(trk.trail) >= 2:
            pts = np.array([[int(p[0]), int(p[1])] for p in trk.trail], dtype=np.int32)
            cv2.polylines(canvas, [pts], False, color, 1, cv2.LINE_AA)

        tag = "LOCK" if trk.source == "MANUAL_LOCK" else f"T{trk.track_id}"
        hint = f" [{trk.class_hint}]" if trk.class_hint != "UNKNOWN" else ""
        label = f"{tag} {trk.state.value}{hint} {int(trk.confidence * 100)}%"
        cv2.putText(
            canvas,
            label,
            (max(4, x0), max(14, y0 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            color,
            1,
            cv2.LINE_AA,
        )

    # Top-left compact HUD banner
    hud_color = (90, 230, 120)
    if alert_level == "FUSED_CONFIRMED":
        hud_color = (70, 85, 255)
    elif alert_level in {"ACOUSTIC_CUE", "VISUAL_TRACK"}:
        hud_color = (60, 195, 255)

    env_text = ""
    if env is not None:
        shake_tag = " [SHAKE SUPPRESSED]" if env.shake_suppressed else ""
        env_text = f" | {env.lighting.value} | SHAKE {env.camera_shake_px:.1f}px{shake_tag}"
    cv2.rectangle(canvas, (0, 0), (w, 24), (15, 20, 28), -1)
    cv2.putText(
        canvas,
        f"AERIAL DETECT | {alert_level}{env_text}",
        (8, 16),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        hud_color,
        1,
        cv2.LINE_AA,
    )
    return canvas
