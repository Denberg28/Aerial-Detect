"""CPU-only small-target visual detector (top-hat contrast + stabilized motion).

Inspired by punklabs-ai/womprat: combines dual morphological top-hat/black-hat
local contrast (captures dark drones on bright sky and bright nav-lights on night
sky) with camera-stabilized frame differencing and MAD adaptive thresholding.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from aerial_detect.config import VisualConfig
from aerial_detect.models import SceneLighting, VisualDetection, VisualEnvironment


# Visual — Classical CPU blob detector with MAD adaptive thresholding & ROI rescue
class VisualDetector:
    """Detects candidate small moving aerial targets without a GPU."""

    def __init__(self, cfg: VisualConfig) -> None:
        self.cfg = cfg
        k = cfg.tophat_kernel_px if cfg.tophat_kernel_px % 2 == 1 else cfg.tophat_kernel_px + 1
        # Separable MORPH_RECT runs ~10x faster than MORPH_ELLIPSE on CPU while preserving recall
        self._tophat_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
        self._open_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        self._dilate_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))

    def detect(
        self,
        frame_bgr: np.ndarray,
        gray: np.ndarray,
        aligned_prev_gray: np.ndarray | None,
        valid_mask: np.ndarray,
        exclusion_mask: np.ndarray,
        env: VisualEnvironment,
        acoustic_cue_active: bool = False,
    ) -> list[VisualDetection]:
        """Run full-frame stabilized motion + morphological contrast detection."""
        if env.shake_suppressed or aligned_prev_gray is None:
            return []

        combined_mask = cv2.bitwise_and(valid_mask, exclusion_mask)

        # 1. Camera-stabilized motion response
        motion = cv2.absdiff(gray, aligned_prev_gray)
        motion = cv2.GaussianBlur(motion, (3, 3), 0)

        # 2. Local small-target contrast (dark-on-sky black-hat + bright-on-night white top-hat)
        bright_src = np.max(frame_bgr, axis=2) if env.lighting == SceneLighting.NIGHT else gray
        white_th = cv2.morphologyEx(bright_src, cv2.MORPH_TOPHAT, self._tophat_kernel)
        black_th = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, self._tophat_kernel)
        contrast = np.maximum(white_th, black_th)

        # Fuse motion and contrast: moving small high-contrast targets stand out sharply
        # When acoustic cue is active, lower threshold slightly (12%) for faster visual lock
        cue_scale = 0.88 if acoustic_cue_active else 1.0
        clutter_penalty = 1.25 if env.clutter_index > self.cfg.high_clutter_edge_ratio else 1.0

        motion_thresh = max(self.cfg.motion_threshold * cue_scale * clutter_penalty, 8.0)
        motion_bin = (motion >= motion_thresh).astype(np.uint8) * 255
        motion_bin = cv2.bitwise_and(motion_bin, combined_mask)
        motion_bin = cv2.dilate(motion_bin, self._dilate_kernel, iterations=1)
        motion_bin = cv2.bitwise_and(motion_bin, combined_mask)

        # MAD adaptive threshold on 2x2 strided contrast (4x faster on CPU, robust to clouds/HUD)
        sub_contrast = contrast[::2, ::2]
        sub_mask = combined_mask[::2, ::2]
        active_vals = sub_contrast[sub_mask > 0]
        if active_vals.size == 0:
            return []
        med = float(np.median(active_vals))
        mad = float(np.median(np.abs(active_vals.astype(np.float32) - med)))
        robust_std = max(1.4826 * mad, 2.0)
        contrast_thresh = max(
            self.cfg.abs_contrast_floor * cue_scale,
            med + self.cfg.mad_k * robust_std * cue_scale,
        )
        contrast_bin = (contrast >= contrast_thresh).astype(np.uint8) * 255
        contrast_bin = cv2.bitwise_and(contrast_bin, combined_mask)

        # A candidate must show stabilized motion AND either local contrast or strong motion
        strong_motion = (motion >= motion_thresh * 1.65).astype(np.uint8) * 255
        strong_motion = cv2.bitwise_and(strong_motion, combined_mask)
        candidate_bin = cv2.bitwise_or(
            cv2.bitwise_and(motion_bin, contrast_bin),
            strong_motion,
        )
        candidate_bin = cv2.morphologyEx(candidate_bin, cv2.MORPH_OPEN, self._open_kernel)

        score_map = 0.55 * motion.astype(np.float32) + 0.45 * contrast.astype(np.float32)
        horizon_y = env.horizon_ratio * float(gray.shape[0]) if self.cfg.auto_sky_prior else None
        return self._extract_candidates(
            binary_mask=candidate_bin,
            score_map=score_map,
            min_area=self.cfg.min_blob_area_px,
            max_area=self.cfg.max_blob_area_px,
            max_aspect=self.cfg.max_aspect_ratio,
            min_extent=self.cfg.min_extent,
            top_k=self.cfg.top_k_detections,
            source="AUTO",
            horizon_y=horizon_y,
        )

    def detect_in_roi(
        self,
        frame_bgr: np.ndarray,
        gray: np.ndarray,
        aligned_prev_gray: np.ndarray | None,
        exclusion_mask: np.ndarray,
        roi_xywh: tuple[int, int, int, int],
    ) -> list[VisualDetection]:
        """Womprat-inspired relaxed local ROI rescue for a confirmed track that went blind."""
        if aligned_prev_gray is None:
            return []
        h, w = gray.shape[:2]
        rx, ry, rw, rh = roi_xywh
        x0 = max(0, int(rx))
        y0 = max(0, int(ry))
        x1 = min(w, int(rx + rw))
        y1 = min(h, int(ry + rh))
        if (x1 - x0) < 12 or (y1 - y0) < 12:
            return []

        roi_gray = gray[y0:y1, x0:x1]
        roi_prev = aligned_prev_gray[y0:y1, x0:x1]
        roi_bgr = frame_bgr[y0:y1, x0:x1]
        roi_excl = exclusion_mask[y0:y1, x0:x1]

        motion = cv2.absdiff(roi_gray, roi_prev)
        max_chan = np.max(roi_bgr, axis=2)
        small_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
        contrast = np.maximum(
            cv2.morphologyEx(max_chan, cv2.MORPH_TOPHAT, small_k),
            cv2.morphologyEx(roi_gray, cv2.MORPH_BLACKHAT, small_k),
        )
        score_map = 0.6 * motion.astype(np.float32) + 0.4 * contrast.astype(np.float32)
        relaxed_floor = max(self.cfg.motion_threshold * 0.65, 9.0)
        binary = ((score_map >= relaxed_floor) & (roi_excl > 0)).astype(np.uint8) * 255

        local_dets = self._extract_candidates(
            binary_mask=binary,
            score_map=score_map,
            min_area=max(8.0, self.cfg.min_blob_area_px * 0.65),
            max_area=self.cfg.max_blob_area_px * 1.5,
            max_aspect=max(self.cfg.max_aspect_ratio, 6.0),
            min_extent=0.10,
            top_k=2,
            source="RESCUE",
            offset_xy=(float(x0), float(y0)),
        )
        return local_dets

    def _extract_candidates(
        self,
        binary_mask: np.ndarray,
        score_map: np.ndarray,
        min_area: float,
        max_area: float,
        max_aspect: float,
        min_extent: float,
        top_k: int,
        source: str,
        offset_xy: tuple[float, float] = (0.0, 0.0),
        horizon_y: float | None = None,
    ) -> list[VisualDetection]:
        contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        raw: list[VisualDetection] = []
        ox, oy = offset_xy

        for cnt in contours:
            area = float(cv2.contourArea(cnt))
            if area < min_area or area > max_area:
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            if bw <= 0 or bh <= 0:
                continue
            aspect = max(bw / bh, bh / bw)
            if aspect > max_aspect:
                continue
            extent = area / float(bw * bh)
            if extent < min_extent:
                continue

            patch_score = score_map[y : y + bh, x : x + bw]
            peak_val = float(np.max(patch_score)) if patch_score.size else 0.0
            conf = float(np.clip(peak_val / 75.0, 0.15, 1.0))

            # Pad tiny detections slightly so NCC templates have usable context
            pad = 3
            gx = ox + x - pad
            gy = oy + y - pad
            gw = float(bw + 2 * pad)
            gh = float(bh + 2 * pad)
            cy = gy + gh * 0.5
            if horizon_y is not None and cy > horizon_y:
                conf = max(0.15, conf * self.cfg.ground_confidence_scale)
            raw.append(
                VisualDetection(
                    bbox=(gx, gy, gw, gh),
                    cx=gx + gw * 0.5,
                    cy=cy,
                    area=area,
                    confidence=conf,
                    source=source,
                )
            )

        # Center-distance NMS to merge fragmented detections of a single rotorcraft
        raw.sort(key=lambda d: d.confidence, reverse=True)
        kept: list[VisualDetection] = []
        for det in raw:
            too_close = False
            for prev in kept:
                min_sep = max(
                    14.0, 0.5 * (max(det.bbox[2], det.bbox[3]) + max(prev.bbox[2], prev.bbox[3]))
                )
                if math.hypot(det.cx - prev.cx, det.cy - prev.cy) < min_sep:
                    too_close = True
                    break
            if not too_close:
                kept.append(det)
                if len(kept) >= top_k:
                    break
        return kept
