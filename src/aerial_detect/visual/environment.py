"""Visual environmental awareness, camera-shake stabilization, and exclusion masking.

Uses fast downscaled phase correlation to measure global camera motion, aligns
the previous frame before motion differencing, suppresses sudden tripod jolts,
classifies scene lighting/clutter, and applies operator-defined exclusion masks.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import cv2
import numpy as np

from aerial_detect.config import VisualConfig
from aerial_detect.models import ExclusionZone, SceneLighting, VisualEnvironment


# Visual — Scene environment analyzer and global camera-motion compensator
class VisualEnvironmentAnalyzer:
    """Computes scene awareness metrics and stabilized previous-frame alignment."""

    def __init__(self, cfg: VisualConfig) -> None:
        self.cfg = cfg
        self._prev_gray: np.ndarray | None = None
        self._prev_small: np.ndarray | None = None
        self._hann: np.ndarray | None = None

    def reset(self) -> None:
        self._prev_gray = None
        self._prev_small = None

    def prepare_frame(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Resize incoming BGR frame to authoritative processing dimensions."""
        h, w = frame_bgr.shape[:2]
        if w == self.cfg.process_width and h == self.cfg.process_height:
            return frame_bgr
        return cv2.resize(
            frame_bgr,
            (self.cfg.process_width, self.cfg.process_height),
            interpolation=cv2.INTER_AREA,
        )

    def build_exclusion_mask(
        self,
        width: int,
        height: int,
        zones: Sequence[ExclusionZone],
    ) -> np.ndarray:
        """Return uint8 binary mask (255 = allowed search area, 0 = excluded)."""
        mask = np.full((height, width), 255, dtype=np.uint8)
        for z in zones:
            cz = z.clamped()
            x0 = int(round(cz.x * width))
            y0 = int(round(cz.y * height))
            x1 = int(round((cz.x + cz.w) * width))
            y1 = int(round((cz.y + cz.h) * height))
            if x1 > x0 and y1 > y0:
                mask[y0:y1, x0:x1] = 0
        return mask

    def analyze(
        self,
        frame_bgr: np.ndarray,
    ) -> tuple[VisualEnvironment, np.ndarray, np.ndarray | None, np.ndarray]:
        """Analyze scene environment and align previous grayscale frame to current frame.

        Returns:
            (env, current_gray, aligned_prev_gray_or_None, valid_overlap_mask)
        """
        h, w = frame_bgr.shape[:2]
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)

        # Scene lighting classification
        mean_luma = float(np.mean(gray))
        std_luma = float(np.std(gray))
        if mean_luma < self.cfg.dark_scene_luma:
            lighting = SceneLighting.NIGHT
        elif std_luma < 32.0:
            lighting = SceneLighting.OVERCAST
        else:
            lighting = SceneLighting.DAYLIGHT

        # Background clutter index measured via downscaled Sobel gradient density
        small_w, small_h = max(64, w // 4), max(36, h // 4)
        small = cv2.resize(gray, (small_w, small_h), interpolation=cv2.INTER_AREA)
        edges = cv2.Canny(small, 45, 120)
        clutter_index = float(np.count_nonzero(edges)) / float(small.size)
        horizon_ratio = _estimate_horizon_ratio(small) if self.cfg.auto_sky_prior else 0.95

        # Global camera motion estimation via phase correlation on Hann-windowed small frame
        shift_x, shift_y = 0.0, 0.0
        shake_px = 0.0
        shake_suppressed = False
        aligned_prev: np.ndarray | None = None
        valid_mask = np.full((h, w), 255, dtype=np.uint8)

        small_f = small.astype(np.float32)
        if self._hann is None or self._hann.shape != small_f.shape:
            self._hann = cv2.createHanningWindow((small_w, small_h), cv2.CV_32F)

        if self._prev_gray is not None and self._prev_gray.shape == gray.shape:
            if self.cfg.stabilize_camera and self._prev_small is not None:
                unwarped_mae = float(np.mean(np.abs(small_f - self._prev_small)))
                (dx_s, dy_s), response = cv2.phaseCorrelate(self._prev_small, small_f, self._hann)
                cand_sx = float(dx_s * (float(w) / float(small_w)))
                cand_sy = float(dy_s * (float(h) / float(small_h)))
                cand_mag = math.hypot(cand_sx, cand_sy)

                # Accept global shift only if warping meaningfully reduces global frame error;
                # this prevents a small moving foreground drone from hijacking stabilization.
                shift_valid = False
                if response > 0.18 and cand_mag > 0.35 and unwarped_mae > 0.45:
                    small_mat = np.array([[1.0, 0.0, dx_s], [0.0, 1.0, dy_s]], dtype=np.float32)
                    warped_small = cv2.warpAffine(
                        self._prev_small,
                        small_mat,
                        (small_w, small_h),
                        flags=cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_REPLICATE,
                    )
                    # Compare interior region to avoid border-fill bias
                    b_x = min(small_w // 4, int(math.ceil(abs(dx_s))) + 2)
                    b_y = min(small_h // 4, int(math.ceil(abs(dy_s))) + 2)
                    warped_mae = float(
                        np.mean(
                            np.abs(
                                small_f[b_y : small_h - b_y, b_x : small_w - b_x]
                                - warped_small[b_y : small_h - b_y, b_x : small_w - b_x]
                            )
                        )
                    )
                    if warped_mae < unwarped_mae * 0.85:
                        shift_valid = True

                if shift_valid:
                    shift_x, shift_y = cand_sx, cand_sy
                    shake_px = cand_mag
                    shake_suppressed = shake_px >= self.cfg.shake_suppress_px
                    mat = np.array(
                        [[1.0, 0.0, shift_x], [0.0, 1.0, shift_y]],
                        dtype=np.float32,
                    )
                    aligned_prev = cv2.warpAffine(
                        self._prev_gray,
                        mat,
                        (w, h),
                        flags=cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_REPLICATE,
                    )
                    # Mask out warped border strips so edge fill never creates false motion
                    pad_x = min(w // 3, int(math.ceil(abs(shift_x))) + 2)
                    pad_y = min(h // 3, int(math.ceil(abs(shift_y))) + 2)
                    if pad_x > 0:
                        valid_mask[:, :pad_x] = 0
                        valid_mask[:, w - pad_x :] = 0
                    if pad_y > 0:
                        valid_mask[:pad_y, :] = 0
                        valid_mask[h - pad_y :, :] = 0
                else:
                    aligned_prev = self._prev_gray
            else:
                aligned_prev = self._prev_gray

        self._prev_gray = gray
        self._prev_small = small_f

        env = VisualEnvironment(
            lighting=lighting,
            mean_luma=round(mean_luma, 1),
            clutter_index=round(clutter_index, 3),
            camera_shake_px=round(shake_px, 2),
            shift_xy=(shift_x, shift_y),
            shake_suppressed=shake_suppressed,
            frame_width=w,
            frame_height=h,
            horizon_ratio=round(horizon_ratio, 3),
        )
        return env, gray, aligned_prev, valid_mask


def _estimate_horizon_ratio(small_gray: np.ndarray) -> float:
    """Estimate normalized sky-to-ground boundary row from vertical luminance transition."""
    sh = small_gray.shape[0]
    if sh < 12:
        return 0.90
    row_luma = small_gray.mean(axis=1).astype(np.float32)
    start_r = max(2, int(sh * 0.25))
    end_r = min(sh - 3, int(sh * 0.94))
    if end_r <= start_r:
        return 0.90
    # Positive drop means brighter sky above darker terrain/treeline below
    drops = row_luma[start_r:end_r] - row_luma[start_r + 2 : end_r + 2]
    best_idx = int(np.argmax(drops))
    if float(drops[best_idx]) >= 18.0:
        return float(np.clip((start_r + best_idx + 1) / float(sh), 0.30, 0.94))
    return 0.92
