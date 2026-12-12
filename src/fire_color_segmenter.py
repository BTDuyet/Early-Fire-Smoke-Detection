"""
Module 1: Fire Color Segmentation (YCbCr + HSV Rule-Set)
Project: Early Fire and Smoke Detection from Security Cameras (NASA #8 Context)

Implements rigorous pixel-level color segmentation combining:
1. YCbCr Chrominance Separation:
   - Y(x,y) > Cb(x,y)
   - Cr(x,y) > Cb(x,y)
   - Y(x,y) >= Y_mean, Cr(x,y) >= Cr_mean, Cb(x,y) <= Cb_mean
   - (Cr(x,y) - Cb(x,y)) >= tau_CrCb (separation threshold)
2. HSV Radiant Flame Spectrum:
   - H in [H_min1, H_max1] U [H_min2, H_max2] (Red, Orange, Yellow)
   - S >= S_min (saturation threshold)
   - V >= V_min (emission brightness threshold)
3. Spatio-Temporal Motion Gating:
   - Intersected with dilated GMM motion mask to isolate dynamic flames.
   - Connected component extraction with minimum area filtering.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Tuple, Union

import cv2
import numpy as np
import yaml


class FireCandidateROI(NamedTuple):
    """Candidate Fire Region of Interest representation."""

    x: int
    y: int
    w: int
    h: int
    area: float
    mean_v: float
    centroid: Tuple[float, float]
    contour: np.ndarray


@dataclass
class FireSegmentationResult:
    """Encapsulates raw and combined masks alongside extracted candidates."""

    candidate_mask: np.ndarray          # Final binary mask intersected with motion (H, W)
    color_mask: np.ndarray              # Pure color segmentation mask (H, W)
    ycbcr_mask: np.ndarray              # YCbCr rule mask (H, W)
    hsv_mask: np.ndarray                # HSV rule mask (H, W)
    candidates: List[FireCandidateROI]  # Filtered candidate ROIs with area >= min_roi_area

    @property
    def candidate_rois(self) -> List[FireCandidateROI]:
        """Alias for candidates."""
        return self.candidates


class FireColorSegmenter:
    """Rule-based fire color segmenter combining YCbCr chrominance and HSV radiance."""

    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None,
        config_path: Optional[Union[str, Path]] = None,
        ycbcr_cr_cb_diff: Optional[float] = None,
        hsv_h_min1: Optional[int] = None,
        hsv_h_max1: Optional[int] = None,
        hsv_h_min2: Optional[int] = None,
        hsv_h_max2: Optional[int] = None,
        hsv_s_min: Optional[int] = None,
        hsv_v_min: Optional[int] = None,
        min_roi_area: Optional[float] = None,
    ) -> None:
        """Initialize segmentation thresholds from config file or direct overrides."""
        cfg_color: Dict[str, Any] = {}
        if config is not None:
            cfg_color = config.get("fire_color", {})
        elif config_path is not None:
            with open(config_path, "r", encoding="utf-8") as f:
                raw_cfg = yaml.safe_load(f)
                cfg_color = raw_cfg.get("fire_color", {}) if raw_cfg else {}
        else:
            default_config_file = Path(__file__).resolve().parent.parent / "config" / "config.yaml"
            if default_config_file.exists():
                with open(default_config_file, "r", encoding="utf-8") as f:
                    raw_cfg = yaml.safe_load(f)
                    cfg_color = raw_cfg.get("fire_color", {}) if raw_cfg else {}

        # YCbCr Threshold
        self.ycbcr_cr_cb_diff: float = float(
            ycbcr_cr_cb_diff if ycbcr_cr_cb_diff is not None else cfg_color.get("ycbcr_cr_cb_diff", 40.0)
        )

        # HSV Thresholds
        self.hsv_h_min1: int = int(hsv_h_min1 if hsv_h_min1 is not None else cfg_color.get("hsv_h_min1", 0))
        self.hsv_h_max1: int = int(hsv_h_max1 if hsv_h_max1 is not None else cfg_color.get("hsv_h_max1", 25))
        self.hsv_h_min2: int = int(hsv_h_min2 if hsv_h_min2 is not None else cfg_color.get("hsv_h_min2", 170))
        self.hsv_h_max2: int = int(hsv_h_max2 if hsv_h_max2 is not None else cfg_color.get("hsv_h_max2", 179))
        self.hsv_s_min: int = int(hsv_s_min if hsv_s_min is not None else cfg_color.get("hsv_s_min", 50))
        self.hsv_v_min: int = int(hsv_v_min if hsv_v_min is not None else cfg_color.get("hsv_v_min", 180))

        # Minimum ROI Area
        self.min_roi_area: float = float(
            min_roi_area if min_roi_area is not None else cfg_color.get("min_roi_area", 80.0)
        )

        # Structuring elements for morphological cleanup and motion dilation
        self.kernel_open: np.ndarray = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        self.kernel_close: np.ndarray = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        self.kernel_dilate_motion: np.ndarray = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))

    def segment(
        self,
        bgr: Any,
        hsv: Optional[np.ndarray] = None,
        ycrcb: Optional[np.ndarray] = None,
        motion_mask: Optional[np.ndarray] = None,
    ) -> Any:
        """
        Segment fire candidate pixels. Supports passing a single PreprocessedFrame or separate arrays.
        """
        if hasattr(bgr, "bgr") and hasattr(bgr, "hsv"):
            prep = bgr
            return self.segment_detailed(prep.bgr, prep.hsv, prep.ycrcb, prep.motion_mask)
        full_res = self.segment_detailed(bgr, hsv, ycrcb, motion_mask)
        return full_res.candidate_mask, full_res.candidates

    def segment_detailed(
        self,
        bgr: np.ndarray,
        hsv: np.ndarray,
        ycrcb: np.ndarray,
        motion_mask: np.ndarray,
    ) -> FireSegmentationResult:
        """
        Detailed segmentation returning all intermediate diagnostic masks.

        Returns:
            FireSegmentationResult containing candidate_mask, color_mask, ycbcr_mask, hsv_mask, and candidates.
        """
        # ======================================================================
        # 1. YCbCr Rule-Set
        # ======================================================================
        # In OpenCV cv2.COLOR_BGR2YCrCb:
        # Channel 0 = Y (Luminance)
        # Channel 1 = Cr (Red chrominance)
        # Channel 2 = Cb (Blue chrominance)
        Y = ycrcb[:, :, 0].astype(np.float32)
        Cr = ycrcb[:, :, 1].astype(np.float32)
        Cb = ycrcb[:, :, 2].astype(np.float32)

        B = bgr[:, :, 0].astype(np.float32)
        G = bgr[:, :, 1].astype(np.float32)
        R = bgr[:, :, 2].astype(np.float32)

        H = hsv[:, :, 0]
        S = hsv[:, :, 1]
        V = hsv[:, :, 2]

        # 1. White-Hot / High-Radiance Saturation Flame Core:
        # Extreme combustion temperature where V >= 235, R >= 225, R >= G >= B, R - B >= 18.0.
        # Rejects warm ceiling lamps / beige walls lit by 3000K bulbs.
        cond_white_hot_core = (
            (V >= 235)
            & (R >= 225)
            & (R >= G)
            & (G >= B)
            & ((R - B) >= 18.0)
            & (((H <= 22) | (H >= 172)))
        )

        # 2. Chromatic Flame Rule:
        # Tighten Hue to [0, 22] U [172, 179] to cleanly exclude yellow bananas/objects (H ~ 28 - 35)
        # Ensure Red strongly dominates Green (R - G >= 12.0), rejecting yellow objects where R ~ G
        cond_hue = (
            ((H >= self.hsv_h_min1) & (H <= min(22, self.hsv_h_max1)))
            | ((H >= max(172, self.hsv_h_min2)) & (H <= self.hsv_h_max2))
        )
        cond_sat = S >= self.hsv_s_min
        cond_val = V >= self.hsv_v_min
        cond_rg_diff = (R >= G) & ((R - G) >= 12.0) & ((R - B) >= 30.0)

        hsv_chromatic = cond_hue & cond_sat & cond_val & cond_rg_diff
        hsv_rule = hsv_chromatic | cond_white_hot_core
        mask_hsv = (hsv_rule.astype(np.uint8)) * 255

        # 3. YCbCr Rule-Set
        Y_mean = float(np.mean(Y))
        Cr_mean = float(np.mean(Cr))
        Cb_mean = float(np.mean(Cb))

        cond_y_gt_cb = Y > Cb
        cond_cr_gt_cb = Cr > Cb
        cond_y_mean = Y >= Y_mean
        cond_cr_mean = Cr >= Cr_mean
        cond_cb_mean = Cb <= Cb_mean
        cond_diff = (Cr - Cb) >= self.ycbcr_cr_cb_diff

        ycbcr_chromatic = (
            cond_y_gt_cb
            & cond_cr_gt_cb
            & cond_y_mean
            & cond_cr_mean
            & cond_cb_mean
            & cond_diff
        )
        ycbcr_rule = ycbcr_chromatic | cond_white_hot_core
        mask_ycbcr = (ycbcr_rule.astype(np.uint8)) * 255

        # ======================================================================
        # 3. Color Mask Combination & Morphological Refinement
        # ======================================================================
        color_mask_raw = cv2.bitwise_and(mask_ycbcr, mask_hsv)

        # Opening to suppress isolated noise specks
        color_mask = cv2.morphologyEx(color_mask_raw, cv2.MORPH_OPEN, self.kernel_open)
        # Closing to reconnect disjoint flame cores
        color_mask = cv2.morphologyEx(color_mask, cv2.MORPH_CLOSE, self.kernel_close)

        # ======================================================================
        # 4. Spatio-Temporal Motion Gating
        # ======================================================================
        # Dilate motion mask (iterations=3) to encompass boundary flickers
        # and rapid flame perimeter expansion.
        # Motion-anchored core preservation: only retain bright flame cores that
        # belong to a connected color component overlapping active motion (rejects static lamps).
        if motion_mask is not None and motion_mask.size > 0:
            dilated_motion = cv2.dilate(motion_mask, self.kernel_dilate_motion, iterations=3)
            flame_core = cond_white_hot_core | ((V >= 225) & ((Cr - Cb) >= (self.ycbcr_cr_cb_diff + 10.0)))
            flame_core_mask = (flame_core.astype(np.uint8)) * 255
            core_cand = cv2.bitwise_and(color_mask, flame_core_mask)
            motion_cand = cv2.bitwise_and(color_mask, dilated_motion)

            if np.any(core_cand) and np.any(motion_cand):
                # Keep core pixels only when their connected color region touches moving pixels
                combined_for_cc = cv2.bitwise_or(motion_cand, core_cand)
                n_lbl, lbl_map = cv2.connectedComponents(combined_for_cc, connectivity=8)
                motion_labels = np.unique(lbl_map[motion_cand > 0])
                motion_labels = motion_labels[motion_labels > 0]
                if len(motion_labels) > 0:
                    anchored = np.isin(lbl_map, motion_labels)
                    candidate_mask = np.where(anchored, combined_for_cc, 0).astype(np.uint8)
                else:
                    candidate_mask = motion_cand
            else:
                candidate_mask = motion_cand
        else:
            candidate_mask = color_mask.copy()

        # Final morphological pass to ensure solid candidate shapes
        candidate_mask = cv2.morphologyEx(candidate_mask, cv2.MORPH_CLOSE, self.kernel_close)

        # ======================================================================
        # 5. Connected Component Analysis & ROI Candidate Extraction
        # ======================================================================
        contours, _ = cv2.findContours(candidate_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        raw_candidates: List[FireCandidateROI] = []

        for cnt in contours:
            area = float(cv2.contourArea(cnt))
            if area < self.min_roi_area:
                continue

            x, y, w, h = cv2.boundingRect(cnt)
            roi_v = V[y : y + h, x : x + w]
            mean_v = float(np.mean(roi_v)) if roi_v.size > 0 else 0.0
            # Reject dim fragmented tile/fabric patches that lack combustion brightness
            if (area < 400.0 and mean_v < 165.0) or (mean_v < 160.0):
                continue

            # Centroid computation via spatial moments
            moments = cv2.moments(cnt)
            if moments["m00"] > 1e-5:
                cx = float(moments["m10"] / moments["m00"])
                cy = float(moments["m01"] / moments["m00"])
            else:
                cx = float(x + w / 2.0)
                cy = float(y + h / 2.0)

            raw_candidates.append(
                FireCandidateROI(
                    x=x,
                    y=y,
                    w=w,
                    h=h,
                    area=area,
                    mean_v=mean_v,
                    centroid=(cx, cy),
                    contour=cnt,
                )
            )

        # Merge adjacent disjoint flame fragments & suppress secondary reflection halos
        candidates = self._merge_and_filter_candidates(raw_candidates)
        # Sort candidates descending by area
        candidates.sort(key=lambda c: c.area, reverse=True)

        return FireSegmentationResult(
            candidate_mask=candidate_mask,
            color_mask=color_mask,
            ycbcr_mask=mask_ycbcr,
            hsv_mask=mask_hsv,
            candidates=candidates,
        )

    def _merge_and_filter_candidates(
        self,
        candidates: List[FireCandidateROI],
    ) -> List[FireCandidateROI]:
        """
        Merge adjacent flame fragments and suppress secondary reflection halos on skin/casings.
        """
        if len(candidates) <= 1:
            return candidates

        # 1. Spatial Merging: Merge candidate boxes that touch or are separated by <= 18 pixels
        merged: List[FireCandidateROI] = []
        used = [False] * len(candidates)

        for i in range(len(candidates)):
            if used[i]:
                continue
            cur = candidates[i]
            x1, y1, x2, y2 = cur.x, cur.y, cur.x + cur.w, cur.y + cur.h
            total_area = cur.area
            weighted_v = cur.mean_v * cur.area
            all_contours = [cur.contour]

            for j in range(i + 1, len(candidates)):
                if used[j]:
                    continue
                other = candidates[j]
                ox1, oy1, ox2, oy2 = other.x, other.y, other.x + other.w, other.y + other.h

                # Check proximity / gap between boxes
                dx = max(0, max(x1, ox1) - min(x2, ox2))
                dy = max(0, max(y1, oy1) - min(y2, oy2))

                if dx <= 18 and dy <= 18:
                    used[j] = True
                    x1 = min(x1, ox1)
                    y1 = min(y1, oy1)
                    x2 = max(x2, ox2)
                    y2 = max(y2, oy2)
                    total_area += other.area
                    weighted_v += other.mean_v * other.area
                    all_contours.append(other.contour)

            w_merged = x2 - x1
            h_merged = y2 - y1
            mean_v_merged = weighted_v / max(total_area, 1e-5)
            combined_cnt = np.vstack(all_contours) if len(all_contours) > 1 else cur.contour
            cx = float(x1 + w_merged / 2.0)
            cy = float(y1 + h_merged / 2.0)

            merged.append(
                FireCandidateROI(
                    x=x1,
                    y=y1,
                    w=w_merged,
                    h=h_merged,
                    area=total_area,
                    mean_v=mean_v_merged,
                    centroid=(cx, cy),
                    contour=combined_cnt,
                )
            )

        # 2. Secondary Reflection Halo Suppression:
        # If there is a dominant bright flame core (mean_v >= 180), suppress small, low-radiance
        # secondary reflection patches on hands/skin within its halo neighborhood (<= 95 pixels)
        if len(merged) > 1:
            max_cands = sorted(merged, key=lambda c: c.mean_v, reverse=True)
            dominant = max_cands[0]
            if dominant.mean_v >= 180.0:
                dcx, dcy = dominant.centroid
                filtered: List[FireCandidateROI] = [dominant]
                for c in max_cands[1:]:
                    dist = float(np.hypot(c.centroid[0] - dcx, c.centroid[1] - dcy))
                    # If nearby and dimmer, it's a secondary reflection on hand/metal
                    if dist < 95.0 and c.mean_v < (dominant.mean_v * 0.95):
                        continue
                    filtered.append(c)
                return filtered

        return merged
