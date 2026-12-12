"""
Module 4: Decision Fusion, Temporal Persistence FSM, Snapshot Alerting & False Alarm Counter
Project: Early Fire and Smoke Detection from Security Cameras (NASA #8 Context)

Implements multi-cue intelligence and alerting:
1. Multi-Cue Confidence Scoring:
   - S_fire = w1 * ColorScore + w2 * MotionScore + w3 * FER
   - S_smoke = u1 * SmokeColorScore + u2 * WEDR + u3 * CDR
   - Concurrent co-occurrence boost (alpha = 1.25) when fire and smoke coincide.
2. Temporal Persistence Finite State Machine (FSM):
   - Sliding queue of M=30 frames.
   - States: NORMAL -> WARNING -> ALARM (triggered when >= K=12 positive hits).
3. Automated Evidence Snapshot Engine:
   - Saves annotated JPG snapshots to `outputs/alerts/` with cooldown protection (5.0s).
   - Draws labeled bounding boxes: Fire (Red), Smoke (Cyan), FER, WEDR, and CDR.
4. False Alarm Rate (FAR) Counter:
   - Tracks false alarm incidents on hard negative benchmark videos.
   - Computes FAR (Alarms / Hour).
"""

from collections import deque
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import time

import cv2
import numpy as np
import yaml

from src.fire_color_segmenter import FireCandidateROI
from src.fire_flicker_fft import TrackedFireROI
from src.smoke_wavelet_detector import SmokeDetectionResult, SmokeROI


class AlertState(str, Enum):
    """Temporal alert state machine states."""

    NORMAL = "NORMAL"
    WARNING = "WARNING"
    ALARM = "ALARM"


@dataclass
class FrameDecision:
    """Consolidated multi-sensor decision output for a single video frame."""

    frame_idx: int
    timestamp_sec: float
    state: AlertState
    is_new_alarm: bool
    fire_verified: bool
    smoke_verified: bool
    fire_score: float
    smoke_score: float
    fusion_score: float
    active_fire_rois: List[TrackedFireROI]
    active_smoke_rois: List[SmokeROI]
    snapshot_path: Optional[str] = None
    false_alarm_count: int = 0
    far_per_hour: float = 0.0


class FireSmokeFusionEngine:
    """Multi-cue decision fusion and temporal persistence alert engine."""

    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None,
        config_path: Optional[Union[str, Path]] = None,
        persistence_window: Optional[int] = None,
        persistence_min_hits: Optional[int] = None,
        alert_cooldown_sec: Optional[float] = None,
        snapshot_dir: Optional[str] = None,
        is_negative_video: bool = False,
        is_negative_benchmark: Optional[bool] = None,
        **kwargs: Any,
    ) -> None:
        """Initialize fusion engine with sliding window parameters and alert settings."""
        if is_negative_benchmark is not None:
            is_negative_video = is_negative_benchmark
        cfg_fusion: Dict[str, Any] = {}
        if config is not None:
            cfg_fusion = config.get("fusion_alert", {})
        elif config_path is not None:
            with open(config_path, "r", encoding="utf-8") as f:
                raw_cfg = yaml.safe_load(f)
                cfg_fusion = raw_cfg.get("fusion_alert", {}) if raw_cfg else {}
        else:
            default_config_file = Path(__file__).resolve().parent.parent / "config" / "config.yaml"
            if default_config_file.exists():
                with open(default_config_file, "r", encoding="utf-8") as f:
                    raw_cfg = yaml.safe_load(f)
                    cfg_fusion = raw_cfg.get("fusion_alert", {}) if raw_cfg else {}

        self.persistence_window: int = int(
            persistence_window if persistence_window is not None else cfg_fusion.get("persistence_window", 30)
        )
        self.persistence_min_hits: int = int(
            persistence_min_hits if persistence_min_hits is not None else cfg_fusion.get("persistence_min_hits", 12)
        )
        self.alert_cooldown_sec: float = float(
            alert_cooldown_sec if alert_cooldown_sec is not None else cfg_fusion.get("alert_cooldown_sec", 5.0)
        )

        raw_snap_dir = snapshot_dir if snapshot_dir is not None else cfg_fusion.get("snapshot_dir", "outputs/alerts")
        self.snapshot_dir: Path = Path(raw_snap_dir)
        self.snapshot_dir.mkdir(parents=True, exist_ok=True)

        # Multi-cue scoring weights
        weights_fire = cfg_fusion.get("weights_fire", {})
        self.w_fire_color: float = float(weights_fire.get("color", 0.25))
        self.w_fire_motion: float = float(weights_fire.get("motion", 0.15))
        self.w_fire_fft: float = float(weights_fire.get("fft", 0.60))

        weights_smoke = cfg_fusion.get("weights_smoke", {})
        self.u_smoke_color: float = float(weights_smoke.get("color", 0.20))
        self.u_smoke_wedr: float = float(weights_smoke.get("wedr", 0.45))
        self.u_smoke_cdr: float = float(weights_smoke.get("cdr", 0.35))

        self.co_occurrence_boost: float = float(cfg_fusion.get("co_occurrence_boost", 1.25))

        # Benchmarking & Ground Truth
        self.is_negative_video: bool = is_negative_video
        self.false_alarm_count: int = 0

        # State machine
        self.current_state: AlertState = AlertState.NORMAL
        self.hit_queue: deque = deque(maxlen=self.persistence_window)
        self.last_snapshot_time: float = -999.0
        self.total_processed_frames: int = 0
        self.fps: float = 30.0

    def reset(self) -> None:
        """Reset state machine, sliding queues, and counters."""
        self.current_state = AlertState.NORMAL
        self.hit_queue.clear()
        self.last_snapshot_time = -999.0
        self.total_processed_frames = 0
        self.false_alarm_count = 0

    def compute_multi_cue_scores(
        self,
        fire_candidates: List[FireCandidateROI],
        tracked_fire_rois: List[TrackedFireROI],
        smoke_result: SmokeDetectionResult,
    ) -> Tuple[float, float, float, bool, bool]:
        """
        Calculate individual and combined confidence scores for flame and smoke.

        Returns:
            Tuple of (fire_score, smoke_score, fusion_score, fire_verified, smoke_verified).
        """
        # --- Fire Branch ---
        color_score = min(1.0, len(fire_candidates) * 0.4)
        motion_score = 1.0 if len(fire_candidates) > 0 else 0.0

        max_fer = 0.0
        fire_verified = False
        for track in tracked_fire_rois:
            if getattr(track, "is_secondary_reflection", False):
                continue
            if track.last_fft is not None:
                # Only actively flickering tracks with real dynamic oscillation contribute
                if track.last_fft.is_flickering:
                    fire_verified = True
                    if track.last_fft.fer_score > max_fer:
                        max_fer = track.last_fft.fer_score
                elif track.last_fft.signal_std_norm >= 0.05:
                    # Partial fluctuation before buffer maturity
                    partial_fer = track.last_fft.fer_score * 0.25
                    if partial_fer > max_fer:
                        max_fer = partial_fer

        fire_score = (
            self.w_fire_color * color_score
            + self.w_fire_motion * motion_score
            + self.w_fire_fft * min(1.0, max_fer)
        )
        if fire_verified:
            fire_score = max(fire_score, 0.85)

        # --- Smoke Branch ---
        smoke_color_score = 1.0 if smoke_result.has_smoke else 0.0
        smoke_score = (
            self.u_smoke_color * smoke_color_score
            + self.u_smoke_wedr * min(1.0, smoke_result.avg_wedr)
            + self.u_smoke_cdr * min(1.0, smoke_result.avg_cdr)
        )
        smoke_verified = smoke_result.has_smoke
        if smoke_verified:
            smoke_score = max(smoke_score, 0.80)

        # --- Fusion & Resonance ---
        fusion_score = max(fire_score, smoke_score)
        if (fire_score > 0.40) and (smoke_score > 0.40):
            # Mutual reinforcement when both fire and smoke are observed together
            fusion_score = min(1.0, fusion_score * self.co_occurrence_boost)

        return fire_score, smoke_score, fusion_score, fire_verified, smoke_verified

    def update(
        self,
        frame_idx: int,
        timestamp_sec: Optional[float] = None,
        raw_bgr: Optional[np.ndarray] = None,
        fire_candidates: Optional[List[FireCandidateROI]] = None,
        tracked_fire_rois: Optional[List[TrackedFireROI]] = None,
        smoke_result: Optional[SmokeDetectionResult] = None,
        scene_tag: str = "stream",
        video_name: Optional[str] = None,
        fps: float = 30.0,
        **kwargs: Any,
    ) -> FrameDecision:
        """Alias for process_frame with flexible keyword arguments."""
        v_name = video_name or scene_tag
        if raw_bgr is None:
            raw_bgr = np.zeros((480, 640, 3), dtype=np.uint8)
        if fire_candidates is None:
            fire_candidates = []
        if tracked_fire_rois is None:
            tracked_fire_rois = []
        if smoke_result is None:
            smoke_result = SmokeDetectionResult(
                has_smoke=False,
                smoke_rois=[],
                smoke_mask=np.zeros((480, 640), dtype=np.uint8),
                smoke_cand_pixel_mask=np.zeros((480, 640), dtype=np.uint8),
                avg_wedr=0.0,
                avg_cdr=0.0,
                verified_blocks_count=0,
            )
        return self.process_frame(
            raw_bgr=raw_bgr,
            frame_idx=frame_idx,
            fire_candidates=fire_candidates,
            tracked_fire_rois=tracked_fire_rois,
            smoke_result=smoke_result,
            video_name=v_name,
            fps=fps,
        )

    def process_frame(
        self,
        raw_bgr: np.ndarray,
        frame_idx: int,
        fire_candidates: List[FireCandidateROI],
        tracked_fire_rois: List[TrackedFireROI],
        smoke_result: SmokeDetectionResult,
        video_name: str = "stream",
        fps: float = 30.0,
    ) -> FrameDecision:
        """
        Evaluate single-frame detections, update FSM temporal queue, and issue snapshot alerts.

        Args:
            raw_bgr: Clean RGB/BGR frame for annotation and snapshot storage.
            frame_idx: Sequential frame counter.
            fire_candidates: Candidate fire blobs from Module 1.
            tracked_fire_rois: Actively tracked ROIs with FFT spectrums from Module 2.
            smoke_result: Smoke detection result with verified ROIs from Module 3.
            video_name: Identifier of current video stream.
            fps: Frame rate for temporal calculations.

        Returns:
            FrameDecision dataclass containing state, metrics, and snapshot paths.
        """
        self.total_processed_frames += 1
        self.fps = max(fps, 1.0)
        timestamp_sec = float(frame_idx / self.fps)

        # 1. Compute multi-cue scores
        fire_score, smoke_score, fusion_score, fire_verified, smoke_verified = self.compute_multi_cue_scores(
            fire_candidates, tracked_fire_rois, smoke_result
        )

        # Determine frame-level threat evidence
        has_verified_threat = fire_verified or smoke_verified
        has_high_confidence = fusion_score >= 0.60

        # Positive hit for ALARM persistence queue requires verified threat or high combined score
        frame_alarm_hit = 1 if (has_verified_threat or has_high_confidence) else 0
        self.hit_queue.append(frame_alarm_hit)

        # 2. Temporal Persistence Evaluation with Alarm Hysteresis
        hits_in_window = sum(self.hit_queue)
        is_new_alarm = False
        prev_state = self.current_state

        has_candidate = (len(fire_candidates) > 0 and fire_score >= 0.35) or smoke_result.has_smoke or (fusion_score > 0.30)

        # Alarm Hysteresis: once an alarm is established, hold state while threat is ongoing
        if prev_state == AlertState.ALARM:
            alarm_hold_thresh = max(4, self.persistence_min_hits // 3)
            still_active_alarm = (hits_in_window >= alarm_hold_thresh) and has_candidate
        else:
            still_active_alarm = False

        if (hits_in_window >= self.persistence_min_hits) or (fire_verified and smoke_verified) or still_active_alarm:
            self.current_state = AlertState.ALARM
            if prev_state != AlertState.ALARM:
                is_new_alarm = True
                if self.is_negative_video:
                    self.false_alarm_count += 1
        elif has_candidate or (hits_in_window > 0):
            self.current_state = AlertState.WARNING
        else:
            self.current_state = AlertState.NORMAL

        # Filter active verified ROIs for snapshot annotation (excluding secondary reflections)
        active_fire_verified = [
            t for t in tracked_fire_rois
            if (t.last_fft is not None and t.last_fft.is_flickering and not getattr(t, "is_secondary_reflection", False))
        ]
        active_smoke_rois = smoke_result.smoke_rois

        # 3. Snapshot Evidence Capture: STRICTLY require active verified threat ROIs in this frame
        # Never take empty/blank snapshots where no flame or smoke box exists
        snapshot_path: Optional[str] = None
        has_active_threat = (len(active_fire_verified) > 0) or (len(active_smoke_rois) > 0)
        should_save_snapshot = (
            (self.current_state == AlertState.ALARM)
            and has_active_threat
            and ((timestamp_sec - self.last_snapshot_time) >= self.alert_cooldown_sec)
        )

        if should_save_snapshot:
            self.last_snapshot_time = timestamp_sec
            snapshot_path = self._save_annotated_snapshot(
                raw_bgr=raw_bgr,
                frame_idx=frame_idx,
                timestamp_sec=timestamp_sec,
                video_name=video_name,
                fire_rois=active_fire_verified,
                smoke_rois=active_smoke_rois,
                fire_score=fire_score,
                smoke_score=smoke_score,
            )

        # 4. False Alarm Rate (FAR) calculation
        total_duration_hours = (self.total_processed_frames / self.fps) / 3600.0
        far_per_hour = (
            float(self.false_alarm_count / total_duration_hours)
            if (self.is_negative_video and total_duration_hours > 0)
            else 0.0
        )

        return FrameDecision(
            frame_idx=frame_idx,
            timestamp_sec=timestamp_sec,
            state=self.current_state,
            is_new_alarm=is_new_alarm,
            fire_verified=fire_verified,
            smoke_verified=smoke_verified,
            fire_score=fire_score,
            smoke_score=smoke_score,
            fusion_score=fusion_score,
            active_fire_rois=active_fire_verified,
            active_smoke_rois=active_smoke_rois,
            snapshot_path=snapshot_path,
            false_alarm_count=self.false_alarm_count,
            far_per_hour=far_per_hour,
        )

    def _save_annotated_snapshot(
        self,
        raw_bgr: np.ndarray,
        frame_idx: int,
        timestamp_sec: float,
        video_name: str,
        fire_rois: List[TrackedFireROI],
        smoke_rois: List[SmokeROI],
        fire_score: float,
        smoke_score: float,
    ) -> str:
        """Annotate snapshot image with bounding boxes and physical metrics, saving to disk."""
        annotated = raw_bgr.copy()
        h, w = annotated.shape[:2]

        # Top banner
        cv2.rectangle(annotated, (0, 0), (w, 45), (0, 0, 160), -1)
        banner_text = (
            f"CRITICAL ALARM - FIRE/SMOKE DETECTED | Time: {timestamp_sec:.2f}s | Frame #{frame_idx}"
        )
        cv2.putText(annotated, banner_text, (15, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

        # Annotate Verified Fire ROIs (Red boxes)
        for track in fire_rois:
            bx, by, bw, bh = track.bbox
            cv2.rectangle(annotated, (bx, by), (bx + bw, by + bh), (0, 0, 255), 2)
            fer_val = track.last_fft.fer_score if track.last_fft else 0.0
            dom_freq = track.last_fft.dominant_freq_hz if track.last_fft else 0.0
            label = f"FIRE #{track.track_id} | FER={fer_val:.2f} | {dom_freq:.1f}Hz"
            cv2.putText(annotated, label, (bx, max(15, by - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)

        # Annotate Verified Smoke ROIs (Cyan boxes)
        for s_roi in smoke_rois:
            sx, sy, sw, sh = s_roi.x, s_roi.y, s_roi.w, s_roi.h
            cv2.rectangle(annotated, (sx, sy), (sx + sw, sy + sh), (255, 255, 0), 2)
            label = f"SMOKE | WEDR={s_roi.mean_wedr:.2f} | CDR={s_roi.mean_cdr:.2f}"
            cv2.putText(annotated, label, (sx, max(15, sy - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1)

        # Bottom metrics bar
        cv2.rectangle(annotated, (0, h - 30), (w, h), (30, 30, 30), -1)
        footer = (
            f"Confidence: Fire={fire_score:.2f}, Smoke={smoke_score:.2f} | "
            f"Persistence Window: {self.persistence_window} | NASA #8 Classical CV Engine"
        )
        cv2.putText(annotated, footer, (15, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 200, 200), 1)

        # Filename construction
        safe_name = Path(video_name).stem.replace(" ", "_")
        time_tag = time.strftime("%Y%m%d_%H%M%S")
        filename = f"alert_{safe_name}_f{frame_idx}_{time_tag}.jpg"
        save_path = self.snapshot_dir / filename

        cv2.imwrite(str(save_path), annotated)
        return str(save_path)
