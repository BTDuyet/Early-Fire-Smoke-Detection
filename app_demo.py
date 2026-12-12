"""
Interactive Real-Time 4-Panel OpenCV Dashboard
Project: Early Fire and Smoke Detection from Security Cameras (NASA #8 Context)

Visualizes:
1. Top-Left: Annotated Main CCTV Feed (Red=Fire, Cyan=Smoke, Yellow=Candidate, Status Banner).
2. Top-Right: Fire Color Mask + GMM Motion Mask Diagnostic Overlay.
3. Bottom-Left: Smoke Wavelet Energy Decay (WEDR) Block Grid Heatmap.
4. Bottom-Right: Live Temporal 1D-FFT Power Spectrum with [2 Hz - 10 Hz] Buoyancy Flicker Band.

Supports:
- CLI flags: --video, --is-negative, --nasa-mode, --synthetic-demo, --headless, --max-frames, --save-video.
"""

import argparse
import sys
import time
from pathlib import Path
from typing import Any, List, Optional, Tuple

import cv2
import numpy as np

from src.data_loader import ensure_upload_dirs, is_negative_video
from src.evaluator import FireSmokeEvaluator
from src.fire_color_segmenter import FireCandidateROI, FireColorSegmenter
from src.fire_flicker_fft import TemporalFFTFlickerAnalyzer, TrackedFireROI
from src.fusion_and_alert import AlertState, FireSmokeFusionEngine, FrameDecision
from src.preprocessing import PreprocessedFrame, VideoPreprocessor
from src.smoke_wavelet_detector import SmokeDetectionResult, SmokeROI, SmokeWaveletDetector
from src.synthetic_generator import SyntheticFireSmokeGenerator


class EarlyFireSmokeDashboard:
    """Renders real-time 1280x720 4-quadrant diagnostic dashboard."""

    def __init__(
        self,
        canvas_width: int = 1280,
        canvas_height: int = 720,
        nasa_mode: bool = False,
        is_negative: bool = False,
    ) -> None:
        self.canvas_w = canvas_width
        self.canvas_h = canvas_height
        self.panel_w = canvas_width // 2   # 640
        self.panel_h = canvas_height // 2  # 360
        self.nasa_mode = nasa_mode
        self.is_negative = is_negative

    def render_top_left_main_feed(
        self,
        bgr: np.ndarray,
        decision: FrameDecision,
        fire_candidates: List[FireCandidateROI],
        tracked_fire_rois: List[TrackedFireROI],
        smoke_result: SmokeDetectionResult,
        fps_current: float,
        scene_desc: str = "",
    ) -> np.ndarray:
        """Render Panel 1 (Top-Left): Main camera feed with multi-class bounding boxes & HUD."""
        panel = cv2.resize(bgr, (self.panel_w, self.panel_h), interpolation=cv2.INTER_LINEAR)
        sx = self.panel_w / 640.0
        sy = self.panel_h / 480.0

        # Collect verified fire boxes to avoid drawing redundant yellow candidate boxes over verified fire
        verified_fire_boxes = [
            track.bbox for track in tracked_fire_rois
            if (track.last_fft is not None and track.last_fft.is_flickering and not getattr(track, "is_secondary_reflection", False))
        ]

        # 1. Unverified Color Candidates (Yellow thin boxes, pending FFT verification)
        for cand in fire_candidates:
            is_over_verified = False
            for (vx, vy, vw, vh) in verified_fire_boxes:
                if abs(cand.x - vx) < 45 and abs(cand.y - vy) < 45:
                    is_over_verified = True
                    break
            if not is_over_verified:
                cx, cy, cw, ch = int(cand.x * sx), int(cand.y * sy), int(cand.w * sx), int(cand.h * sy)
                cv2.rectangle(panel, (cx, cy), (cx + cw, cy + ch), (0, 220, 255), 1)

        # 2. Verified Fire ROIs (Red thick boxes, excluding secondary reflections)
        for track in tracked_fire_rois:
            if track.last_fft is not None and track.last_fft.is_flickering:
                if getattr(track, "is_secondary_reflection", False):
                    continue
                bx, by, bw, bh = track.bbox
                px, py, pw, ph = int(bx * sx), int(by * sy), int(bw * sx), int(bh * sy)
                cv2.rectangle(panel, (px, py), (px + pw, py + ph), (0, 0, 255), 2)

                fer_val = track.last_fft.fer_score
                dom_freq = track.last_fft.dominant_freq_hz
                tag = f"FIRE #{track.track_id} | {dom_freq:.1f}Hz (FER={fer_val:.2f})"
                cv2.rectangle(panel, (px, max(0, py - 18)), (px + len(tag) * 8 + 8, py), (0, 0, 200), -1)
                cv2.putText(panel, tag, (px + 4, max(12, py - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (255, 255, 255), 1)

        # 3. Verified Smoke ROIs (Cyan boxes)
        for s_roi in smoke_result.smoke_rois:
            sx1, sy1 = int(s_roi.x * sx), int(s_roi.y * sy)
            sw1, sh1 = int(s_roi.w * sx), int(s_roi.h * sy)
            cv2.rectangle(panel, (sx1, sy1), (sx1 + sw1, sy1 + sh1), (255, 255, 0), 2)
            s_tag = f"SMOKE | WEDR={s_roi.mean_wedr:.2f} | CDR={s_roi.mean_cdr:.2f}"
            cv2.rectangle(panel, (sx1, max(0, sy1 - 18)), (sx1 + len(s_tag) * 8 + 8, sy1), (180, 150, 0), -1)
            cv2.putText(panel, s_tag, (sx1 + 4, max(12, sy1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (255, 255, 255), 1)

        # 4. Top Status Banner (NORMAL / WARNING / ALARM)
        state_color = (0, 160, 40)  # Green
        state_text = "[NORMAL]"
        if decision.state == AlertState.ALARM:
            # Pulsing red
            pulse = int((time.time() * 4) % 2)
            state_color = (0, 0, 240) if pulse else (0, 0, 160)
            state_text = "[! CRITICAL FIRE/SMOKE ALARM !]"
        elif decision.state == AlertState.WARNING:
            state_color = (0, 180, 240)  # Amber
            state_text = "[WARNING - VERIFYING THREAT]"

        cv2.rectangle(panel, (0, 0), (self.panel_w, 28), state_color, -1)
        cv2.putText(panel, state_text, (10, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

        hud_info = f"FPS: {fps_current:.1f} | Frame #{decision.frame_idx} ({decision.timestamp_sec:.1f}s)"
        cv2.putText(panel, hud_info, (self.panel_w - 240, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)

        # 5. Bottom HUD Information Bar
        cv2.rectangle(panel, (0, self.panel_h - 26), (self.panel_w, self.panel_h), (25, 25, 25), -1)
        sub_text = f"Mode: {'NASA 0g' if self.nasa_mode else '1g Earth'}"
        if self.is_negative:
            sub_text += f" | HARD NEGATIVE TEST (False Alarms: {decision.false_alarm_count})"
        if scene_desc:
            sub_text += f" | {scene_desc}"
        cv2.putText(panel, sub_text, (10, self.panel_h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (200, 200, 200), 1)

        return panel

    def render_top_right_motion_color(
        self,
        motion_mask: np.ndarray,
        color_mask: np.ndarray,
        candidate_mask: np.ndarray,
        fire_candidates: List[FireCandidateROI],
    ) -> np.ndarray:
        """Render Panel 2 (Top-Right): Motion (Green) + Fire Color (Red) Diagnostic Composite."""
        h, w = motion_mask.shape[:2]
        comp = np.zeros((h, w, 3), dtype=np.uint8)

        # Motion in Green channel
        comp[:, :, 1] = motion_mask
        # Fire Color in Red channel
        comp[:, :, 2] = color_mask
        # Overlapping intersection shows up naturally as Yellow / Amber

        panel = cv2.resize(comp, (self.panel_w, self.panel_h), interpolation=cv2.INTER_NEAREST)
        sx = self.panel_w / float(w)
        sy = self.panel_h / float(h)

        # Draw contour boundaries of candidate ROIs
        for cand in fire_candidates:
            if cand.contour is not None:
                scaled_contour = (cand.contour * [sx, sy]).astype(np.int32)
                cv2.drawContours(panel, [scaled_contour], -1, (255, 255, 255), 1)
                cx, cy = int(cand.centroid[0] * sx), int(cand.centroid[1] * sy)
                cv2.circle(panel, (cx, cy), 3, (0, 255, 255), -1)

        # Top Diagnostic Title
        cv2.rectangle(panel, (0, 0), (self.panel_w, 26), (35, 35, 35), -1)
        cv2.putText(panel, "DIAGNOSTIC: GMM Motion (Green) + Fire Color (Red)", (10, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)

        # Bottom info
        cv2.rectangle(panel, (0, self.panel_h - 22), (self.panel_w, self.panel_h), (25, 25, 25), -1)
        cand_text = f"Candidate Blobs: {len(fire_candidates)} | Spatio-Temporal Gating: Active"
        cv2.putText(panel, cand_text, (10, self.panel_h - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (180, 180, 180), 1)

        return panel

    def render_bottom_left_smoke_heatmap(
        self,
        gray_frame: np.ndarray,
        smoke_result: SmokeDetectionResult,
    ) -> np.ndarray:
        """Render Panel 3 (Bottom-Left): Smoke Wavelet Energy Decay Ratio (WEDR) Block Grid Heatmap."""
        base_bgr = cv2.cvtColor(gray_frame, cv2.COLOR_GRAY2BGR)
        overlay = base_bgr.copy()

        # Render evaluated blocks
        for m in smoke_result.block_metrics:
            x1, y1 = m.x, m.y
            x2, y2 = x1 + 32, y1 + 32
            val = np.clip(m.wedr, 0.0, 1.0)
            if m.is_smoke:
                # Verified smoke: Intense cyan-blue tint
                cv2.rectangle(overlay, (x1, y1), (x2, y2), (255, 200, 0), -1)
                cv2.rectangle(base_bgr, (x1, y1), (x2, y2), (255, 255, 0), 2)
            elif val > 0.15:
                # Intermediate decay: Amber tint
                cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, int(150 * val), int(255 * val)), -1)

        # Blend overlay
        blended = cv2.addWeighted(overlay, 0.40, base_bgr, 0.60, 0)
        panel = cv2.resize(blended, (self.panel_w, self.panel_h), interpolation=cv2.INTER_LINEAR)

        # Top Diagnostic Title
        cv2.rectangle(panel, (0, 0), (self.panel_w, 26), (35, 35, 35), -1)
        title = f"MODULE 3: Smoke Haar 2D-DWT Energy Decay (WEDR & CDR)"
        cv2.putText(panel, title, (10, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1)

        # Bottom info
        cv2.rectangle(panel, (0, self.panel_h - 22), (self.panel_w, self.panel_h), (25, 25, 25), -1)
        smoke_info = (
            f"Smoke Verified: {smoke_result.has_smoke} | "
            f"Blocks: {smoke_result.verified_blocks_count} | "
            f"Avg WEDR: {smoke_result.avg_wedr:.2f} | Avg CDR: {smoke_result.avg_cdr:.2f}"
        )
        cv2.putText(panel, smoke_info, (10, self.panel_h - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (220, 220, 220), 1)

        return panel

    def render_bottom_right_fft_plot(
        self,
        active_tracked_rois: List[TrackedFireROI],
        fps: float = 30.0,
    ) -> np.ndarray:
        """Render Panel 4 (Bottom-Right): Real-time 1D-FFT Power Spectrum Curve & NASA Microgravity Box."""
        panel = np.zeros((self.panel_h, self.panel_w, 3), dtype=np.uint8)
        panel[:] = (20, 20, 22)  # Dark sleek background

        # Plot margins
        mx_left, mx_right = 50, self.panel_w - 20
        my_top, my_bottom = 45, self.panel_h - 40
        plot_w = mx_right - mx_left
        plot_h = my_bottom - my_top

        # Axis limits: 0 to 15 Hz
        max_freq = 15.0

        # Draw shaded Buoyancy Flicker Band [2.0 Hz, 10.0 Hz]
        x_band_start = int(mx_left + (2.0 / max_freq) * plot_w)
        x_band_end = int(mx_left + (10.0 / max_freq) * plot_w)
        cv2.rectangle(panel, (x_band_start, my_top), (x_band_end, my_bottom), (35, 35, 60), -1)
        cv2.line(panel, (x_band_start, my_top), (x_band_start, my_bottom), (70, 70, 180), 1)
        cv2.line(panel, (x_band_end, my_top), (x_band_end, my_bottom), (70, 70, 180), 1)

        # Grid lines and frequency ticks
        for f_tick in range(0, 16, 2):
            tx = int(mx_left + (f_tick / max_freq) * plot_w)
            cv2.line(panel, (tx, my_top), (tx, my_bottom), (35, 35, 38), 1)
            cv2.putText(panel, f"{f_tick}Hz", (tx - 12, my_bottom + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (130, 130, 130), 1)

        # Plot Title
        cv2.rectangle(panel, (0, 0), (self.panel_w, 26), (35, 35, 35), -1)
        cv2.putText(panel, "MODULE 2: 1D-FFT Flicker Spectrum P[f] & Buoyancy Band [2-10 Hz]", (10, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 200, 255), 1)

        # Find best active track with FFT metrics
        best_track: Optional[TrackedFireROI] = None
        for t in active_tracked_rois:
            if t.last_fft is not None and len(t.last_fft.freqs) > 0:
                best_track = t
                break

        if best_track is not None and best_track.last_fft is not None:
            fft_m = best_track.last_fft
            freqs = fft_m.freqs
            powers = fft_m.power_spectrum

            mask = (freqs >= 0.0) & (freqs <= max_freq)
            if np.any(mask):
                sub_freqs = freqs[mask]
                sub_powers = powers[mask]
                max_p = np.max(sub_powers) if np.max(sub_powers) > 1e-6 else 1.0

                # Generate polyline points
                pts = []
                for f_val, p_val in zip(sub_freqs, sub_powers):
                    px = int(mx_left + (f_val / max_freq) * plot_w)
                    py = int(my_bottom - (p_val / max_p) * (plot_h - 10))
                    pts.append([px, py])

                if len(pts) > 1:
                    pts_arr = np.array(pts, dtype=np.int32)
                    cv2.polylines(panel, [pts_arr], isClosed=False, color=(0, 220, 255), thickness=2)

                # Highlight peak
                dom_f = fft_m.dominant_freq_hz
                fer = fft_m.fer_score
                peak_x = int(mx_left + (dom_f / max_freq) * plot_w)
                cv2.circle(panel, (peak_x, my_top + 15), 5, (0, 0, 255), -1)

                legend = f"Peak: {dom_f:.1f} Hz | FER: {fer:.2f} | Flicker: {fft_m.is_flickering}"
                cv2.putText(panel, legend, (mx_left + 10, my_top + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1)
        else:
            cv2.putText(panel, "Accumulating temporal ROI buffer (W=64 frames)...", (mx_left + 40, my_top + 80), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (100, 100, 100), 1)

        # NASA Microgravity Callout Box
        box_y = my_bottom - 48
        cv2.rectangle(panel, (mx_left + 5, box_y), (mx_right - 5, my_bottom - 6), (28, 28, 32), -1)
        cv2.rectangle(panel, (mx_left + 5, box_y), (mx_right - 5, my_bottom - 6), (50, 50, 60), 1)

        if self.nasa_mode:
            nasa_txt1 = "NASA #8 COMPARISON: 0g Microgravity Flame"
            nasa_txt2 = "Molecular diffusion dominates -> Spherical shape (C>=0.70), Low FER, No 2-10Hz peak."
            cv2.putText(panel, nasa_txt1, (mx_left + 12, box_y + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 200, 255), 1)
            cv2.putText(panel, nasa_txt2, (mx_left + 12, box_y + 34), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (200, 200, 200), 1)
        else:
            nasa_txt1 = "NASA #8 SCIENCE: Terrestrial 1g Flame Physics"
            nasa_txt2 = "Buoyancy convection sheds vortices -> 2-10 Hz flicker peak + dynamic teardrop."
            cv2.putText(panel, nasa_txt1, (mx_left + 12, box_y + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 180, 240), 1)
            cv2.putText(panel, nasa_txt2, (mx_left + 12, box_y + 34), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (180, 180, 180), 1)

        return panel

    def compose_dashboard(
        self,
        raw_bgr: np.ndarray,
        preprocessed: PreprocessedFrame,
        decision: FrameDecision,
        fire_candidates: List[FireCandidateROI],
        tracked_fire_rois: List[TrackedFireROI],
        color_segmentation_res: Any,
        smoke_result: SmokeDetectionResult,
        fps_current: float,
        scene_desc: str = "",
    ) -> np.ndarray:
        """Combine all 4 panels into a high-resolution 1280x720 canvas."""
        canvas = np.zeros((self.canvas_h, self.canvas_w, 3), dtype=np.uint8)

        # 1. Top-Left
        p1 = self.render_top_left_main_feed(
            raw_bgr, decision, fire_candidates, tracked_fire_rois, smoke_result, fps_current, scene_desc
        )
        canvas[: self.panel_h, : self.panel_w] = p1

        # 2. Top-Right
        p2 = self.render_top_right_motion_color(
            motion_mask=preprocessed.motion_mask,
            color_mask=color_segmentation_res.color_mask,
            candidate_mask=color_segmentation_res.candidate_mask,
            fire_candidates=fire_candidates,
        )
        canvas[: self.panel_h, self.panel_w :] = p2

        # 3. Bottom-Left
        p3 = self.render_bottom_left_smoke_heatmap(
            gray_frame=preprocessed.gray,
            smoke_result=smoke_result,
        )
        canvas[self.panel_h :, : self.panel_w] = p3

        # 4. Bottom-Right
        p4 = self.render_bottom_right_fft_plot(
            active_tracked_rois=tracked_fire_rois,
            fps=fps_current,
        )
        canvas[self.panel_h :, self.panel_w :] = p4

        # Dividing grid lines
        cv2.line(canvas, (self.panel_w, 0), (self.panel_w, self.canvas_h), (50, 50, 50), 2)
        cv2.line(canvas, (0, self.panel_h), (self.canvas_w, self.panel_h), (50, 50, 50), 2)

        return canvas


def run_pipeline(
    video_source: Optional[str] = None,
    is_negative: bool = False,
    nasa_mode: bool = False,
    synthetic_demo: bool = False,
    headless: bool = False,
    max_frames: Optional[int] = None,
    save_video_path: Optional[str] = None,
) -> None:
    """Run real-time fire & smoke detection pipeline with dashboard visualization."""
    print("================================================================================")
    print("Early Fire & Smoke Detection System - Classical Spatio-Temporal CV Architecture")
    print("Project Context: NASA #8 Free-Falling Flame | Buoyancy Convection vs Diffusion")
    print("================================================================================")

    # 1. Initialize Pipeline Modules
    preprocessor = VideoPreprocessor()
    fire_color = FireColorSegmenter()
    fft_analyzer = TemporalFFTFlickerAnalyzer(nasa_microgravity_mode=nasa_mode)
    smoke_detector = SmokeWaveletDetector()
    fusion_engine = FireSmokeFusionEngine(is_negative_video=is_negative)
    dashboard = EarlyFireSmokeDashboard(nasa_mode=nasa_mode, is_negative=is_negative)

    # 2. Source Configuration
    use_synthetic = synthetic_demo or (video_source is None)
    ensure_upload_dirs()

    if use_synthetic:
        print("[INFO] Operating in SYNTHETIC TEST DEMO Mode.")
        synth_gen = SyntheticFireSmokeGenerator(nasa_mode=nasa_mode)
        frame_stream = synth_gen.generate_frames(total_frames=max_frames if max_frames else 420)
        source_fps = 30.0
        video_name = "synthetic_nasa8_demo"
    else:
        # Automatically infer negative scenario if not explicitly specified via CLI
        if not is_negative:
            is_negative = is_negative_video(video_source)
            if is_negative:
                print(f"[INFO] Auto-detected HARD NEGATIVE scenario from path/filename: {video_source}")
            else:
                print(f"[INFO] Auto-detected POSITIVE (Fire/Smoke) scenario: {video_source}")

        cap = cv2.VideoCapture(video_source)
        if not cap.isOpened():
            raise IOError(f"Failed to open video source: {video_source}")
        total_file_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        detected_fps = float(cap.get(cv2.CAP_PROP_FPS))
        if detected_fps > 0 and not np.isnan(detected_fps) and detected_fps <= 240.0:
            source_fps = detected_fps
        else:
            source_fps = 30.0
        total_duration_sec = float(total_file_frames / source_fps) if total_file_frames > 0 else 0.0
        video_name = Path(video_source).stem
        print(f"[INFO] Processing Video Source: {video_source} ({total_file_frames} frames, {total_duration_sec:.1f}s @ {source_fps:.1f} FPS)")

        def file_frame_generator():
            idx = 0
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret or frame is None:
                    break
                idx += 1
                yield idx, frame, f"Frame {idx}/{total_file_frames if total_file_frames > 0 else '?'}"
            cap.release()

        frame_stream = file_frame_generator()

    # Video Writer setup if requested
    writer = None
    if save_video_path is not None:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(save_video_path, fourcc, source_fps, (1280, 720))
        print(f"[INFO] Recording output dashboard to: {save_video_path}")

    # Main Processing Loop & Automatic Benchmark Tracking
    t_start = time.time()
    processed_count = 0
    fps_estimate = source_fps
    window_name = "Early Fire & Smoke Detection — NASA #8 CCTV Dashboard"
    frame_predictions: List[Tuple[int, bool]] = []
    first_candidate_frame: Optional[int] = None

    if not headless:
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, 1280, 720)

    try:
        for frame_idx, raw_frame, scene_desc in frame_stream:
            t_frame_start = time.time()

            # Preprocessing & GMM Background Subtraction
            prep = preprocessor.process_frame(raw_frame, frame_idx=frame_idx)

            # Module 1: Fire Color Segmentation (YCbCr + HSV + Motion Gating)
            color_res = fire_color.segment_detailed(
                bgr=prep.bgr,
                hsv=prep.hsv,
                ycrcb=prep.ycrcb,
                motion_mask=prep.motion_mask,
            )

            # Module 2: Temporal FFT Flame Flicker Verification
            tracked_rois = fft_analyzer.update(
                color_res.candidates,
                fps=source_fps,
                gray_frame=prep.gray,
                hsv_frame=prep.hsv,
                motion_mask=prep.motion_mask,
            )

            # Module 3: Smoke Detection via 2D Wavelet & Contrast Drop
            smoke_res = smoke_detector.detect(prep, candidate_rois=color_res.candidates)

            # Module 4: Multi-Cue Decision Fusion, Persistence FSM & Alert Snapshot
            decision = fusion_engine.process_frame(
                raw_bgr=prep.bgr,
                frame_idx=frame_idx,
                fire_candidates=color_res.candidates,
                tracked_fire_rois=tracked_rois,
                smoke_result=smoke_res,
                video_name=video_name,
                fps=source_fps,
            )

            processed_count += 1
            frame_elapsed = max(1e-4, time.time() - t_frame_start)
            fps_estimate = 0.9 * fps_estimate + 0.1 * (1.0 / frame_elapsed)

            # Auto-onset tracking: record exact frame where spatial fire or smoke candidates first appear
            has_spatial_candidate = (len(color_res.candidates) > 0) or (smoke_res.verified_blocks_count >= 2)
            if has_spatial_candidate and first_candidate_frame is None:
                first_candidate_frame = frame_idx

            is_alarm_active = (decision.state == AlertState.ALARM)
            frame_predictions.append((frame_idx, is_alarm_active))

            if not use_synthetic and total_file_frames > 0:
                if processed_count % 60 == 0 or processed_count == total_file_frames:
                    pct = (processed_count / total_file_frames) * 100.0
                    print(f" -> [PROGRESS] Evaluated {processed_count}/{total_file_frames} frames ({pct:.1f}%) | Current State: [{decision.state.value}] | Speed: {fps_estimate:.1f} FPS")

            # Render 4-Quadrant Dashboard Canvas
            canvas = dashboard.compose_dashboard(
                raw_bgr=prep.bgr,
                preprocessed=prep,
                decision=decision,
                fire_candidates=color_res.candidates,
                tracked_fire_rois=tracked_rois,
                color_segmentation_res=color_res,
                smoke_result=smoke_res,
                fps_current=fps_estimate,
                scene_desc=scene_desc,
            )

            if writer is not None:
                writer.write(canvas)

            if not headless:
                cv2.imshow(window_name, canvas)
                key = cv2.waitKey(1) & 0xFF
                if key == 27 or key == ord("q"):  # ESC or q
                    print("[INFO] Terminated by user.")
                    break
                elif key == ord("n"):
                    dashboard.nasa_mode = not dashboard.nasa_mode
                    fft_analyzer.nasa_microgravity_mode = dashboard.nasa_mode
                    print(f"[INFO] Toggled NASA Microgravity Mode: {dashboard.nasa_mode}")
                elif key == ord("s"):
                    # Manual snapshot
                    snap_file = f"outputs/alerts/manual_snapshot_f{frame_idx}.jpg"
                    cv2.imwrite(snap_file, canvas)
                    print(f"[INFO] Saved manual snapshot to: {snap_file}")

            if max_frames is not None and processed_count >= max_frames:
                break

    finally:
        total_time = max(1e-3, time.time() - t_start)
        if writer is not None:
            writer.release()
        if not headless:
            cv2.destroyAllWindows()

    print("\n================================================================================")
    print("SESSION EXECUTION SUMMARY:")
    print(f"Total Frames Processed: {processed_count}")
    print(f"Total Time: {total_time:.2f} seconds (Average Effective FPS: {processed_count / total_time:.1f})")
    print(f"Final State: {decision.state.value}")

    # Automatic 4-Metric Benchmark Calculation & Cumulative Logging
    if len(frame_predictions) > 0:
        evaluator = FireSmokeEvaluator()
        bench_result = evaluator.evaluate_uploaded_video(
            video_name=video_name,
            frame_predictions=frame_predictions,
            first_candidate_frame=first_candidate_frame,
            is_negative=is_negative,
            fps=source_fps,
            processing_time_sec=total_time,
            false_alarm_events=fusion_engine.false_alarm_count,
        )
        history_csv_path = evaluator.append_uploaded_benchmark_history(bench_result)

        lat_display = f"{bench_result.time_to_detect_sec:.2f}s" if bench_result.time_to_detect_sec is not None else "N/A"
        print("--------------------------------------------------------------------------------")
        print("100% AUTOMATIC BENCHMARK EVALUATION METRICS (NO MANUAL ONSET REQUIRED):")
        print("--------------------------------------------------------------------------------")
        print(f"1. Frame-Level Precision       : {bench_result.precision:.1f}%")
        print(f"2. Frame-Level Recall          : {bench_result.recall:.1f}%")
        print(f"3. Time-to-Detect (Latency)    : {lat_display} (First candidate: frame #{first_candidate_frame})")
        print(f"4. False Alarm Rate (FAR)      : {bench_result.far_per_hour:.2f} alarms/hour (Events: {bench_result.false_alarm_count})")
        print(f"Cumulative History Appended to : {history_csv_path}")

    print("================================================================================\n")


def main() -> None:
    """Parse command line arguments and launch application."""
    parser = argparse.ArgumentParser(
        description="Early Fire and Smoke Detection CCTV Dashboard (NASA #8 Context)"
    )
    parser.add_argument("--video", type=str, default=None, help="Path to input video file or webcam index")
    parser.add_argument("--is-negative", action="store_true", help="Mark input as negative video to track False Alarm Rate")
    parser.add_argument("--nasa-mode", action="store_true", help="Enable NASA #8 microgravity flame comparison mode")
    parser.add_argument("--synthetic-demo", action="store_true", help="Run with self-contained synthetic video generator")
    parser.add_argument("--headless", action="store_true", help="Run without opening GUI window (for tests/benchmark)")
    parser.add_argument("--max-frames", type=int, default=None, help="Maximum number of frames to execute")
    parser.add_argument("--save-video", type=str, default=None, help="Path to save output dashboard MP4 video")

    args = parser.parse_args()

    # Default to synthetic-demo if no video source is supplied
    if args.video is None and not args.synthetic_demo:
        args.synthetic_demo = True

    run_pipeline(
        video_source=args.video,
        is_negative=args.is_negative,
        nasa_mode=args.nasa_mode,
        synthetic_demo=args.synthetic_demo,
        headless=args.headless,
        max_frames=args.max_frames,
        save_video_path=args.save_video,
    )


if __name__ == "__main__":
    main()
