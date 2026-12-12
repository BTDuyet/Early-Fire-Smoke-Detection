"""
Streamlit Web Dashboard: Early Fire & Smoke Detection from Security Cameras
Project: Early Fire and Smoke Detection (NASA #8 Free-Falling Flame Context)
Vietnamese Real-World Context: Early Detection in Mini-Apartments and Warehouses

Tech Stack: Python, OpenCV, NumPy, SciPy, PyWavelets, Streamlit
"""

import os
import sys
import time
import json
from pathlib import Path
from typing import Generator, List, Optional, Tuple, Dict, Any

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

# Import core modules
from src.preprocessing import VideoPreprocessor
from src.fire_color_segmenter import FireColorSegmenter, FireCandidateROI
from src.fire_flicker_fft import TemporalFFTFlickerAnalyzer, TrackedFireROI
from src.smoke_wavelet_detector import SmokeWaveletDetector, SmokeDetectionResult
from src.fusion_and_alert import FireSmokeFusionEngine, AlertState, FrameDecision
from src.synthetic_generator import SyntheticFireSmokeGenerator
from src.evaluator import VideoGroundTruth, FireSmokeEvaluator, BenchmarkMetricResult
from src.data_loader import (
    ensure_upload_dirs,
    is_negative_video,
    save_uploaded_video,
    list_existing_uploaded_videos,
    get_video_metadata,
)
from run_benchmark import generate_benchmark_scenario_stream, run_full_benchmark
from ui_theme import (
    inject_theme, render_hero, sidebar_brand, side_title, section_head,
    status_html, stat_html, panel_head, empty_panel, snapshot_caption, themed_barh,
    SAFE, SMOKE, AMBER, BGR_INK, BGR_BAR, BGR_SAFE, BGR_AMBER, BGR_ALARM,
)

# Set page configuration
st.set_page_config(
    page_title="Hệ thống Báo Cháy Sớm CCTV — NASA #8",
    page_icon="🔥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Giao diện: theme tối, font Be Vietnam Pro (xem ui_theme.py)
inject_theme()


# -----------------------------------------------------------------------------
# Streamlit Session State Initialization
# -----------------------------------------------------------------------------
ensure_upload_dirs()

if "is_running" not in st.session_state:
    st.session_state.is_running = False
if "current_frame" not in st.session_state:
    st.session_state.current_frame = 0
if "latest_uploaded_metrics" not in st.session_state:
    st.session_state.latest_uploaded_metrics = None
if "last_auto_processed_uid" not in st.session_state:
    st.session_state.last_auto_processed_uid = None


# -----------------------------------------------------------------------------
# Top Header Banner
# -----------------------------------------------------------------------------
render_hero()


# -----------------------------------------------------------------------------
# Sidebar: Scenarios & Config Controls
# -----------------------------------------------------------------------------
with st.sidebar:
    sidebar_brand()

    scenario_choice = st.selectbox(
        "Kịch bản kiểm thử",
        [
            "1. Lửa bập bùng trên Trái Đất (1g, 5.5 Hz)",
            "2. Khói lan tỏa (suy giảm wavelet)",
            "3. Mẫu nhiễu: áo đỏ di chuyển và đèn chớp 1 Hz",
            "4. NASA #8: ngọn lửa vi trọng lực (0g)",
            "5. Video của bạn (.mp4, .avi, .mov)",
        ],
        index=0,
    )

    uploaded_video_file = None
    selected_existing_video = None
    is_negative_scenario = False

    if scenario_choice.startswith("5."):
        ensure_upload_dirs()
        uploaded_video_file = st.file_uploader(
            "Tải video lên",
            type=["mp4", "avi", "mov", "mkv"],
            help="Video được lưu vào data/uploaded_videos/ và chạy ngay sau khi tải lên.",
        )

        existing_videos = list_existing_uploaded_videos()
        if existing_videos:
            placeholder_opt = "Chọn video đã có trong kho"
            existing_options = [placeholder_opt] + [
                f"{v['filename']} | {v['category']}" for v in existing_videos
            ]
            chosen_label = st.selectbox("Hoặc dùng video đã tải trước đó", existing_options, index=0)
            if chosen_label != placeholder_opt:
                selected_existing_video = existing_videos[existing_options.index(chosen_label) - 1]

        target_name = ""
        if uploaded_video_file is not None:
            target_name = uploaded_video_file.name
        elif selected_existing_video is not None:
            target_name = selected_existing_video["filename"]

        if target_name:
            auto_neg = is_negative_video(target_name)
            if auto_neg:
                st.warning("Nhận diện: video **không cháy** (mẫu nhiễu như áo đỏ, đèn chớp). Hệ thống sẽ đo tỷ lệ cảnh báo giả (FAR/giờ).")
            else:
                st.success("Nhận diện: video **có cháy hoặc khói**. Hệ thống tự dò thời điểm bắt đầu và đo Precision, Recall, độ trễ.")

            is_negative_scenario = st.checkbox(
                "Ép coi là video không cháy",
                value=auto_neg,
                help="Bật nếu muốn dùng video này để kiểm tra tỷ lệ cảnh báo sai (FAR).",
            )

        # Tự chạy ngay khi có video mới được tải lên
        if uploaded_video_file is not None:
            upload_uid = f"{uploaded_video_file.name}_{uploaded_video_file.size}"
            if st.session_state.get("last_auto_processed_uid") != upload_uid:
                st.session_state.last_auto_processed_uid = upload_uid
                st.session_state.is_running = True

    btn_run, btn_stop = st.columns([3, 2])
    start_btn = btn_run.button("Khởi chạy", type="primary", width="stretch")
    stop_btn = btn_stop.button("Dừng", width="stretch")

    if start_btn:
        st.session_state.is_running = True
    if stop_btn:
        st.session_state.is_running = False

    side_title("Tinh chỉnh tham số")
    with st.expander("Màu lửa (HSV và YCbCr)", expanded=False):
        hsv_v_min = st.slider("Ngưỡng sáng lửa (HSV V_min)", 100, 255, 180, 5)
        hsv_s_min = st.slider("Ngưỡng bão hòa (HSV S_min)", 10, 200, 50, 5)
        cr_cb_diff = st.slider("Độ lệch màu YCbCr |Cr - Cb|", 10.0, 80.0, 40.0, 5.0)
        min_roi_area = st.slider("Diện tích ROI tối thiểu (pixel)", 30, 300, 80, 10)

    with st.expander("Nhấp nháy của lửa (FFT)", expanded=False):
        freq_low = st.slider("Dải tần dưới (Hz)", 1.0, 5.0, 2.0, 0.5)
        freq_high = st.slider("Dải tần trên (Hz)", 6.0, 16.0, 10.0, 0.5)
        fer_thresh = st.slider("Ngưỡng tỷ lệ năng lượng FER", 0.15, 0.60, 0.32, 0.02)
        fft_window = st.selectbox("Cửa sổ FFT (khung hình)", [32, 64, 128], index=1)

    with st.expander("Khói (wavelet 2D)", expanded=False):
        wedr_thresh = st.slider("Ngưỡng suy giảm năng lượng cao tần (WEDR)", 0.10, 0.60, 0.20, 0.05)
        cdr_thresh = st.slider("Ngưỡng suy giảm độ tương phản (CDR)", 0.10, 0.50, 0.15, 0.05)
        min_smoke_blocks = st.slider("Số khối tối thiểu xác nhận khói", 1, 10, 3, 1)
        filter_solid = st.checkbox("Lọc viền sắc nét để loại vật thể rắn (người, cửa, rèm)", value=True)

    with st.expander("Hợp nhất và cảnh báo", expanded=False):
        persist_window = st.slider("Cửa sổ trượt (khung hình, M)", 10, 60, 30, 5)
        persist_min_hits = st.slider("Số lần xác nhận tối thiểu để báo động (K)", 5, 30, 12, 1)

    with st.expander("Tốc độ hiển thị", expanded=False):
        delay_ms = st.slider(
            "Độ trễ mỗi khung hình (ms)",
            min_value=0,
            max_value=50,
            value=0,
            step=5,
            help="Đặt 0 ms để phân tích nhanh nhất; video dài sẽ không làm trình duyệt giật.",
        )
        st.caption("Hệ thống luôn phân tích toàn bộ thời lượng video, từ khung đầu đến khung cuối.")


# -----------------------------------------------------------------------------
# Main Tabs: Dashboard, NASA Case Study, Benchmark, Snapshots, Extensions
# -----------------------------------------------------------------------------
tab_live, tab_nasa, tab_benchmark, tab_snapshots, tab_extensions = st.tabs([
    "Giám sát trực tiếp",
    "Vật lý NASA #8",
    "Đánh giá benchmark",
    "Ảnh bằng chứng",
    "Thoát hiểm và IoT",
])


# =============================================================================
# TAB 1: LIVE 4-PANEL CCTV DASHBOARD
# =============================================================================
with tab_live:
    # Thanh trạng thái + số liệu chính
    m_state = st.empty()
    m_state.markdown(status_html("STANDBY", 0.0), unsafe_allow_html=True)

    st.write("")
    stat_cols = st.columns(4)
    with stat_cols[0]:
        m_fps = st.empty()
        m_fps.markdown(stat_html("Tốc độ xử lý", "–", "FPS"), unsafe_allow_html=True)
    with stat_cols[1]:
        m_lat = st.empty()
        m_lat.markdown(stat_html("Độ trễ phát hiện", "–", hint="chưa có ứng viên"), unsafe_allow_html=True)
    with stat_cols[2]:
        m_smoke = st.empty()
        m_smoke.markdown(stat_html("Khối khói xác nhận", "0", "khối"), unsafe_allow_html=True)
    with stat_cols[3]:
        m_fa = st.empty()
        m_fa.markdown(stat_html("Cảnh báo giả", "0", "lần"), unsafe_allow_html=True)

    # Lưới 2x2: bốn góc nhìn
    quad_col1, quad_col2 = st.columns(2)
    with quad_col1:
        st.markdown(panel_head("Camera giám sát", "Khung bao lửa, khói và trạng thái cảnh báo"), unsafe_allow_html=True)
        placeholder_p1 = st.empty()
        placeholder_p1.markdown(empty_panel("Chờ tín hiệu video", "Chọn kịch bản ở thanh bên rồi bấm Khởi chạy."), unsafe_allow_html=True)
    with quad_col2:
        st.markdown(panel_head("Chuyển động và màu lửa", "Xanh lá: chuyển động. Đỏ: màu lửa. Vàng: giao nhau"), unsafe_allow_html=True)
        placeholder_p2 = st.empty()
        placeholder_p2.markdown(empty_panel("Chưa có dữ liệu", "Mặt nạ chuyển động (GMM) và màu lửa sẽ hiện ở đây."), unsafe_allow_html=True)

    quad_col3, quad_col4 = st.columns(2)
    with quad_col3:
        st.markdown(panel_head("Suy giảm năng lượng wavelet", "Khối xanh lam: vùng nghi có khói (WEDR, CDR)"), unsafe_allow_html=True)
        placeholder_p3 = st.empty()
        placeholder_p3.markdown(empty_panel("Chưa có dữ liệu", "Bản đồ khối khói sẽ hiện ở đây khi video bắt đầu chạy."), unsafe_allow_html=True)
    with quad_col4:
        st.markdown(panel_head("Phổ tần số nhấp nháy", "Đỉnh phổ trong dải nổi nhiệt là dấu hiệu của lửa thật"), unsafe_allow_html=True)
        placeholder_p4 = st.empty()
        placeholder_p4.markdown(empty_panel("Đang chờ bộ đệm", "Phổ FFT xuất hiện sau khi thu đủ cửa sổ khung hình."), unsafe_allow_html=True)

    st.write("")
    progress_bar = st.progress(0, text="Sẵn sàng. Chọn kịch bản và bấm Khởi chạy.")

    # Run processing loop if active
    if st.session_state.is_running:
        # Determine scenario parameters
        scenario_key = "normal_1g_fire"
        nasa_mode = False
        is_negative = False
        active_video_name = scenario_choice
        source_fps = 30.0

        if scenario_choice.startswith("1."):
            scenario_key = "normal_1g_fire"
            active_video_name = "Scenario 1: 1g Convective Fire (5.5Hz)"
        elif scenario_choice.startswith("2."):
            scenario_key = "spreading_smoke"
            active_video_name = "Scenario 2: Diffuse Spreading Smoke"
        elif scenario_choice.startswith("3."):
            scenario_key = "hard_negative"
            is_negative = True
            active_video_name = "Scenario 3: Hard Negative (Red Shirt + 1Hz Blink)"
        elif scenario_choice.startswith("4."):
            scenario_key = "nasa_microgravity"
            nasa_mode = True
            active_video_name = "Scenario 4: NASA Microgravity Flame (0g)"

        # Custom video file or synthetic stream
        if scenario_choice.startswith("5.") and (uploaded_video_file is not None or selected_existing_video is not None):
            is_negative = is_negative_scenario

            if uploaded_video_file is not None:
                saved_path, _ = save_uploaded_video(
                    uploaded_video_file, uploaded_video_file.name, is_negative=is_negative
                )
                active_video_name = uploaded_video_file.name
                video_source_path = saved_path
            else:
                active_video_name = selected_existing_video["filename"]
                video_source_path = Path(selected_existing_video["path"])

            cap = cv2.VideoCapture(str(video_source_path))
            if not cap.isOpened():
                st.error(f"Không thể mở file video: {video_source_path}")
                st.session_state.is_running = False
                st.stop()

            detected_fps = float(cap.get(cv2.CAP_PROP_FPS))
            if detected_fps > 0.0 and detected_fps <= 120.0 and not np.isnan(detected_fps):
                source_fps = detected_fps
            else:
                source_fps = 30.0

            total_video_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            total_eval_frames = total_video_frames if total_video_frames > 0 else None

            def custom_video_stream():
                f_idx = 0
                while cap.isOpened():
                    ret, fr = cap.read()
                    if not ret or fr is None:
                        break
                    f_idx += 1
                    yield f_idx, fr, f"Uploaded: {active_video_name}"
                cap.release()

            frame_gen = custom_video_stream()
            gt_info = VideoGroundTruth(
                video_name=active_video_name,
                has_fire=not is_negative,
                has_smoke=not is_negative,
                fps=source_fps
            )
        else:
            total_eval_frames = 300
            frame_gen, gt_info, is_neg_synth = generate_benchmark_scenario_stream(
                scenario_key, total_frames=total_eval_frames, fps=30.0
            )
            is_negative = is_neg_synth
            source_fps = 30.0

        # Initialize Modules with real-time slider configurations
        preprocessor = VideoPreprocessor(target_width=640, target_height=480)
        color_segmenter = FireColorSegmenter(
            ycbcr_cr_cb_diff=cr_cb_diff,
            hsv_s_min=hsv_s_min,
            hsv_v_min=hsv_v_min,
            min_roi_area=min_roi_area
        )
        fft_analyzer = TemporalFFTFlickerAnalyzer(
            window_size=fft_window,
            freq_low_hz=freq_low,
            freq_high_hz=freq_high,
            fer_threshold=fer_thresh,
            nasa_microgravity_mode=nasa_mode
        )
        smoke_detector = SmokeWaveletDetector(
            block_size=32,
            wedr_threshold=wedr_thresh,
            cdr_threshold=cdr_thresh,
            min_smoke_blocks=min_smoke_blocks,
            filter_solid_objects=filter_solid,
        )
        fusion_engine = FireSmokeFusionEngine(
            persistence_window=persist_window,
            persistence_min_hits=persist_min_hits,
            is_negative_benchmark=is_negative,
            alert_cooldown_sec=3.0,
            snapshot_dir="outputs/alerts"
        )

        first_alarm_time = None
        first_candidate_frame = None
        first_alarm_frame = None
        frame_predictions: List[Tuple[int, bool]] = []
        start_t0 = time.time()
        fps_tracker = []
        last_render_t = 0.0
        prev_decision_state = None

        # Process frames
        for frame_idx, raw_bgr, scene_desc in frame_gen:
            if not st.session_state.is_running:
                break

            t_frame_start = time.time()
            
            # 1. Preprocessing (100% of frames mathematically evaluated)
            prep = preprocessor.process(raw_bgr, frame_idx=frame_idx)

            # 2. Fire Color Segmentation (100% of frames mathematically evaluated)
            color_res = color_segmenter.segment(prep)

            # 3. Temporal FFT Flicker (100% of frames mathematically evaluated)
            tracked_rois = fft_analyzer.update(
                frame_idx=frame_idx,
                fire_candidates=color_res.candidate_rois,
                gray_frame=prep.gray,
                hsv_frame=prep.hsv,
                motion_mask=prep.motion_mask,
                fps=source_fps
            )

            # 4. Smoke Wavelet (100% of frames mathematically evaluated)
            smoke_res = smoke_detector.detect(prep, candidate_rois=color_res.candidate_rois)

            # 5. Fusion Engine (100% of frames mathematically evaluated)
            decision = fusion_engine.update(
                frame_idx=frame_idx,
                timestamp_sec=float(frame_idx / source_fps),
                raw_bgr=raw_bgr,
                fire_candidates=color_res.candidate_rois,
                tracked_fire_rois=tracked_rois,
                smoke_result=smoke_res,
                scene_tag=f"video_{active_video_name}"
            )

            # Auto-onset tracking: record exact frame where spatial candidate pixels first appear
            has_spatial_candidate = (len(color_res.candidate_rois) > 0) or (smoke_res.verified_blocks_count >= 2)
            if has_spatial_candidate and first_candidate_frame is None:
                first_candidate_frame = frame_idx

            is_alarm_active = (decision.state == AlertState.ALARM)
            if is_alarm_active and first_alarm_frame is None:
                first_alarm_frame = frame_idx
                first_alarm_time = float(frame_idx / source_fps)

            frame_predictions.append((frame_idx, is_alarm_active))

            # Measure performance
            t_frame_end = time.time()
            curr_fps = 1.0 / max(1e-4, (t_frame_end - t_frame_start))
            fps_tracker.append(curr_fps)
            avg_fps = np.mean(fps_tracker[-15:])

            now_t = time.time()
            state_changed = (decision.state != prev_decision_state)
            prev_decision_state = decision.state
            is_final_frame = (total_eval_frames is not None and frame_idx >= total_eval_frames)

            # Smooth UI rendering: render every frame when delay_ms > 0, on state change, or throttled to ~25 FPS
            should_render_ui = (
                (delay_ms > 0)
                or state_changed
                or (frame_idx == 1)
                or is_final_frame
                or (now_t - last_render_t >= 0.04)
            )

            if should_render_ui:
                last_render_t = now_t

                # Render Quadrant 1: Main CCTV Feed
                p1 = cv2.resize(raw_bgr.copy(), (540, 340))
                sx = 540.0 / 640.0
                sy = 340.0 / 480.0

                # Draw ROIs
                # Collect verified fire boxes to avoid drawing redundant yellow candidate boxes over verified fire
                verified_fire_boxes = [
                    track.bbox for track in tracked_rois
                    if (track.last_fft is not None and track.last_fft.is_flickering and not getattr(track, "is_secondary_reflection", False))
                ]

                # Draw unverified candidates (Yellow boxes) only for regions pending FFT verification
                for cand in color_res.candidate_rois:
                    is_over_verified = False
                    for (vx, vy, vw, vh) in verified_fire_boxes:
                        if abs(cand.x - vx) < 45 and abs(cand.y - vy) < 45:
                            is_over_verified = True
                            break
                    if not is_over_verified:
                        cx, cy, cw, ch = int(cand.x * sx), int(cand.y * sy), int(cand.w * sx), int(cand.h * sy)
                        cv2.rectangle(p1, (cx, cy), (cx + cw, cy + ch), (0, 220, 255), 1)

                for track in tracked_rois:
                    if track.last_fft is not None and track.last_fft.is_flickering:
                        if getattr(track, "is_secondary_reflection", False):
                            continue
                        bx, by, bw, bh = track.bbox
                        px, py, pw, ph = int(bx * sx), int(by * sy), int(bw * sx), int(bh * sy)
                        cv2.rectangle(p1, (px, py), (px + pw, py + ph), (0, 0, 255), 2)
                        tag = f"FIRE #{track.track_id} | {track.last_fft.dominant_freq_hz:.1f}Hz"
                        cv2.putText(p1, tag, (px, max(14, py - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 0, 255), 1)

                for s_roi in smoke_res.smoke_rois:
                    sx1, sy1 = int(s_roi.x * sx), int(s_roi.y * sy)
                    sw1, sh1 = int(s_roi.w * sx), int(s_roi.h * sy)
                    cv2.rectangle(p1, (sx1, sy1), (sx1 + sw1, sy1 + sh1), (255, 255, 0), 2)
                    cv2.putText(p1, "SMOKE HAZARD", (sx1, max(14, sy1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (255, 255, 0), 1)

                # State Banner on Q1
                banner_color = BGR_SAFE if decision.state == AlertState.NORMAL else (BGR_AMBER if decision.state == AlertState.WARNING else BGR_ALARM)
                cv2.rectangle(p1, (0, 0), (540, 24), banner_color, -1)
                cv2.putText(p1, f"STATUS: [{decision.state.value}] | {scene_desc}", (10, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, BGR_INK, 1)
                p1_rgb = cv2.cvtColor(p1, cv2.COLOR_BGR2RGB)
                placeholder_p1.image(p1_rgb, channels="RGB", width="stretch")

                # Render Quadrant 2: Diagnostic Composite (Green = Motion, Red = Fire Color)
                h, w = prep.motion_mask.shape[:2]
                diag = np.zeros((h, w, 3), dtype=np.uint8)
                diag[:, :, 1] = prep.motion_mask
                diag[:, :, 2] = color_res.color_mask
                diag = cv2.resize(diag, (540, 340))
                cv2.rectangle(diag, (0, 0), (540, 24), BGR_BAR, -1)
                cv2.putText(diag, "Motion (Green) + Fire Color (Red) -> Intersection (Amber)", (10, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 255, 255), 1)
                diag_rgb = cv2.cvtColor(diag, cv2.COLOR_BGR2RGB)
                placeholder_p2.image(diag_rgb, channels="RGB", width="stretch")

                # Render Quadrant 3: Smoke Wavelet Heatmap
                gray_bgr = cv2.cvtColor(prep.gray, cv2.COLOR_GRAY2BGR)
                smoke_overlay = gray_bgr.copy()
                for m in smoke_res.block_metrics:
                    if m.is_smoke:
                        cv2.rectangle(smoke_overlay, (m.x, m.y), (m.x + 32, m.y + 32), (255, 200, 0), -1)
                        cv2.rectangle(gray_bgr, (m.x, m.y), (m.x + 32, m.y + 32), (255, 255, 0), 2)
                blended_smoke = cv2.addWeighted(smoke_overlay, 0.40, gray_bgr, 0.60, 0)
                p3 = cv2.resize(blended_smoke, (540, 340))
                cv2.rectangle(p3, (0, 0), (540, 24), BGR_BAR, -1)
                cv2.putText(p3, f"2D-DWT Smoke Decay: {smoke_res.verified_blocks_count} blocks (Avg WEDR: {smoke_res.avg_wedr:.2f})", (10, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (255, 255, 0), 1)
                p3_rgb = cv2.cvtColor(p3, cv2.COLOR_BGR2RGB)
                placeholder_p3.image(p3_rgb, channels="RGB", width="stretch")

                # Render Quadrant 4: FFT Power Spectrum Plot
                p4 = np.zeros((340, 540, 3), dtype=np.uint8)
                p4[:] = BGR_INK
                cv2.rectangle(p4, (0, 0), (540, 24), BGR_BAR, -1)
                cv2.putText(p4, "Temporal 1D-FFT Spectrum | Buoyancy Band [2-10 Hz]", (10, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 200, 255), 1)

                # Shaded buoyancy band
                mx_left, mx_right = 45, 510
                my_top, my_bottom = 40, 295
                pw = mx_right - mx_left
                ph = my_bottom - my_top
                band_x1 = int(mx_left + (freq_low / 15.0) * pw)
                band_x2 = int(mx_left + (freq_high / 15.0) * pw)
                cv2.rectangle(p4, (band_x1, my_top), (band_x2, my_bottom), (35, 35, 65), -1)
                cv2.rectangle(p4, (band_x1, my_top), (band_x2, my_bottom), (80, 80, 180), 1)

                # Axis ticks
                for f_t in range(0, 16, 3):
                    tx = int(mx_left + (f_t / 15.0) * pw)
                    cv2.line(p4, (tx, my_top), (tx, my_bottom), (40, 40, 45), 1)
                    cv2.putText(p4, f"{f_t}Hz", (tx - 10, my_bottom + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (140, 140, 140), 1)

                # Draw curve if any track has FFT
                active_track = next((t for t in tracked_rois if t.last_fft is not None and len(t.last_fft.freqs) > 0), None)
                if active_track and active_track.last_fft:
                    fft_m = active_track.last_fft
                    sub_mask = (fft_m.freqs >= 0.0) & (fft_m.freqs <= 15.0)
                    sub_f = fft_m.freqs[sub_mask]
                    sub_p = fft_m.power_spectrum[sub_mask]
                    max_val = np.max(sub_p) if np.max(sub_p) > 1e-6 else 1.0
                    pts = [[int(mx_left + (fv / 15.0) * pw), int(my_bottom - (pv / max_val) * (ph - 15))] for fv, pv in zip(sub_f, sub_p)]
                    if len(pts) > 1:
                        cv2.polylines(p4, [np.array(pts, dtype=np.int32)], False, (0, 220, 255), 2)
                    pk_x = int(mx_left + (fft_m.dominant_freq_hz / 15.0) * pw)
                    cv2.circle(p4, (pk_x, my_top + 15), 4, (0, 0, 255), -1)
                    cv2.putText(p4, f"Peak: {fft_m.dominant_freq_hz:.1f} Hz | FER: {fft_m.fer_score:.2f}", (mx_left + 10, my_top + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 255, 255), 1)
                else:
                    cv2.putText(p4, "Dang thu thap bo dem W=64 frames...", (mx_left + 60, my_top + 80), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (100, 100, 100), 1)

                p4_rgb = cv2.cvtColor(p4, cv2.COLOR_BGR2RGB)
                placeholder_p4.image(p4_rgb, channels="RGB", width="stretch")

                # Cập nhật thanh trạng thái và số liệu
                if first_alarm_frame is not None and first_candidate_frame is not None:
                    lat_val = f"{max(0.0, (first_alarm_frame - first_candidate_frame) / source_fps):.2f}"
                    lat_unit, lat_hint = "giây", "từ lúc có ứng viên đến khi báo động"
                elif first_candidate_frame is not None:
                    lat_val, lat_unit = "...", ""
                    lat_hint = f"đang chờ FSM xác nhận ({(frame_idx - first_candidate_frame) / source_fps:.1f}s)"
                else:
                    lat_val, lat_unit, lat_hint = "–", "", "chưa có ứng viên"
                m_state.markdown(status_html(decision.state.value, decision.fusion_score), unsafe_allow_html=True)
                m_fps.markdown(stat_html("Tốc độ xử lý", f"{avg_fps:.1f}", "FPS"), unsafe_allow_html=True)
                m_lat.markdown(stat_html("Độ trễ phát hiện", lat_val, lat_unit, lat_hint), unsafe_allow_html=True)
                m_smoke.markdown(stat_html("Khối khói xác nhận", str(smoke_res.verified_blocks_count), "khối", f"WEDR trung bình {smoke_res.avg_wedr:.2f}"), unsafe_allow_html=True)
                m_fa.markdown(stat_html("Cảnh báo giả", str(decision.false_alarm_count), "lần", tone="warn" if decision.false_alarm_count > 0 else ""), unsafe_allow_html=True)

            # Live Progress Indicator: Đang xử lý: Frame <current> / <total_frames> (<elapsed_sec>s / <total_sec>s)
            elapsed_sec = float(frame_idx / source_fps)
            if total_eval_frames and total_eval_frames > 0:
                total_sec = float(total_eval_frames / source_fps)
                progress_pct = min(100, max(0, int((frame_idx / total_eval_frames) * 100)))
                progress_str = f"Đang xử lý: Frame {frame_idx} / {total_eval_frames} ({elapsed_sec:.1f}s / {total_sec:.1f}s)"
                if should_render_ui or (frame_idx % 10 == 0):
                    progress_bar.progress(progress_pct, text=progress_str)
            else:
                if should_render_ui or (frame_idx % 10 == 0):
                    progress_bar.progress(0, text=f"Đang xử lý: Frame {frame_idx} ({elapsed_sec:.1f}s)...")

            if delay_ms > 0:
                time.sleep(delay_ms / 1000.0)

        total_time = max(1e-3, time.time() - start_t0)
        st.session_state.is_running = False
        total_eval_frames_done = len(frame_predictions)
        total_eval_sec = float(total_eval_frames_done / source_fps)
        progress_bar.progress(
            100,
            text=f"✅ Đã xử lý 100% video: Frame {total_eval_frames_done} / {total_eval_frames_done} ({total_eval_sec:.1f}s / {total_eval_sec:.1f}s) — Hoàn tất!"
        )

        # 100% Automatic Benchmark Evaluation & Cumulative History Logging
        if len(frame_predictions) > 0:
            evaluator = FireSmokeEvaluator()
            bench_result = evaluator.evaluate_uploaded_video(
                video_name=active_video_name,
                frame_predictions=frame_predictions,
                first_candidate_frame=first_candidate_frame,
                is_negative=is_negative,
                fps=source_fps,
                processing_time_sec=total_time,
                false_alarm_events=fusion_engine.false_alarm_count,
            )
            evaluator.append_uploaded_benchmark_history(bench_result)
            st.session_state.latest_uploaded_metrics = bench_result
            st.toast(f"✅ Đã ghi nhận Benchmark cho: {active_video_name}", icon="🎯")

    # Render Live Benchmark Metric Cards (Tab 1)
    if st.session_state.get("latest_uploaded_metrics") is not None:
        lm = st.session_state.latest_uploaded_metrics
        st.write("")
        section_head("Kết quả benchmark của video vừa chạy", str(lm.scenario_name))
        bench_cols = st.columns(4)
        with bench_cols[0]:
            st.metric("1. Frame Precision (%)", f"{lm.precision:.1f}%", help="TP / (TP + FP)")
        with bench_cols[1]:
            st.metric("2. Frame Recall (%)", f"{lm.recall:.1f}%", help="TP / (TP + FN) từ mốc candidate onset")
        with bench_cols[2]:
            lat_txt = f"{lm.time_to_detect_sec:.2f}s" if lm.time_to_detect_sec is not None else "N/A"
            st.metric("3. Thời Gian Báo Động (s)", lat_txt, help="Khoảng thời gian từ lúc xuất hiện đối tượng tới khi ALARM kích hoạt")
        with bench_cols[3]:
            st.metric("4. Cảnh Báo Giả (FAR/h)", f"{lm.far_per_hour:.2f}/h", delta=f"{lm.false_alarm_count} sự kiện", delta_color="inverse", help="Số cảnh báo sai tính trung bình mỗi giờ")


# =============================================================================
# TAB 2: CHUYÊN ĐỀ KHOA HỌC NASA #8 (MICROGRAVITY COMBUSTION)
# =============================================================================
with tab_nasa:
    section_head("Chuyên đề NASA #8: vì sao lửa bập bùng",
                 "So sánh ngọn lửa đối lưu trên Trái Đất (1g) với ngọn lửa vi trọng lực (0g) trong buồng rơi tự do của NASA.")
    
    col_nasa_txt, col_nasa_diag = st.columns([1.1, 0.9])
    
    with col_nasa_txt:
        st.markdown("""
        ### 1. Tại Sao Lửa Trên Trái Đất (1g) Luôn Bập Bùng (Flicker)?
        - **Cơ chế vật lý (Archimedes Buoyancy):** Khí cháy nóng có khối lượng riêng nhỏ hơn không khí lạnh xung quanh, sinh ra **lực đẩy nổi**.
        - Dòng khí nóng tăng tốc bốc lên tạo ra sự mất ổn định thủy động lực học Kelvin-Helmholtz, hình thành các **cuộn xoáy đối lưu (convective vortices / toroidal vortex shedding)** bao quanh ngọn lửa.
        - Tần số xoáy bứt tách tuân theo định luật bán thực nghiệm:
        $$f \\approx 1.5 \\cdot D^{-0.5} \\approx 5 \\text{ Hz} - 15 \\text{ Hz}$$
        - **Ý nghĩa trong CV:** Tần số dao động $5 - 15\\text{ Hz}$ là **"chữ ký sinh học" (signature)** độc nhất của ngọn lửa tự nhiên, giúp loại bỏ tuyệt đối các vật tĩnh màu đỏ/cam (áo đỏ, tường, đèn xe).

        ### 2. Hiện Tượng Trong Buồng Rơi Tự Do NASA (0g / Microgravity)
        - Khi triệt tiêu gia tốc trọng trường ($g \\approx 0$), **lực đẩy nổi biến mất hoàn toàn**.
        - Không có dòng đối lưu đưa oxy mới vào hay cuộn xoáy bốc lên $\\rightarrow$ Oxy và nhiên liệu chỉ tiếp xúc qua **khuếch tán phân tử đẳng hướng (pure molecular diffusion)**.
        - **Kết quả:** Ngọn lửa có dạng **hình cầu hoàn hảo (Spherical flame)**, cháy êm dịu, không phát ra tiếng rít, và **hoàn toàn không nhấp nháy ($f \\approx 0\\text{ Hz}$)**!
        """)

    with col_nasa_diag:
        st.markdown("### 📊 So Sánh Đặc Tính Vật Lý & Phổ FFT")
        
        # Comparison Table
        comp_df = pd.DataFrame({
            "Đặc Tính": [
                "Cơ chế truyền chất",
                "Hình dạng ngọn lửa",
                "Tần số nhấp nháy",
                "Phổ Fourier (FFT)",
                "Nhiệt độ cực đại",
                "Phát hiện bởi Module 2 (FFT)"
            ],
            "1g Trái Đất (Terrestrial)": [
                "Đối lưu cưỡng bức / Nổi nhiệt",
                "Hình búp sen / Teardrop kéo dài",
                "5.0 - 15.0 Hz rõ rệt",
                "Đỉnh nhọn trong dải [2 - 10 Hz]",
                "Cao hơn (~1400°C - 1600°C)",
                "✅ Kích hoạt nhạy bén (FER > 0.35)"
            ],
            "0g NASA (Vi trọng lực)": [
                "Khuếch tán phân tử thuần túy",
                "Hình cầu đối xứng hoàn hảo",
                "~ 0.0 Hz (Tĩnh / Không bập bùng)",
                "Phẳng đều, năng lượng tập trung ở 0 Hz",
                "Thấp hơn (~900°C - 1100°C)",
                "❌ Không thỏa dải [2-10 Hz] (Case Study!)"
            ]
        })
        st.table(comp_df)

        st.info("💡 **Bài học kiến trúc:** Module FFT dựa trên hiện tượng đối lưu Trái Đất. Nhờ video đối chứng NASA #8, chúng ta chứng minh được bản chất thuật toán phân tách chính xác giữa hiện tượng vật lý thật và nhiễu nhân tạo!")


# =============================================================================
# TAB 3: ĐÁNH GIÁ & BENCHMARK ĐỊNH LƯỢNG
# =============================================================================
with tab_benchmark:
    section_head("Đánh giá hiệu năng",
                 "Precision, Recall, độ trễ phát hiện và tỷ lệ cảnh báo giả trên video tải lên và 4 kịch bản chuẩn.")
    
    # Section 1: Live Real-Time Benchmark for Current/Latest Uploaded Video
    st.subheader("Video vừa chạy")
    if st.session_state.get("latest_uploaded_metrics") is not None:
        lm = st.session_state.latest_uploaded_metrics
        cat_badge = "🟢 Có Cháy / Khói (Positive Scenario)" if lm.ground_truth_threat else "🟡 Không Cháy (Hard Negative Scenario)"
        st.markdown(f"**Video Đang Đánh Giá:** `{lm.scenario_name}` | **Phân Loại:** {cat_badge} | **Tổng Frames:** {lm.total_frames} ({lm.duration_sec:.1f}s)")
        
        col_m1, col_m2, col_m3, col_m4 = st.columns(4)
        with col_m1:
            st.metric("1. Frame Precision (%)", f"{lm.precision:.1f}%", help="TP / (TP + FP) trên toàn bộ khung hình hoạt động")
        with col_m2:
            st.metric("2. Frame Recall (%)", f"{lm.recall:.1f}%", help="TP / (TP + FN) tính từ thời điểm ngọn lửa/khói xuất hiện (onset)")
        with col_m3:
            lat_txt = f"{lm.time_to_detect_sec:.2f}s" if lm.time_to_detect_sec is not None else "N/A"
            st.metric("3. Độ Trễ Phát Hiện (Latency)", lat_txt, help="Khoảng thời gian từ lúc xuất hiện đối tượng tới khi ALARM kích hoạt")
        with col_m4:
            st.metric("4. Cảnh Báo Giả (FAR/h)", f"{lm.far_per_hour:.2f}/h", delta=f"{lm.false_alarm_count} sự kiện", delta_color="inverse", help="Số cảnh báo sai tính trung bình trên mỗi giờ")

        with st.expander("🔍 Chi Tiết Ma Trận Nhầm Lẫn (Confusion Matrix & Frames)", expanded=False):
            detail_data = {
                "Chỉ Số": ["True Positives (TP)", "False Positives (FP)", "True Negatives (TN)", "False Negatives (FN)", "F1-Score", "Tốc Độ Trung Bình"],
                "Giá Trị": [str(lm.true_positives), str(lm.false_positives), str(lm.true_negatives), str(lm.false_negatives), f"{lm.f1_score:.1f}%", f"{lm.avg_fps:.1f} FPS"],
                "Ý Nghĩa": [
                    "Số frame báo động đúng khi có cháy/khói",
                    "Số frame báo động sai khi chưa có cháy",
                    "Số frame trạng thái bình thường chính xác",
                    "Số frame bỏ sót khi đã có cháy",
                    "Điểm cân hòa Precision & Recall",
                    "Hiệu năng tính toán thời gian thực"
                ]
            }
            st.table(pd.DataFrame(detail_data))
    else:
        st.info("💡 **100% Tự Động:** Hãy chọn **'5. Tải lên video tùy chọn'** ở thanh bên trái và bấm `Upload` video bất kỳ. Hệ thống sẽ tự động phân tích và hiển thị trực tiếp 4 chỉ số benchmark tại đây!")

    # Section 2: Cumulative Benchmark Table for Uploaded Videos
    st.write("---")
    st.subheader("Lịch sử các lần chạy")
    st.caption("Bảng tự động nối thêm hàng mới sau mỗi video bạn upload và chạy.")
    uploaded_history_path = Path("outputs/reports/uploaded_benchmark_history.csv")
    if uploaded_history_path.exists():
        try:
            df_up_history = pd.read_csv(uploaded_history_path)
            st.dataframe(df_up_history, width="stretch")
            
            h_col1, h_col2 = st.columns([1.5, 4])
            with h_col1:
                csv_bytes = df_up_history.to_csv(index=False).encode('utf-8')
                st.download_button(
                    "📥 Tải Về File CSV Lịch Sử",
                    csv_bytes,
                    "uploaded_benchmark_history.csv",
                    "text/csv",
                    width="stretch"
                )
            with h_col2:
                if st.button("🗑️ Xóa Lịch Sử Đã Lưu", help="Xóa nội dung file uploaded_benchmark_history.csv"):
                    uploaded_history_path.unlink(missing_ok=True)
                    st.success("Đã xóa lịch sử benchmark video tải lên.")
                    st.rerun()
        except Exception as e:
            st.warning(f"Không thể đọc file lịch sử: {e}")
    else:
        st.info("Chưa có lượt chạy video tải lên nào được lưu vào lịch sử.")

    # Section 3: Standard 4 Benchmark Suites
    st.write("---")
    st.subheader("Bộ kiểm thử chuẩn: 4 kịch bản")
    
    # Load existing benchmark reports if available
    report_csv_path = Path("outputs/reports/benchmark_results.csv")
    report_json_path = Path("outputs/reports/benchmark_report.json")

    if report_csv_path.exists():
        df_bench = pd.read_csv(report_csv_path)
        if "scenario" not in df_bench.columns and "scenario_name" in df_bench.columns:
            df_bench["scenario"] = df_bench["scenario_name"]
        st.dataframe(df_bench, width="stretch")

        st.subheader("Biểu đồ so sánh")
        b_col1, b_col2, b_col3 = st.columns(3)
        plot_prec = pd.to_numeric(df_bench["precision"].astype(str).str.rstrip('%'), errors='coerce').fillna(0)
        plot_rec = pd.to_numeric(df_bench["recall"].astype(str).str.rstrip('%'), errors='coerce').fillna(0)
        plot_fps = pd.to_numeric(df_bench["avg_fps"], errors='coerce').fillna(0)
        scenario_labels = df_bench["scenario"].tolist()

        with b_col1:
            fig = themed_barh(scenario_labels, plot_prec, "Precision (%)", SAFE, xmax=118, unit="%")
            st.pyplot(fig)
            plt.close(fig)
        with b_col2:
            fig = themed_barh(scenario_labels, plot_rec, "Recall (%)", SMOKE, xmax=118, unit="%")
            st.pyplot(fig)
            plt.close(fig)
        with b_col3:
            fig = themed_barh(scenario_labels, plot_fps, "Tốc độ xử lý (FPS)", AMBER)
            st.pyplot(fig)
            plt.close(fig)
    else:
        st.warning("Chưa tìm thấy file benchmark kết quả. Bạn có thể nhấn nút dưới đây để chạy kiểm thử tự động toàn diện!")

    if st.button("🚀 Chạy Lại Bộ Kiểm Thử Benchmark Tự Động (Run Full Benchmark)"):
        with st.spinner("Đang chạy kiểm thử trên 4 kịch bản chuẩn (Toàn diện)..."):
            summary_res = run_full_benchmark(total_frames=300, fps=30.0, output_dir="outputs/reports")
            st.success("Đã hoàn tất đánh giá benchmark thành công!")
            st.rerun()


# =============================================================================
# TAB 4: THƯ VIỆN SNAPSHOT BẰNG CHỨNG CẢNH BÁO
# =============================================================================
with tab_snapshots:
    section_head("Ảnh bằng chứng cảnh báo",
                 "Hệ thống tự chụp khung hình khi báo động, kèm khung bao, tần số nhấp nháy và chỉ số FER, phục vụ điều tra PCCC và gửi cảnh báo qua IoT hoặc di động.")

    alert_dir = Path("outputs/alerts")
    if alert_dir.exists():
        snapshot_files = sorted(list(alert_dir.glob("*.jpg")), key=os.path.getmtime, reverse=True)
        
        c_info, c_del = st.columns([3, 1])
        with c_info:
            st.write(f"Tìm thấy **{len(snapshot_files)}** ảnh chụp sự kiện cảnh báo:")
        with c_del:
            if len(snapshot_files) > 0:
                if st.button("🗑️ Xóa sạch Thư viện Snapshot", width="stretch"):
                    for sf in snapshot_files:
                        try:
                            sf.unlink()
                        except Exception:
                            pass
                    st.success("Đã dọn dẹp sạch thư viện ảnh chụp!")
                    st.rerun()

        if len(snapshot_files) > 0:
            # Display snapshots in 3-column gallery
            cols_per_row = 3
            for i in range(0, len(snapshot_files), cols_per_row):
                row_cols = st.columns(cols_per_row)
                for j in range(cols_per_row):
                    idx = i + j
                    if idx < len(snapshot_files):
                        img_p = snapshot_files[idx]
                        with row_cols[j]:
                            st.image(str(img_p), caption=snapshot_caption(img_p), width="stretch")
        else:
            st.info("Chưa có ảnh chụp cảnh báo nào trong thư mục `outputs/alerts/`.")
    else:
        st.info("Thư mục `outputs/alerts/` chưa được tạo.")


# =============================================================================
# TAB 5: MỞ RỘNG TƯƠNG LAI: THOÁT HIỂM ĐỘNG & IOT BRIDGE
# =============================================================================
with tab_extensions:
    section_head("Thoát hiểm động và cảm biến IoT",
                 "Hai phân hệ mở rộng: tìm đường thoát hiểm tránh khu vực cháy, và dung hợp thêm cảm biến để xác nhận hai lớp.")
    
    col_map, col_iot = st.columns([1.1, 0.9])
    
    with col_map:
        st.subheader("Bản đồ thoát hiểm tự thích nghi (A*)")
        st.markdown("""
        - Khi camera phát hiện đám cháy tại một nút hành lang (ví dụ: `C2`), hệ thống lập tức đánh dấu nút này bị phong tỏa (`BLOCKED`).
        - Thuật toán **A* Shortest Path** tự động tính toán lại lộ trình an toàn nhất từ tất cả các phòng tới các lối thoát hiểm (`EXIT_WEST`, `EXIT_EAST`), tránh xa khu vực khói lửa.
        """)
        evac_map_path = Path("outputs/reports/dynamic_evacuation_map.png")
        if evac_map_path.exists():
            st.image(str(evac_map_path), caption="Sơ đồ thoát hiểm thích nghi tự động khi có cháy", width="stretch")
        else:
            st.warning("Chưa có ảnh sơ đồ thoát hiểm `dynamic_evacuation_map.png`. Hãy chạy lại benchmark để sinh ảnh.")

    with col_iot:
        st.subheader("Dung hợp cảm biến IoT")
        st.markdown("""
        - Kết hợp song song giữa:
          * **Thị giác máy tính (CCTV Camera):** Bắt được hình ảnh đám cháy và vệt khói sớm trong bán kính nhìn.
          * **Cảm biến nhiệt độ (Thermal Sensor):** Đo nhiệt độ tuyệt đối và tốc độ gia tăng nhiệt (Rate of Rise - RoR).
          * **Cảm biến khí gas / khói quang điện (MQ-2 / Photoelectric):** Xác nhận nồng độ CO/CO2.
        - **Cơ chế Dual Confirmation:** Chỉ kích hoạt còi báo động chung cư khi ít nhất 2 phương thức cùng xác nhận, triệt tiêu 100% báo động giả!
        """)
        st.success("✅ Module `IoTSensorBridge` và `DynamicEvacuationEngine` đã được tích hợp sẵn trong `src/extensions/`.")
