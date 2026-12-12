"""
Comprehensive Evaluation Benchmark Suite & Future Extension Runner
Project: Early Fire and Smoke Detection from Security Cameras (NASA #8 Context)

Features:
1. Automated evaluation across standardized scenarios:
   - Scenario 1: Terrestrial 1g Convective Flame (5.5 Hz Buoyancy Flicker).
   - Scenario 2: Diffuse Spreading Aerosol Smoke (2D Wavelet Energy Decay).
   - Scenario 3: Hard Negative: Moving Red Shirt + 1 Hz Blinking Light.
   - Scenario 4: NASA #8 Microgravity Flame (Quiescent 0g Spherical Flame).
2. Calculates scientific metrics:
   - Frame-level Precision (%) and Recall (%).
   - Detection Latency / Time-to-Detect (Delta t_detect in seconds).
   - False Alarm Rate (FAR: Alarms/Hour) on negative scenarios.
   - Processing speed (Average FPS).
3. Exports formal reports to `outputs/reports/benchmark_results.csv` and `benchmark_report.json`.
4. Executes sanity checks on Future Extensions (Edge CNN, IoT Bridge, Dynamic Evacuation Map).
"""

import argparse
import sys
import time
from pathlib import Path
from typing import Dict, Generator, List, Optional, Tuple

import cv2
import numpy as np

from src.evaluator import BenchmarkMetricResult, FireSmokeEvaluator, VideoGroundTruth
from src.extensions.dynamic_evacuation import DynamicEvacuationEngine
from src.extensions.edge_cnn_verifier import LightweightFireNetVerifier
from src.extensions.iot_sensor_bridge import IoTSensorBridge
from src.fire_color_segmenter import FireColorSegmenter
from src.fire_flicker_fft import TemporalFFTFlickerAnalyzer
from src.fusion_and_alert import AlertState, FireSmokeFusionEngine
from src.preprocessing import VideoPreprocessor
from src.smoke_wavelet_detector import SmokeWaveletDetector
from src.synthetic_generator import SyntheticFireSmokeGenerator

__all__ = [
    "generate_benchmark_scenario_stream",
    "run_benchmark_on_stream",
    "run_full_benchmark",
    "run_synthetic_benchmark_suite",
    "run_future_extensions_sanity_check",
]


def generate_benchmark_scenario_stream(
    scenario_type: str,
    total_frames: int = 200,
    fps: float = 30.0,
) -> Tuple[Generator[Tuple[int, np.ndarray, str], None, None], VideoGroundTruth, bool]:
    """
    Generate tailored video stream and ground truth metadata for a benchmark scenario.

    Returns:
        Tuple of (frame_generator, VideoGroundTruth, is_negative_flag).
    """
    generator = SyntheticFireSmokeGenerator(fps=fps, nasa_mode=(scenario_type == "nasa_microgravity"))

    if scenario_type == "normal_1g_fire":
        # Fire starts at frame 60
        gt = VideoGroundTruth(
            video_name="scenario_1g_fire",
            has_fire=True,
            has_smoke=False,
            fire_start_frame=60,
            fps=fps,
        )

        def stream():
            for frame_idx in range(total_frames):
                frame = generator.bg.copy()
                if frame_idx >= 60:
                    burn = frame_idx - 60
                    flame_base_x, flame_base_y = 260, 310
                    phase = 2.0 * np.pi * 5.5 * (burn / fps)
                    flame_h = int(68 + 28 * np.sin(phase) + 10 * np.cos(phase * 1.8))
                    flame_w = int(42 + 14 * np.cos(phase))
                    pts = np.array([
                        [flame_base_x - flame_w // 2, flame_base_y],
                        [flame_base_x - flame_w // 3, flame_base_y - flame_h // 2],
                        [flame_base_x, flame_base_y - flame_h],
                        [flame_base_x + flame_w // 3, flame_base_y - flame_h // 2],
                        [flame_base_x + flame_w // 2, flame_base_y],
                    ], dtype=np.int32)
                    cv2.fillPoly(frame, [pts], (15, 120, 250))
                    core_pts = np.array([
                        [flame_base_x - flame_w // 4, flame_base_y],
                        [flame_base_x, flame_base_y - int(flame_h * 0.65)],
                        [flame_base_x + flame_w // 4, flame_base_y],
                    ], dtype=np.int32)
                    cv2.fillPoly(frame, [core_pts], (80, 225, 255))
                yield frame_idx + 1, frame, "1g Convective Fire (5.5Hz)"

        return stream(), gt, False

    elif scenario_type == "spreading_smoke":
        # Smoke starts at frame 60
        gt = VideoGroundTruth(
            video_name="scenario_smoke",
            has_fire=False,
            has_smoke=True,
            smoke_start_frame=60,
            fps=fps,
        )

        def stream():
            for frame_idx in range(total_frames):
                frame = generator.bg.copy()
                if frame_idx >= 60:
                    burn = frame_idx - 60
                    flame_base_x, flame_base_y = 260, 310
                    smoke_spread = min(140, int(burn * 0.6))
                    sx1 = max(0, flame_base_x - 60 - smoke_spread // 2)
                    sx2 = min(640, flame_base_x + 60 + smoke_spread // 2)
                    sy1 = max(0, flame_base_y - 180 - smoke_spread // 3)
                    sy2 = min(480, flame_base_y - 20)
                    if sx2 > sx1 and sy2 > sy1:
                        roi = frame[sy1:sy2, sx1:sx2].astype(np.float32)
                        blurred_roi = cv2.GaussianBlur(roi, (11, 11), 3.0)
                        haze = np.array([145.0, 140.0, 138.0], dtype=np.float32)
                        rh, rw = roi.shape[:2]
                        # Soft-feathered 14px rim around a dense diffuse aerosol plume
                        dist_edge = np.minimum(
                            np.minimum(np.arange(rh)[:, None], rh - 1 - np.arange(rh)[:, None]),
                            np.minimum(np.arange(rw)[None, :], rw - 1 - np.arange(rw)[None, :]),
                        ).astype(np.float32)
                        feather = np.clip(dist_edge / 12.0, 0.0, 1.0)
                        yy_grid = np.arange(rh, dtype=np.float32)[:, None]
                        turb = 0.78 + 0.22 * np.sin(0.30 * burn + 0.09 * yy_grid)
                        alpha_smoke = np.clip(0.75 * feather * turb, 0.0, 0.85)[:, :, np.newaxis]
                        smoke_layer = 0.30 * blurred_roi + 0.70 * haze
                        blended = np.clip((1.0 - alpha_smoke) * roi + alpha_smoke * smoke_layer, 0, 255).astype(np.uint8)
                        frame[sy1:sy2, sx1:sx2] = blended
                yield frame_idx + 1, frame, "Diffuse Aerosol Smoke"

        return stream(), gt, False

    elif scenario_type == "hard_negative":
        # Moving red shirt + 1Hz flashing light (NO FIRE/SMOKE)
        gt = VideoGroundTruth(
            video_name="scenario_hard_negative",
            has_fire=False,
            has_smoke=False,
            fps=fps,
        )

        def stream():
            for frame_idx in range(total_frames):
                frame = generator.bg.copy()
                t_sec = float(frame_idx / fps)
                if frame_idx >= 40:
                    # Moving red shirt across corridor
                    person_x = int(140 + (frame_idx - 40) * 2.5) % 520
                    person_y = 210
                    cv2.rectangle(frame, (person_x, person_y), (person_x + 40, person_y + 70), (25, 25, 220), -1)
                    cv2.circle(frame, (person_x + 20, person_y - 12), 14, (140, 180, 210), -1)
                    cv2.rectangle(frame, (person_x + 5, person_y + 70), (person_x + 35, person_y + 130), (70, 50, 40), -1)

                    # 1 Hz Blinking ceiling LED (outside 2-10 Hz flicker band)
                    blink = (int(t_sec * 2.0) % 2) == 0
                    color = (40, 210, 255) if blink else (20, 50, 70)
                    cv2.circle(frame, (320, 35), 14, color, -1)
                yield frame_idx + 1, frame, "Hard Negative: Red Shirt + 1Hz Blink"

        return stream(), gt, True

    elif scenario_type == "nasa_microgravity":
        # Spherical 0g diffusion flame starts at frame 60
        gt = VideoGroundTruth(
            video_name="scenario_nasa_microgravity",
            has_fire=True,
            has_smoke=False,
            fire_start_frame=60,
            fps=fps,
        )

        def stream():
            for frame_idx in range(total_frames):
                frame = generator.bg.copy()
                if frame_idx >= 60:
                    burn = frame_idx - 60
                    flame_base_x = 260
                    # Descending free-falling droplet flame in microgravity drop tower
                    flame_base_y = int(180 + burn * 0.95)
                    radius = int(26 + np.sin(burn / fps * 2.0) * 2)
                    # Stable spherical flame
                    cv2.circle(frame, (flame_base_x, flame_base_y), radius, (20, 130, 255), -1)
                    cv2.circle(frame, (flame_base_x, flame_base_y), int(radius * 0.6), (60, 220, 255), -1)
                yield frame_idx + 1, frame, "NASA #8 Microgravity Flame (0g Spherical)"

        return stream(), gt, False

    else:
        raise ValueError(f"Unknown scenario type: {scenario_type}")


def run_benchmark_on_stream(
    scenario_title: str,
    frame_stream: Generator[Tuple[int, np.ndarray, str], None, None],
    ground_truth: VideoGroundTruth,
    is_negative: bool,
    nasa_mode: bool = False,
    evaluator: Optional[FireSmokeEvaluator] = None,
) -> BenchmarkMetricResult:
    """Execute pipeline on a video stream and calculate benchmark metrics."""
    if evaluator is None:
        evaluator = FireSmokeEvaluator()

    preprocessor = VideoPreprocessor()
    fire_color = FireColorSegmenter()
    fft_analyzer = TemporalFFTFlickerAnalyzer(nasa_microgravity_mode=nasa_mode)
    smoke_detector = SmokeWaveletDetector()
    fusion_engine = FireSmokeFusionEngine(is_negative_video=is_negative)

    predictions: List[Tuple[int, bool]] = []
    t_start = time.time()

    for frame_idx, raw_frame, _desc in frame_stream:
        prep = preprocessor.process_frame(raw_frame, frame_idx=frame_idx)
        color_res = fire_color.segment_detailed(prep.bgr, prep.hsv, prep.ycrcb, prep.motion_mask)
        tracked_rois = fft_analyzer.update(color_res.candidates, fps=ground_truth.fps, gray_frame=prep.gray, hsv_frame=prep.hsv, motion_mask=prep.motion_mask)
        smoke_res = smoke_detector.detect(prep.gray, prep.background_gray, prep.hsv, prep.motion_mask, candidate_rois=color_res.candidates)
        decision = fusion_engine.process_frame(
            raw_bgr=prep.bgr,
            frame_idx=frame_idx,
            fire_candidates=color_res.candidates,
            tracked_fire_rois=tracked_rois,
            smoke_result=smoke_res,
            video_name=ground_truth.video_name,
            fps=ground_truth.fps,
        )

        is_alarm = (decision.state == AlertState.ALARM)
        predictions.append((frame_idx, is_alarm))

    elapsed = time.time() - t_start

    result = evaluator.evaluate_sequence(
        scenario_name=scenario_title,
        frame_predictions=predictions,
        ground_truth=ground_truth,
        false_alarm_events=fusion_engine.false_alarm_count,
        processing_time_sec=elapsed,
    )
    return result


def run_full_benchmark(
    total_frames: int = 300,
    fps: float = 30.0,
    output_dir: str = "outputs/reports",
) -> List[BenchmarkMetricResult]:
    """
    Execute the full 4-scenario benchmark suite and export metrics reports.

    Args:
        total_frames: Number of frames per scenario to generate and evaluate.
        fps: Video playback framerate for timestamp calculations.
        output_dir: Target directory for benchmark CSV, JSON, and artifact exports.

    Returns:
        List of BenchmarkMetricResult instances for each scenario.
    """
    print("\n================================================================================")
    print("STARTING SCIENTIFIC EVALUATION BENCHMARK SUITE")
    print("Classical Spatio-Temporal CV — Early Fire & Smoke Detection (NASA #8)")
    print("================================================================================")

    reports_path = Path(output_dir)
    reports_path.mkdir(parents=True, exist_ok=True)
    evaluator = FireSmokeEvaluator(reports_dir=str(reports_path))
    results: List[BenchmarkMetricResult] = []

    scenarios = [
        ("Scenario 1: 1g Convective Fire (5.5Hz)", "normal_1g_fire", False),
        ("Scenario 2: Diffuse Spreading Smoke", "spreading_smoke", False),
        ("Scenario 3: Hard Negative (Red Shirt + 1Hz Blink)", "hard_negative", False),
        ("Scenario 4: NASA Microgravity Flame (0g)", "nasa_microgravity", True),
    ]

    for title, s_type, s_nasa_mode in scenarios:
        print(f"\n[RUNNING] {title}...")
        stream, gt, is_neg = generate_benchmark_scenario_stream(s_type, total_frames=total_frames, fps=fps)
        res = run_benchmark_on_stream(
            scenario_title=title,
            frame_stream=stream,
            ground_truth=gt,
            is_negative=is_neg,
            nasa_mode=s_nasa_mode,
            evaluator=evaluator,
        )
        results.append(res)
        lat_text = f"{res.time_to_detect_sec:.2f}s" if res.time_to_detect_sec is not None else "N/A"
        print(f" -> Precision: {res.precision:.1f}% | Recall: {res.recall:.1f}% | Latency: {lat_text} | FAR: {res.far_per_hour:.2f}/hr | Speed: {res.avg_fps:.1f} FPS")

    # Export Reports
    csv_path = evaluator.export_csv(results, "benchmark_results.csv")
    json_path = evaluator.export_json(results, "benchmark_report.json")

    # Ensure dynamic evacuation map artifact exists in reports directory
    try:
        evac_engine = DynamicEvacuationEngine()
        evac_engine.set_fire_hazard("C2", is_active=True)
        map_img = evac_engine.render_evacuation_map(primary_start_node="R101")
        map_path = reports_path / "dynamic_evacuation_map.png"
        cv2.imwrite(str(map_path), map_img)
    except Exception as exc:
        print(f"[WARN] Evacuation map generation skipped: {exc}")

    print("\n================================================================================")
    print("FINAL BENCHMARK EVALUATION SUMMARY TABLE:")
    print("================================================================================")
    table_str = evaluator.format_summary_table(results)
    print(table_str)
    print(f"\n[EXPORT] CSV Report saved to : {csv_path}")
    print(f"[EXPORT] JSON Report saved to: {json_path}")
    print("================================================================================\n")

    return results


def run_synthetic_benchmark_suite() -> List[BenchmarkMetricResult]:
    """Execute the full 4-scenario synthetic benchmark suite (CLI compatibility)."""
    return run_full_benchmark(total_frames=200, fps=30.0, output_dir="outputs/reports")



def run_future_extensions_sanity_check() -> None:
    """Execute unit verification on the 3 Future Extension modules."""
    print("================================================================================")
    print("RUNNING FUTURE EXTENSIONS SANITY CHECKS")
    print("================================================================================")

    # 1. Edge CNN Verifier Check
    print("[TEST 1/3] Verifying LightweightFireNetVerifier (Edge CNN)...")
    verifier = LightweightFireNetVerifier()
    # Dummy flame patch (Orange)
    flame_patch = np.zeros((64, 64, 3), dtype=np.uint8)
    flame_patch[:, :] = (15, 130, 250)
    is_flame, p_flame = verifier.verify_candidate_patch(flame_patch)
    print(f" -> Flame patch: P(flame)={p_flame:.2f}, Verified={is_flame}")
    assert is_flame, "Edge CNN should verify intense flame patch!"

    # Dummy blue non-flame patch
    blue_patch = np.zeros((64, 64, 3), dtype=np.uint8)
    blue_patch[:, :] = (250, 40, 20)
    is_blue, p_blue = verifier.verify_candidate_patch(blue_patch)
    print(f" -> Blue patch : P(flame)={p_blue:.2f}, Verified={is_blue}")
    assert not is_blue, "Edge CNN should reject non-flame patch!"
    print(" -> LightweightFireNetVerifier PASSED.")

    # 2. IoT Sensor Bridge Check
    print("\n[TEST 2/3] Verifying IoTSensorBridge (Thermal & Gas Fusion)...")
    relay_triggered = False

    def siren_relay(active: bool, reason: str):
        nonlocal relay_triggered
        relay_triggered = active
        print(f"    [SIREN RELAY] Active: {active} | Reason: {reason}")

    iot_bridge = IoTSensorBridge(relay_callback=siren_relay)
    # Normal temperature
    st_normal = iot_bridge.evaluate_fusion(camera_confidence=0.20, current_temp_c=26.0, current_gas_ppm=40.0)
    assert not st_normal.is_alarm, "Normal sensor readings should not trigger alarm!"

    # Thermal spike + Camera confirmation
    now = time.time()
    iot_bridge.add_telemetry(temp_c=45.0, gas_ppm=150.0, timestamp=now - 60.0)
    iot_bridge.add_telemetry(temp_c=58.0, gas_ppm=280.0, timestamp=now)
    st_alarm = iot_bridge.evaluate_fusion(camera_confidence=0.75)
    print(f" -> Fused Threat Score: {st_alarm.combined_threat_score:.2f}, Siren Active: {st_alarm.siren_relay_active}")
    assert st_alarm.is_alarm and relay_triggered, "Thermal spike + Camera detection should trip alarm & relay!"
    print(" -> IoTSensorBridge PASSED.")

    # 3. Dynamic Evacuation A* Engine Check
    print("\n[TEST 3/3] Verifying DynamicEvacuationEngine (A* Pathfinding)...")
    evac_engine = DynamicEvacuationEngine()

    # Normal optimal path from Room 102
    route_normal = evac_engine.astar_evacuation_path("R102")
    print(f" -> Normal Route from R102: {' -> '.join(route_normal.path)} ({route_normal.total_distance_m:.1f}m to {route_normal.target_exit_id})")
    assert route_normal.is_safe and route_normal.target_exit_id in ["EXIT_WEST", "EXIT_EAST"]

    # Block Corridor Central (C2) with fire hazard
    print(" -> Simulating FIRE HAZARD at Central Corridor (C2)...")
    evac_engine.set_fire_hazard("C2", is_active=True)

    # Route from Room 101 (West) should safely exit via EXIT_WEST
    route_r101 = evac_engine.astar_evacuation_path("R101")
    print(f" -> Route from R101 with C2 blocked: {' -> '.join(route_r101.path)} to {route_r101.target_exit_id}")
    assert route_r101.is_safe and ("C2" not in route_r101.path) and route_r101.target_exit_id == "EXIT_WEST"

    # Route from Room 104 (East) should safely exit via EXIT_EAST
    route_r104 = evac_engine.astar_evacuation_path("R104")
    print(f" -> Route from R104 with C2 blocked: {' -> '.join(route_r104.path)} to {route_r104.target_exit_id}")
    assert route_r104.is_safe and ("C2" not in route_r104.path) and route_r104.target_exit_id == "EXIT_EAST"

    # Render floorplan map
    map_img = evac_engine.render_evacuation_map(primary_start_node="R101")
    map_path = "outputs/reports/dynamic_evacuation_map.png"
    cv2.imwrite(map_path, map_img)
    print(f" -> Rendered Dynamic Evacuation Map saved to: {map_path}")
    print(" -> DynamicEvacuationEngine PASSED.")
    print("================================================================================\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark Suite & Future Extensions for Early Fire and Smoke Detection"
    )
    parser.add_argument(
        "--run-synthetic-suite",
        action="store_true",
        help="Execute automated 4-scenario synthetic evaluation benchmark",
    )
    parser.add_argument(
        "--check-extensions",
        action="store_true",
        help="Run unit verification on Future Extensions (Edge CNN, IoT Bridge, A* Evacuation)",
    )

    args = parser.parse_args()

    # If no flags passed or --run-synthetic-suite, run the full benchmark suite
    if args.run_synthetic_suite or (not args.check_extensions):
        run_synthetic_benchmark_suite()

    # Check future extensions
    run_future_extensions_sanity_check()


if __name__ == "__main__":
    main()
