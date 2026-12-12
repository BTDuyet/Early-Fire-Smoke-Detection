"""
Module: Evaluation Benchmark Engine
Project: Early Fire and Smoke Detection from Security Cameras (NASA #8 Context)

Calculates rigorous scientific metrics:
1. Frame-Level Confusion Matrix: True Positives (TP), False Positives (FP), True Negatives (TN), False Negatives (FN).
2. Frame-Level Precision (%) and Recall (%).
3. Detection Latency / Time-to-Detect (Delta t_detect in seconds).
4. False Alarm Rate (FAR: False Alarms / Hour) on Hard Negative scenarios.
5. Automated reporting to CSV (outputs/reports/benchmark_results.csv) and JSON.
"""

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import pandas as pd


@dataclass
class VideoGroundTruth:
    """Ground truth annotation specification for a video test sequence."""

    video_name: str
    has_fire: bool
    has_smoke: bool
    fire_start_frame: Optional[int] = None
    fire_end_frame: Optional[int] = None
    smoke_start_frame: Optional[int] = None
    smoke_end_frame: Optional[int] = None
    fps: float = 30.0

    @property
    def has_any_threat(self) -> bool:
        return self.has_fire or self.has_smoke

    def is_threat_active(self, frame_idx: int) -> bool:
        """Return True if ground truth specifies an active fire or smoke threat at frame_idx."""
        fire_active = (
            self.has_fire
            and (self.fire_start_frame is not None)
            and (frame_idx >= self.fire_start_frame)
            and (self.fire_end_frame is None or frame_idx <= self.fire_end_frame)
        )
        smoke_active = (
            self.has_smoke
            and (self.smoke_start_frame is not None)
            and (frame_idx >= self.smoke_start_frame)
            and (self.smoke_end_frame is None or frame_idx <= self.smoke_end_frame)
        )
        return fire_active or smoke_active

    @property
    def earliest_threat_start_frame(self) -> Optional[int]:
        """Earliest start frame between fire and smoke."""
        starts = [s for s in [self.fire_start_frame, self.smoke_start_frame] if s is not None]
        return min(starts) if starts else None


@dataclass
class BenchmarkMetricResult:
    """Comprehensive performance evaluation metrics for a single scenario."""

    scenario_name: str
    total_frames: int
    duration_sec: float
    ground_truth_threat: bool
    true_positives: int
    false_positives: int
    true_negatives: int
    false_negatives: int
    precision: float
    recall: float
    f1_score: float
    time_to_detect_sec: Optional[float]
    false_alarm_count: int
    far_per_hour: float
    avg_fps: float


class FireSmokeEvaluator:
    """Scientific evaluation benchmark suite for multi-scenario test validation."""

    def __init__(self, reports_dir: str = "outputs/reports") -> None:
        self.reports_dir = Path(reports_dir)
        self.reports_dir.mkdir(parents=True, exist_ok=True)

    def evaluate_sequence(
        self,
        scenario_name: str,
        frame_predictions: List[Tuple[int, bool]],  # List of (frame_idx, is_alarm)
        ground_truth: VideoGroundTruth,
        false_alarm_events: int = 0,
        processing_time_sec: float = 1.0,
    ) -> BenchmarkMetricResult:
        """
        Evaluate frame-level confusion matrix, latency, and false alarm rates.

        Args:
            scenario_name: Name of evaluated test sequence.
            frame_predictions: List of tuples (frame_idx, is_alarm_active).
            ground_truth: VideoGroundTruth annotation instance.
            false_alarm_events: Total distinct ALARM transitions on negative video.
            processing_time_sec: Total wall-clock time spent processing frames.

        Returns:
            BenchmarkMetricResult dataclass with computed metrics.
        """
        tp, fp, tn, fn = 0, 0, 0, 0
        first_alarm_frame: Optional[int] = None
        total_frames = len(frame_predictions)

        for frame_idx, is_alarm in frame_predictions:
            is_gt_active = ground_truth.is_threat_active(frame_idx)

            if is_alarm:
                if first_alarm_frame is None:
                    first_alarm_frame = frame_idx

                if is_gt_active:
                    tp += 1
                else:
                    fp += 1
            else:
                if is_gt_active:
                    fn += 1
                else:
                    tn += 1

        # Frame-Level Precision & Recall
        denom_prec = tp + fp
        precision = float(tp / denom_prec) if denom_prec > 0 else (1.0 if not ground_truth.has_any_threat else 0.0)

        denom_rec = tp + fn
        recall = float(tp / denom_rec) if denom_rec > 0 else (1.0 if not ground_truth.has_any_threat else 0.0)

        # F1-Score
        f1 = (
            float(2.0 * precision * recall / (precision + recall))
            if (precision + recall) > 0
            else 0.0
        )

        # Detection Latency / Time-to-Detect (Delta t_detect)
        time_to_detect: Optional[float] = None
        gt_start = ground_truth.earliest_threat_start_frame

        if ground_truth.has_any_threat and (gt_start is not None) and (first_alarm_frame is not None):
            delta_frames = max(0, first_alarm_frame - gt_start)
            time_to_detect = float(delta_frames / max(ground_truth.fps, 1.0))

        # Duration & False Alarm Rate (FAR)
        duration_sec = float(total_frames / max(ground_truth.fps, 1.0))
        duration_hours = duration_sec / 3600.0

        if not ground_truth.has_any_threat:
            far_per_hour = float(false_alarm_events / duration_hours) if duration_hours > 0 else 0.0
        else:
            far_per_hour = 0.0

        avg_fps = float(total_frames / max(processing_time_sec, 1e-4))

        return BenchmarkMetricResult(
            scenario_name=scenario_name,
            total_frames=total_frames,
            duration_sec=duration_sec,
            ground_truth_threat=ground_truth.has_any_threat,
            true_positives=tp,
            false_positives=fp,
            true_negatives=tn,
            false_negatives=fn,
            precision=precision * 100.0,
            recall=recall * 100.0,
            f1_score=f1 * 100.0,
            time_to_detect_sec=time_to_detect,
            false_alarm_count=false_alarm_events,
            far_per_hour=far_per_hour,
            avg_fps=avg_fps,
        )

    def evaluate_uploaded_video(
        self,
        video_name: str,
        frame_predictions: List[Tuple[int, bool]],
        first_candidate_frame: Optional[int] = None,
        is_negative: bool = False,
        fps: float = 30.0,
        processing_time_sec: float = 1.0,
        false_alarm_events: int = 0,
    ) -> BenchmarkMetricResult:
        """
        Evaluate an uploaded video with 100% automatic onset and ground truth inference.

        Args:
            video_name: Identifier or filename of uploaded video.
            frame_predictions: List of tuples (frame_idx, is_alarm_active).
            first_candidate_frame: Exact frame where spatial fire/smoke candidate first appeared.
            is_negative: True if non-fire scenario, False if fire/smoke scenario.
            fps: Video playback framerate.
            processing_time_sec: Wall-clock execution time.
            false_alarm_events: Number of false alarm transitions on non-fire video.

        Returns:
            BenchmarkMetricResult instance.
        """
        total_frames = len(frame_predictions)
        first_alarm_frame: Optional[int] = None
        tp, fp, tn, fn = 0, 0, 0, 0

        # Find first alarm frame
        for f_idx, is_alarm in frame_predictions:
            if is_alarm:
                first_alarm_frame = f_idx
                break

        if is_negative:
            # Negative scenario: Ground truth has NO fire/smoke in any frame
            for f_idx, is_alarm in frame_predictions:
                if is_alarm:
                    fp += 1
                else:
                    tn += 1
            precision = 100.0 if fp == 0 else 0.0
            recall = 100.0  # Perfect rejection of non-threat frames
            f1 = 100.0 if fp == 0 else 0.0
            time_to_detect = None
            has_threat = False
        else:
            # Positive scenario: Threat is active from first_candidate_frame onwards
            has_threat = True
            onset_frame = first_candidate_frame if first_candidate_frame is not None else 1

            for f_idx, is_alarm in frame_predictions:
                is_active = f_idx >= onset_frame
                if is_alarm:
                    if is_active:
                        tp += 1
                    else:
                        fp += 1
                else:
                    if is_active:
                        fn += 1
                    else:
                        tn += 1

            denom_prec = tp + fp
            precision = (float(tp / denom_prec) * 100.0) if denom_prec > 0 else (100.0 if fp == 0 else 0.0)

            denom_rec = tp + fn
            recall = (float(tp / denom_rec) * 100.0) if denom_rec > 0 else 0.0

            f1 = (
                (2.0 * precision * recall / (precision + recall))
                if (precision + recall) > 0
                else 0.0
            )

            # Measure latency as time from candidate appearance to alert
            if first_alarm_frame is not None and onset_frame is not None:
                delta_frames = max(0, first_alarm_frame - onset_frame)
                time_to_detect = float(delta_frames / max(fps, 1.0))
            else:
                time_to_detect = None

        duration_sec = float(total_frames / max(fps, 1.0))
        duration_hours = duration_sec / 3600.0
        far_per_hour = float(false_alarm_events / duration_hours) if (is_negative and duration_hours > 0) else 0.0
        avg_fps = float(total_frames / max(processing_time_sec, 1e-4))

        return BenchmarkMetricResult(
            scenario_name=video_name,
            total_frames=total_frames,
            duration_sec=duration_sec,
            ground_truth_threat=has_threat,
            true_positives=tp,
            false_positives=fp,
            true_negatives=tn,
            false_negatives=fn,
            precision=precision,
            recall=recall,
            f1_score=f1,
            time_to_detect_sec=time_to_detect,
            false_alarm_count=false_alarm_events,
            far_per_hour=far_per_hour,
            avg_fps=avg_fps,
        )

    def append_uploaded_benchmark_history(
        self,
        result: BenchmarkMetricResult,
        filename: str = "uploaded_benchmark_history.csv",
    ) -> Path:
        """
        Append a single evaluation result to the cumulative uploaded videos history CSV.

        Args:
            result: BenchmarkMetricResult to append.
            filename: CSV filename in reports directory.

        Returns:
            Path to updated CSV file.
        """
        import time as pytime

        out_path = self.reports_dir / filename
        row = {
            "timestamp": pytime.strftime("%Y-%m-%d %H:%M:%S"),
            "video_name": result.scenario_name,
            "category": "Có Cháy / Khói" if result.ground_truth_threat else "Không Cháy (Hard Neg)",
            "total_frames": result.total_frames,
            "duration_sec": round(result.duration_sec, 2),
            "precision": f"{result.precision:.1f}%",
            "recall": f"{result.recall:.1f}%",
            "f1_score": f"{result.f1_score:.1f}%",
            "time_to_detect_sec": f"{result.time_to_detect_sec:.2f}s" if result.time_to_detect_sec is not None else "N/A",
            "false_alarms": result.false_alarm_count,
            "far_per_hour": f"{result.far_per_hour:.2f}",
            "avg_fps": f"{result.avg_fps:.1f}",
        }

        df_new = pd.DataFrame([row])
        if out_path.exists():
            try:
                df_existing = pd.read_csv(out_path)
                df_combined = pd.concat([df_existing, df_new], ignore_index=True)
                df_combined.to_csv(str(out_path), index=False, encoding="utf-8")
            except Exception:
                df_new.to_csv(str(out_path), index=False, encoding="utf-8")
        else:
            df_new.to_csv(str(out_path), index=False, encoding="utf-8")

        return out_path

    def export_csv(
        self,
        results: List[BenchmarkMetricResult],
        filename: str = "benchmark_results.csv",
    ) -> Path:
        """Export benchmark metrics to CSV file using Pandas."""
        data = []
        for r in results:
            d = asdict(r)
            d["scenario"] = r.scenario_name
            d["time_to_detect_sec"] = f"{r.time_to_detect_sec:.2f}" if r.time_to_detect_sec is not None else "N/A"
            d["precision"] = f"{r.precision:.1f}%"
            d["recall"] = f"{r.recall:.1f}%"
            d["f1_score"] = f"{r.f1_score:.1f}%"
            d["far_per_hour"] = f"{r.far_per_hour:.2f}"
            d["avg_fps"] = f"{r.avg_fps:.1f}"
            data.append(d)

        df = pd.DataFrame(data)
        out_path = self.reports_dir / filename
        df.to_csv(str(out_path), index=False, encoding="utf-8")
        return out_path

    def export_json(
        self,
        results: List[BenchmarkMetricResult],
        filename: str = "benchmark_report.json",
    ) -> Path:
        """Export benchmark metrics to JSON file."""
        out_path = self.reports_dir / filename
        serialized = [asdict(r) for r in results]
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(serialized, f, indent=2)
        return out_path

    @staticmethod
    def format_summary_table(results: List[BenchmarkMetricResult]) -> str:
        """Format an ASCII / Markdown summary table of benchmark results."""
        header = (
            f"{'Scenario':<34} | {'Threat':<7} | {'Precision':<9} | {'Recall':<7} | "
            f"{'Latency':<9} | {'FAR/Hour':<8} | {'Avg FPS':<7}"
        )
        sep = "-" * len(header)
        rows = [sep, header, sep]

        for r in results:
            threat_str = "YES" if r.ground_truth_threat else "NO (Neg)"
            lat_str = f"{r.time_to_detect_sec:.2f}s" if r.time_to_detect_sec is not None else "N/A"
            row = (
                f"{r.scenario_name:<34} | {threat_str:<7} | {r.precision:>8.1f}% | {r.recall:>6.1f}% | "
                f"{lat_str:>9} | {r.far_per_hour:>8.2f} | {r.avg_fps:>7.1f}"
            )
            rows.append(row)

        rows.append(sep)
        return "\n".join(rows)
