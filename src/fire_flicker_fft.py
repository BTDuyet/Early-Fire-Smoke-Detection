"""
Module 2: Temporal FFT Flame Flicker Verification & NASA #8 Microgravity Analysis
Project: Early Fire and Smoke Detection from Security Cameras (NASA #8 Context)

Implements temporal frequency domain analysis to verify buoyancy-driven flame flicker:
1. Multi-ROI Centroid Tracker maintaining history buffer (W=64 frames) for candidate ROIs.
2. 1D Real FFT (rfft) with Hanning window to calculate the Flicker Energy Ratio (FER) in [2 Hz, 10 Hz].
3. Reject static false positives (e.g., red clothing, steady heating lamps, tail lights).
4. NASA #8 Microgravity Comparison Mode:
   - Contrasts 1g Earth flames (buoyancy convection vortex shedding at 2-10 Hz, low circularity)
   - with 0g Microgravity flames (molecular diffusion, quiescent spherical flame, flat FFT spectrum).
"""

from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
import yaml

from src.fire_color_segmenter import FireCandidateROI


@dataclass
class FFTMetrics:
    """Spectral analysis metrics for a single tracked ROI."""

    is_flickering: bool
    fer_score: float
    dominant_freq_hz: float
    signal_std_norm: float
    buffer_fill_ratio: float
    freqs: np.ndarray = field(default_factory=lambda: np.array([]))
    power_spectrum: np.ndarray = field(default_factory=lambda: np.array([]))


@dataclass
class NASAMicrogravityComparison:
    """Scientific comparison between 1g terrestrial buoyancy and 0g microgravity combustion."""

    is_earth_1g_flame: bool
    is_nasa_0g_flame: bool
    circularity: float
    fer_score: float
    dominant_freq_hz: float
    physics_explanation: str
    spectral_profile: Dict[str, float]


@dataclass
class TrackedFireROI:
    """State tracking for a continuous fire candidate ROI across frames."""

    track_id: int
    centroid: Tuple[float, float]
    bbox: Tuple[int, int, int, int]
    area: float
    mean_v: float
    circularity: float
    disappeared_frames: int = 0
    was_verified: bool = False
    consecutive_hits: int = 0
    signal_buffer: deque = field(default_factory=lambda: deque(maxlen=64))
    area_buffer: deque = field(default_factory=lambda: deque(maxlen=64))
    intensity_buffer: deque = field(default_factory=lambda: deque(maxlen=64))
    centroid_history: deque = field(default_factory=lambda: deque(maxlen=16))
    has_thermal_texture: bool = True
    has_incandescent_core: bool = True
    last_fft: Optional[FFTMetrics] = None
    nasa_comparison: Optional[NASAMicrogravityComparison] = None
    is_secondary_reflection: bool = False


class TemporalFFTFlickerAnalyzer:
    """Tracks candidate fire regions across time and verifies flicker via 1D-FFT in [2, 10] Hz."""

    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None,
        config_path: Optional[Union[str, Path]] = None,
        window_size: Optional[int] = None,
        freq_low_hz: Optional[float] = None,
        freq_high_hz: Optional[float] = None,
        fer_threshold: Optional[float] = None,
        min_signal_std: Optional[float] = None,
        max_signal_std: Optional[float] = None,
        min_flame_laplacian: Optional[float] = None,
        max_centroid_step: Optional[float] = None,
        min_core_p95_v: Optional[float] = None,
        nasa_microgravity_mode: bool = False,
        max_disappeared: int = 25,
        max_tracking_dist: float = 65.0,
    ) -> None:
        """Initialize temporal analyzer with sliding window and frequency thresholds."""
        cfg_fft: Dict[str, Any] = {}
        if config is not None:
            cfg_fft = config.get("fire_fft", {})
        elif config_path is not None:
            with open(config_path, "r", encoding="utf-8") as f:
                raw_cfg = yaml.safe_load(f)
                cfg_fft = raw_cfg.get("fire_fft", {}) if raw_cfg else {}
        else:
            default_config_file = Path(__file__).resolve().parent.parent / "config" / "config.yaml"
            if default_config_file.exists():
                with open(default_config_file, "r", encoding="utf-8") as f:
                    raw_cfg = yaml.safe_load(f)
                    cfg_fft = raw_cfg.get("fire_fft", {}) if raw_cfg else {}

        self.window_size: int = int(window_size if window_size is not None else cfg_fft.get("window_size", 64))
        self.freq_low_hz: float = float(freq_low_hz if freq_low_hz is not None else cfg_fft.get("freq_low_hz", 2.0))
        self.freq_high_hz: float = float(freq_high_hz if freq_high_hz is not None else cfg_fft.get("freq_high_hz", 10.0))
        self.fer_threshold: float = float(fer_threshold if fer_threshold is not None else cfg_fft.get("fer_threshold", 0.32))
        self.min_signal_std: float = float(min_signal_std if min_signal_std is not None else cfg_fft.get("min_signal_std", 0.05))
        self.max_signal_std: float = float(max_signal_std if max_signal_std is not None else cfg_fft.get("max_signal_std", 0.95))
        self.min_flame_laplacian: float = float(min_flame_laplacian if min_flame_laplacian is not None else cfg_fft.get("min_flame_laplacian", 10.5))
        self.max_centroid_step: float = float(max_centroid_step if max_centroid_step is not None else cfg_fft.get("max_centroid_step", 6.5))
        self.min_core_p95_v: float = float(min_core_p95_v if min_core_p95_v is not None else cfg_fft.get("min_core_p95_v", 225.0))
        self.nasa_microgravity_mode: bool = bool(
            nasa_microgravity_mode or cfg_fft.get("nasa_microgravity_mode", False)
        )

        self.max_disappeared: int = max_disappeared
        self.max_tracking_dist: float = max_tracking_dist

        # Tracker state
        self.next_track_id: int = 1
        self.tracked_rois: Dict[int, TrackedFireROI] = {}

    def reset(self) -> None:
        """Clear all active tracks and reset ID counter."""
        self.tracked_rois.clear()
        self.next_track_id = 1

    def compute_circularity(self, contour: np.ndarray, area: float) -> float:
        """
        Compute contour circularity: 4 * pi * Area / (Perimeter^2).
        Spherical diffusion flames (0g) approach ~1.0; turbulent convective 1g flames are < 0.6.
        """
        if contour is None or len(contour) < 5 or area <= 0:
            return 0.0
        perimeter = float(cv2.arcLength(contour, True))
        if perimeter <= 0:
            return 0.0
        return float(min(1.0, (4.0 * np.pi * area) / (perimeter * perimeter)))

    def compute_fft_metrics(
        self,
        signal: Union[List[float], np.ndarray, deque],
        fps: float = 30.0,
    ) -> FFTMetrics:
        """
        Perform 1D-FFT spectral decomposition on temporal ROI oscillation signal.

        Args:
            signal: Sequence of area / intensity fluctuation values.
            fps: Video temporal sampling rate in frames per second.

        Returns:
            FFTMetrics dataclass with FER score, dominant frequency, and spectra.
        """
        sig = np.asarray(signal, dtype=np.float64)
        n = len(sig)

        if n < 8:
            # Insufficient temporal samples to compute meaningful FFT
            return FFTMetrics(
                is_flickering=False,
                fer_score=0.0,
                dominant_freq_hz=0.0,
                signal_std_norm=0.0,
                buffer_fill_ratio=float(n / self.window_size),
                freqs=np.array([]),
                power_spectrum=np.array([]),
            )

        mean_val = float(np.mean(sig))
        std_val = float(np.std(sig))
        norm_std = std_val / (abs(mean_val) + 1e-6)

        # 1. Zero-Mean Detrending (eliminate DC component f = 0 Hz)
        detrended = sig - mean_val

        # 2. Hanning Windowing (mitigate spectral leakage / edge discontinuities)
        window = np.hanning(n)
        windowed = detrended * window

        # 3. 1D Real FFT and Power Spectrum Calculation
        fft_vals = np.fft.rfft(windowed)
        freqs = np.fft.rfftfreq(n, d=1.0 / max(fps, 1.0))
        power_spectrum = np.abs(fft_vals) ** 2

        # 4. Flicker Energy Ratio (FER) in [freq_low_hz, freq_high_hz] (2.0 to 10.0 Hz)
        # Total AC spectrum evaluated in [0.5 Hz, min(12.0 Hz, fps/2 - 0.5)] to exclude Nyquist edge noise (15.0 Hz)
        band_mask = (freqs >= self.freq_low_hz) & (freqs <= self.freq_high_hz)
        total_ac_mask = (freqs >= 0.5) & (freqs <= min(12.0, (fps / 2.0) - 0.5))

        band_power = float(np.sum(power_spectrum[band_mask])) if np.any(band_mask) else 0.0
        total_ac_power = float(np.sum(power_spectrum[total_ac_mask])) if np.any(total_ac_mask) else 0.0

        fer_score = float(band_power / (total_ac_power + 1e-9))

        # 5. Dominant Frequency Identification within AC band
        if np.any(total_ac_mask):
            ac_indices = np.where(total_ac_mask)[0]
            dom_idx = ac_indices[np.argmax(power_spectrum[ac_indices])]
            dominant_freq = float(freqs[dom_idx])
        else:
            dominant_freq = 0.0

        # Dominant frequency MUST lie in the buoyant convective vortex shedding band [freq_low_hz, freq_high_hz + 2.0]
        # This rigorously eliminates slow human hand/body motion (< 1.8 Hz) and high-frequency edge discretization (> 12 Hz)
        in_flicker_band = (self.freq_low_hz <= dominant_freq <= (self.freq_high_hz + 2.0))

        # 6. Dual-Window Verification Criteria:
        # Full Window (>= min_samples = 32 frames ~ 1.07s at 30 FPS): High frequency resolution
        # Fast-Track Short Window (12 <= n < 32 frames): Rapid early flicker detection
        min_samples = min(32, self.window_size)
        valid_amp = (self.min_signal_std <= norm_std <= self.max_signal_std)
        is_full_flicker = (
            (n >= min_samples)
            and in_flicker_band
            and (fer_score >= self.fer_threshold)
            and valid_amp
        )

        is_short_flicker = False
        if (22 <= n < min_samples):
            # Short-window check: requires at least 22 frames (~0.73s) to establish 2 complete cycles of buoyancy flicker
            # Prevents transient hand movements and lighter clicking gestures (< 0.7s) from triggering false alarms
            if in_flicker_band and (fer_score >= self.fer_threshold) and valid_amp:
                is_short_flicker = True

        is_flickering = is_full_flicker or is_short_flicker

        return FFTMetrics(
            is_flickering=is_flickering,
            fer_score=fer_score,
            dominant_freq_hz=dominant_freq,
            signal_std_norm=norm_std,
            buffer_fill_ratio=min(1.0, float(n / self.window_size)),
            freqs=freqs,
            power_spectrum=power_spectrum,
        )

    def evaluate_nasa_microgravity(
        self,
        fft_metrics: FFTMetrics,
        circularity: float,
    ) -> NASAMicrogravityComparison:
        """
        Evaluate physical combustion regime: 1g Buoyant Convection vs 0g Microgravity Diffusion.

        NASA #8 Free-Falling Flame physics:
        - 1g: Archimedes buoyancy drives hot combustion gases upward, causing vortex shedding (2-10 Hz)
              and elongated teardrop morphology (circularity < 0.6).
        - 0g: No buoyant convection; combustion is sustained purely by isotropic molecular diffusion,
              forming a quiescent, non-flickering spherical flame (circularity >= 0.70, low FER).
        """
        fer = fft_metrics.fer_score
        norm_std = fft_metrics.signal_std_norm
        has_flicker = fft_metrics.is_flickering or (fer >= self.fer_threshold and norm_std >= self.min_signal_std)

        # 1g Earth flame: active buoyancy flicker in [2, 10] Hz with dynamic amplitude + elongated/teardrop shape
        is_earth_1g = has_flicker and (circularity < 0.65)

        # 0g NASA flame: no buoyancy flicker (or low AC energy/flat spectrum) + highly spherical (circularity >= 0.70)
        is_nasa_0g = (not has_flicker or fer < self.fer_threshold) and (circularity >= 0.70)

        if is_earth_1g:
            explanation = (
                f"1g Terrestrial Flame: Buoyancy-driven convection active. "
                f"Flicker peak at {fft_metrics.dominant_freq_hz:.1f} Hz (FER={fer:.2f}), "
                f"elongated dynamic teardrop geometry (circularity={circularity:.2f})."
            )
        elif is_nasa_0g:
            explanation = (
                f"0g NASA Microgravity Candidate: Molecular diffusion dominant. "
                f"Absence of buoyant vortex shedding (FER={fer:.2f} < {self.fer_threshold}), "
                f"high spherical symmetry (circularity={circularity:.2f} >= 0.70)."
            )
        else:
            explanation = (
                f"Transitional / Ambiguous Flame Regime: FER={fer:.2f}, "
                f"circularity={circularity:.2f}."
            )

        spectral_profile = {
            "buoyancy_band_power": float(
                np.sum(fft_metrics.power_spectrum[(fft_metrics.freqs >= self.freq_low_hz) & (fft_metrics.freqs <= self.freq_high_hz)])
            ) if len(fft_metrics.freqs) > 0 else 0.0,
            "fer_ratio": fer,
            "circularity": circularity,
            "dominant_freq_hz": fft_metrics.dominant_freq_hz,
        }

        return NASAMicrogravityComparison(
            is_earth_1g_flame=is_earth_1g,
            is_nasa_0g_flame=is_nasa_0g,
            circularity=circularity,
            fer_score=fer,
            dominant_freq_hz=fft_metrics.dominant_freq_hz,
            physics_explanation=explanation,
            spectral_profile=spectral_profile,
        )

    def update(
        self,
        candidates: Optional[List[FireCandidateROI]] = None,
        fps: float = 30.0,
        fire_candidates: Optional[List[FireCandidateROI]] = None,
        frame_idx: Optional[int] = None,
        gray_frame: Optional[np.ndarray] = None,
        hsv_frame: Optional[np.ndarray] = None,
        motion_mask: Optional[np.ndarray] = None,
        **kwargs: Any,
    ) -> List[TrackedFireROI]:
        """
        Match detected candidates with active tracked ROIs, update history buffers, and compute FFT.

        Args:
            candidates: Detected candidate ROIs from FireColorSegmenter in current frame.
            fps: Current video processing frame rate.
            fire_candidates: Alias for candidates.

        Returns:
            List of actively updated TrackedFireROI instances.
        """
        if candidates is None and fire_candidates is not None:
            candidates = fire_candidates
        if candidates is None:
            candidates = []

        active_track_ids = list(self.tracked_rois.keys())

        # If no active tracks, initialize new tracks for all candidates
        if len(active_track_ids) == 0:
            for cand in candidates:
                self._register_new_track(cand)
            return list(self.tracked_rois.values())

        # If no candidates detected in this frame, increment disappeared counter
        if len(candidates) == 0:
            for t_id in active_track_ids:
                track = self.tracked_rois[t_id]
                track.disappeared_frames += 1
                if track.disappeared_frames > self.max_disappeared:
                    del self.tracked_rois[t_id]
            return list(self.tracked_rois.values())

        # Spatial Centroid Distance Matrix
        active_tracks = [self.tracked_rois[t_id] for t_id in active_track_ids]
        track_centroids = np.array([t.centroid for t in active_tracks], dtype=np.float32)
        cand_centroids = np.array([c.centroid for c in candidates], dtype=np.float32)

        # Distance matrix (num_tracks x num_candidates)
        diff = track_centroids[:, np.newaxis, :] - cand_centroids[np.newaxis, :, :]
        dist_matrix = np.sqrt(np.sum(diff ** 2, axis=2))

        matched_tracks = set()
        matched_candidates = set()

        # Greedy nearest-centroid matching
        sorted_indices = np.dstack(np.unravel_index(np.argsort(dist_matrix.ravel()), dist_matrix.shape))[0]

        for r_idx, c_idx in sorted_indices:
            if r_idx in matched_tracks or c_idx in matched_candidates:
                continue
            if dist_matrix[r_idx, c_idx] > self.max_tracking_dist:
                break

            matched_tracks.add(r_idx)
            matched_candidates.add(c_idx)

            matched_track = active_tracks[r_idx]
            cand = candidates[c_idx]

            # Update tracked ROI
            matched_track.centroid = cand.centroid
            matched_track.bbox = (cand.x, cand.y, cand.w, cand.h)
            matched_track.area = cand.area
            matched_track.mean_v = cand.mean_v
            matched_track.disappeared_frames = 0
            matched_track.circularity = self.compute_circularity(cand.contour, cand.area)

            # Signal feature: normalized area oscillation x[n]
            # Combining boundary intensity and area captures flame perimeter vibration
            signal_feature = float(cand.area * (cand.mean_v / 255.0))
            matched_track.signal_buffer.append(signal_feature)
            matched_track.area_buffer.append(float(cand.area))
            matched_track.intensity_buffer.append(float(cand.mean_v))
            matched_track.centroid_history.append(cand.centroid)

            # Spatial internal flame texture check (rejects smooth plastic LEDs & smooth red cloth)
            if gray_frame is not None and gray_frame.size > 0:
                gh, gw = gray_frame.shape[:2]
                rx1, ry1 = max(0, cand.x), max(0, cand.y)
                rx2, ry2 = min(gw, cand.x + cand.w), min(gh, cand.y + cand.h)
                if (rx2 - rx1) >= 4 and (ry2 - ry1) >= 4:
                    lap_std = float(cv2.Laplacian(gray_frame[ry1:ry2, rx1:rx2], cv2.CV_32F).std())
                    matched_track.has_thermal_texture = (lap_std >= self.min_flame_laplacian)

            # Incandescent core radiance check (rejects dim lit red fabric/wall reflections)
            if hsv_frame is not None and hsv_frame.size > 0:
                hh, hw = hsv_frame.shape[:2]
                rx1, ry1 = max(0, cand.x), max(0, cand.y)
                rx2, ry2 = min(hw, cand.x + cand.w), min(hh, cand.y + cand.h)
                if (rx2 - rx1) >= 2 and (ry2 - ry1) >= 2:
                    p95_v = float(np.percentile(hsv_frame[ry1:ry2, rx1:rx2, 2], 95))
                    matched_track.has_incandescent_core = (p95_v >= self.min_core_p95_v)

            # Reject rigid objects translating horizontally/persistently (e.g. waving red shirt or hand-held LED lamp)
            # Note: 1g flames oscillate vertically (dy) around a fixed base, so check net drift and horizontal motion.
            is_fast_translation = False
            if not self.nasa_microgravity_mode and len(matched_track.centroid_history) >= 6:
                pts = list(matched_track.centroid_history)[-8:]
                n_steps = max(1, len(pts) - 1)
                net_disp = float(np.hypot(pts[-1][0] - pts[0][0], pts[-1][1] - pts[0][1])) / n_steps
                mean_dx = float(np.mean([abs(pts[k][0] - pts[k - 1][0]) for k in range(1, len(pts))]))
                if net_disp > self.max_centroid_step or mean_dx > 4.5:
                    is_fast_translation = True

            # Compute FFT Metrics
            fft_res = self.compute_fft_metrics(matched_track.signal_buffer, fps=fps)
            passes_spatial = (
                self.nasa_microgravity_mode
                or (not is_fast_translation and matched_track.has_thermal_texture and matched_track.has_incandescent_core)
            )
            if not passes_spatial:
                fft_res.is_flickering = False
            matched_track.last_fft = fft_res

            # Verification persistence logic across frames
            if fft_res.is_flickering:
                matched_track.was_verified = True
                matched_track.consecutive_hits += 1
            elif (
                matched_track.was_verified
                and (len(matched_track.signal_buffer) >= 12)
                and (matched_track.disappeared_frames == 0)
                and passes_spatial
            ):
                # Sustain positive verification during momentary boundary dips if dynamic signal continues
                # Strictly require dominant frequency and amplitude to stay within convective flame band
                in_band = (self.freq_low_hz <= fft_res.dominant_freq_hz <= (self.freq_high_hz + 2.0))
                if (
                    in_band
                    and (self.min_signal_std <= fft_res.signal_std_norm <= self.max_signal_std)
                    and (fft_res.fer_score >= (self.fer_threshold * 0.70))
                ):
                    matched_track.last_fft.is_flickering = True
                else:
                    matched_track.was_verified = False
            else:
                matched_track.was_verified = False

            # Compute NASA microgravity comparison if enabled or requested
            if self.nasa_microgravity_mode or fft_res.buffer_fill_ratio >= 0.5:
                nasa_comp = self.evaluate_nasa_microgravity(
                    fft_res, matched_track.circularity
                )
                matched_track.nasa_comparison = nasa_comp
                # If operating in NASA Microgravity mode and 0g spherical flame criteria met
                if self.nasa_microgravity_mode and nasa_comp.is_nasa_0g_flame and (len(matched_track.signal_buffer) >= min(12, self.window_size)):
                    matched_track.last_fft.is_flickering = True
                    matched_track.was_verified = True

        # Increment disappeared counter for unmatched active tracks
        for r_idx, track in enumerate(active_tracks):
            if r_idx not in matched_tracks:
                track.disappeared_frames += 1
                if track.disappeared_frames > self.max_disappeared:
                    if track.track_id in self.tracked_rois:
                        del self.tracked_rois[track.track_id]

        # Register new tracks for unmatched candidates
        for c_idx, cand in enumerate(candidates):
            if c_idx not in matched_candidates:
                self._register_new_track(cand)

        # 1. Track deduplication: merge/prune near-identical tracks (< 32px separation)
        active_list = list(self.tracked_rois.values())
        to_delete = set()
        for i in range(len(active_list)):
            if active_list[i].track_id in to_delete:
                continue
            for j in range(i + 1, len(active_list)):
                if active_list[j].track_id in to_delete:
                    continue
                t1 = active_list[i]
                t2 = active_list[j]
                dist = float(np.hypot(t1.centroid[0] - t2.centroid[0], t1.centroid[1] - t2.centroid[1]))
                if dist < 32.0:
                    # Keep the track with higher emission brightness (mean_v)
                    if t1.mean_v >= t2.mean_v:
                        to_delete.add(t2.track_id)
                    else:
                        to_delete.add(t1.track_id)
                        break
        for tid in to_delete:
            if tid in self.tracked_rois:
                del self.tracked_rois[tid]

        # 2. Multi-track secondary reflection suppression:
        # Detect and mark secondary reflection tracks on skin/fingers/casing caused by radiant flame flicker
        all_tracks = list(self.tracked_rois.values())
        for t in all_tracks:
            t.is_secondary_reflection = False

        verified_tracks = [t for t in all_tracks if t.last_fft is not None and t.last_fft.is_flickering]
        if len(verified_tracks) > 1:
            # Sort verified tracks by emission intensity (mean_v) descending
            sorted_by_v = sorted(verified_tracks, key=lambda t: t.mean_v, reverse=True)
            core_emitter = sorted_by_v[0]
            # If the primary emitter is bright enough to cast reflections (mean_v >= 180)
            if core_emitter.mean_v >= 180.0:
                dcx, dcy = core_emitter.centroid
                for t in sorted_by_v[1:]:
                    dist = float(np.hypot(t.centroid[0] - dcx, t.centroid[1] - dcy))
                    # Reflection within 95 pixels and lower brightness
                    if dist < 95.0 and t.mean_v < (core_emitter.mean_v * 0.95):
                        t.is_secondary_reflection = True

        return list(self.tracked_rois.values())

    def _register_new_track(self, cand: FireCandidateROI) -> TrackedFireROI:
        """Register a new track for an unmatched fire candidate."""
        new_track = TrackedFireROI(
            track_id=self.next_track_id,
            centroid=cand.centroid,
            bbox=(cand.x, cand.y, cand.w, cand.h),
            area=cand.area,
            mean_v=cand.mean_v,
            circularity=self.compute_circularity(cand.contour, cand.area),
            signal_buffer=deque(maxlen=self.window_size),
            area_buffer=deque(maxlen=self.window_size),
            intensity_buffer=deque(maxlen=self.window_size),
        )
        self.next_track_id += 1

        signal_feature = float(cand.area * (cand.mean_v / 255.0))
        new_track.signal_buffer.append(signal_feature)
        new_track.area_buffer.append(float(cand.area))
        new_track.intensity_buffer.append(float(cand.mean_v))
        new_track.centroid_history.append(cand.centroid)

        self.tracked_rois[new_track.track_id] = new_track
        return new_track
