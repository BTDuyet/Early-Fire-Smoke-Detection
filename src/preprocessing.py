"""
Module: Preprocessing & Gaussian Mixture Model (MOG2) Background Subtraction
Project: Early Fire and Smoke Detection from Security Cameras (NASA #8 Context)

Provides standardized frame preprocessing:
- Resizing to configured dimensions (default 640x480).
- Multi-color-space transformations: BGR, Grayscale, HSV, and YCrCb (YCbCr).
- GMM (MOG2) motion segmentation with shadow suppression (filtering value 127).
- Morphological cleaning (Opening + Closing) for coherent motion blobs.
- Robust background image estimation (B_t) with graceful warmup fallback.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Generator, Optional, Tuple, Union

import cv2
import numpy as np
import yaml


@dataclass
class PreprocessedFrame:
    """Encapsulates all multi-spectral representations and background models for a single frame."""

    frame_idx: int
    bgr: np.ndarray             # Standardized BGR frame (H, W, 3)
    gray: np.ndarray            # Grayscale frame I_gray,t (H, W)
    hsv: np.ndarray             # HSV color space (H, W, 3)
    ycrcb: np.ndarray           # YCrCb color space (H, W, 3): Y=ch0, Cr=ch1, Cb=ch2
    motion_mask: np.ndarray     # Binary motion mask M_t (0 or 255), shadow-suppressed
    raw_fg_mask: np.ndarray     # Raw MOG2 foreground mask (includes shadow pixels == 127)
    background_bgr: np.ndarray  # Estimated background image B_t in BGR (H, W, 3)
    background_gray: np.ndarray # Estimated background image B_gray,t (H, W)
    is_warmed_up: bool          # Flag indicating whether GMM background has stabilized
    illumination_shock: bool = False  # Flag indicating sudden global illumination jump
    mean_luminance: float = 0.0       # Average scene brightness
    delta_luminance: float = 0.0      # Frame-to-frame global brightness difference

    @property
    def Y(self) -> np.ndarray:
        """Luminance channel Y."""
        return self.ycrcb[:, :, 0]

    @property
    def Cr(self) -> np.ndarray:
        """Red-difference chrominance Cr."""
        return self.ycrcb[:, :, 1]

    @property
    def Cb(self) -> np.ndarray:
        """Blue-difference chrominance Cb."""
        return self.ycrcb[:, :, 2]

    @property
    def H(self) -> np.ndarray:
        """Hue channel."""
        return self.hsv[:, :, 0]

    @property
    def S(self) -> np.ndarray:
        """Saturation channel."""
        return self.hsv[:, :, 1]

    @property
    def V(self) -> np.ndarray:
        """Value (brightness) channel."""
        return self.hsv[:, :, 2]


class VideoPreprocessor:
    """Standardized video preprocessor and GMM (MOG2) background subtractor."""

    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None,
        config_path: Optional[Union[str, Path]] = None,
        target_width: Optional[int] = None,
        target_height: Optional[int] = None,
        history: Optional[int] = None,
        var_threshold: Optional[float] = None,
        detect_shadows: Optional[bool] = None,
        **kwargs: Any,
    ) -> None:
        """
        Initialize preprocessor with configuration parameters.

        Args:
            config: In-memory dictionary containing configuration settings.
            config_path: Path to config.yaml if config dictionary is not provided.
            target_width: Desired standardized frame width.
            target_height: Desired standardized frame height.
        """
        if config is not None:
            self.cfg = config
        elif config_path is not None:
            with open(config_path, "r", encoding="utf-8") as f:
                self.cfg = yaml.safe_load(f)
        else:
            default_config_file = Path(__file__).resolve().parent.parent / "config" / "config.yaml"
            if default_config_file.exists():
                with open(default_config_file, "r", encoding="utf-8") as f:
                    self.cfg = yaml.safe_load(f)
            else:
                self.cfg = {}

        # Video dimension parameters
        video_cfg = self.cfg.get("video", {})
        self.target_width: int = int(target_width if target_width is not None else video_cfg.get("target_width", 640))
        self.target_height: int = int(target_height if target_height is not None else video_cfg.get("target_height", 480))
        self.target_size: Tuple[int, int] = (self.target_width, self.target_height)

        # GMM parameters
        gmm_cfg = self.cfg.get("gmm", {})
        self.history: int = int(history if history is not None else gmm_cfg.get("history", 500))
        self.var_threshold: float = float(var_threshold if var_threshold is not None else gmm_cfg.get("var_threshold", 16.0))
        self.detect_shadows: bool = bool(detect_shadows if detect_shadows is not None else gmm_cfg.get("detect_shadows", True))
        self.learning_rate: float = float(gmm_cfg.get("learning_rate", -1.0))
        self.warmup_frames: int = int(gmm_cfg.get("warmup_frames", 30))

        # Morphological kernels for motion mask cleaning
        self.kernel_open: np.ndarray = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        self.kernel_close: np.ndarray = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))

        # Initialize MOG2 Background Subtractor
        self.subtractor: cv2.BackgroundSubtractorMOG2 = cv2.createBackgroundSubtractorMOG2(
            history=self.history,
            varThreshold=self.var_threshold,
            detectShadows=self.detect_shadows,
        )

        # State tracking
        self.frame_count: int = 0
        self._last_valid_bg_bgr: Optional[np.ndarray] = None
        self.last_mean_luminance: Optional[float] = None
        self.shock_threshold: float = float(gmm_cfg.get("shock_threshold", 22.0))
        self.shock_cooldown_frames: int = 0
        self.readapt_frames: int = 0
        self.bg_lum_diff_threshold: float = float(gmm_cfg.get("bg_lum_diff_threshold", 11.0))

    def reset(self) -> None:
        """Reset internal frame counter and re-instantiate background subtractor."""
        self.frame_count = 0
        self._last_valid_bg_bgr = None
        self.last_mean_luminance = None
        self.shock_cooldown_frames = 0
        self.readapt_frames = 0
        self.subtractor = cv2.createBackgroundSubtractorMOG2(
            history=self.history,
            varThreshold=self.var_threshold,
            detectShadows=self.detect_shadows,
        )

    def process(
        self,
        raw_frame: np.ndarray,
        frame_idx: Optional[int] = None,
        learning_rate: Optional[float] = None,
    ) -> PreprocessedFrame:
        """Alias for process_frame."""
        return self.process_frame(raw_frame, frame_idx=frame_idx, learning_rate=learning_rate)

    def process_frame(
        self,
        raw_frame: np.ndarray,
        frame_idx: Optional[int] = None,
        learning_rate: Optional[float] = None,
    ) -> PreprocessedFrame:
        """
        Process a single raw frame: standardization, color spaces, GMM subtraction, and cleaning.

        Args:
            raw_frame: Input raw image array in BGR format.
            frame_idx: Optional explicit frame index; increments automatically if omitted.
            learning_rate: Optional override for MOG2 learning rate.

        Returns:
            PreprocessedFrame instance containing all computed color maps and motion data.
        """
        if raw_frame is None or raw_frame.size == 0:
            raise ValueError("Input frame is empty or None.")

        if frame_idx is None:
            self.frame_count += 1
            current_idx = self.frame_count
        else:
            self.frame_count = frame_idx
            current_idx = frame_idx

        # 1. Standardize spatial dimensions (target_width x target_height)
        h, w = raw_frame.shape[:2]
        if (w, h) != self.target_size:
            bgr = cv2.resize(raw_frame, self.target_size, interpolation=cv2.INTER_LINEAR)
        else:
            bgr = raw_frame.copy()

        # 2. Multi-Color-Space Transformations
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)

        # Detect Sudden Global Illumination Shock (e.g. lights on/off, flash, car lights)
        current_mean_lum = float(np.mean(gray))
        delta_lum = 0.0
        is_shock = False

        if self.last_mean_luminance is not None:
            delta_lum = abs(current_mean_lum - self.last_mean_luminance)
            if delta_lum >= self.shock_threshold:
                is_shock = True
                # Brief 2-frame freeze to ignore momentary flashes before checking sustained shift
                self.shock_cooldown_frames = 2

        self.last_mean_luminance = current_mean_lum

        # Check if ambient lighting has permanently shifted away from learned background
        bg_lum_diff = 0.0
        if self._last_valid_bg_bgr is not None and self.frame_count >= self.warmup_frames:
            bg_mean_lum = float(np.mean(cv2.cvtColor(self._last_valid_bg_bgr, cv2.COLOR_BGR2GRAY)))
            bg_lum_diff = abs(current_mean_lum - bg_mean_lum)

        if self.shock_cooldown_frames > 0:
            is_shock = True
            self.shock_cooldown_frames -= 1
            lr = 0.0
        elif bg_lum_diff >= self.bg_lum_diff_threshold and self.readapt_frames == 0:
            # Sustained ambient illumination change (room lights turned ON/OFF):
            # rapidly re-adapt background model so static lit walls do not flood foreground
            self.readapt_frames = 20
            is_shock = True
            lr = 0.25
        elif self.readapt_frames > 0:
            is_shock = True
            self.readapt_frames -= 1
            lr = 0.25
        else:
            lr = self.learning_rate if learning_rate is None else learning_rate

        # 3. GMM (MOG2) Background Subtraction
        raw_fg_mask = self.subtractor.apply(bgr, learningRate=lr)

        # 4. Filter out shadow pixels
        # OpenCV MOG2 marks shadows as value 127 when detectShadows=True.
        # Only true moving foreground pixels (value 255) are retained.
        _, binary_motion = cv2.threshold(raw_fg_mask, 250, 255, cv2.THRESH_BINARY)

        # If a sudden light shock or re-adaptation covers >35% of the frame, suppress global lighting artifacts
        fg_coverage = float(np.count_nonzero(binary_motion)) / float(binary_motion.size)
        if is_shock and fg_coverage > 0.35:
            binary_motion = np.zeros_like(binary_motion)

        # 5. Morphological Opening (remove noise speckles) + Closing (bridge fractured components)
        clean_motion = cv2.morphologyEx(binary_motion, cv2.MORPH_OPEN, self.kernel_open)
        clean_motion = cv2.morphologyEx(clean_motion, cv2.MORPH_CLOSE, self.kernel_close)

        # 6. Retrieve estimated background image B_t
        bg_model = self.subtractor.getBackgroundImage()
        if bg_model is not None and bg_model.size > 0:
            bg_bgr = bg_model
            self._last_valid_bg_bgr = bg_model.copy()
        elif self._last_valid_bg_bgr is not None:
            bg_bgr = self._last_valid_bg_bgr.copy()
        else:
            # During early warmup before background model has formed, fallback to current frame
            bg_bgr = bgr.copy()

        bg_gray = cv2.cvtColor(bg_bgr, cv2.COLOR_BGR2GRAY)
        is_warmed_up = (self.frame_count >= self.warmup_frames) and (self._last_valid_bg_bgr is not None)

        return PreprocessedFrame(
            frame_idx=current_idx,
            bgr=bgr,
            gray=gray,
            hsv=hsv,
            ycrcb=ycrcb,
            motion_mask=clean_motion,
            raw_fg_mask=raw_fg_mask,
            background_bgr=bg_bgr,
            background_gray=bg_gray,
            is_warmed_up=is_warmed_up,
            illumination_shock=is_shock,
            mean_luminance=current_mean_lum,
            delta_luminance=delta_lum,
        )

    def stream_video(
        self,
        video_source: Union[str, int, Path],
        max_frames: Optional[int] = None,
    ) -> Generator[PreprocessedFrame, None, None]:
        """
        Convenience generator yielding PreprocessedFrame instances from video file or camera.

        Args:
            video_source: Path to video file or camera device index (e.g. 0).
            max_frames: Optional ceiling on total frames to process.

        Yields:
            PreprocessedFrame for each decoded frame.
        """
        cap = cv2.VideoCapture(str(video_source) if isinstance(video_source, Path) else video_source)
        if not cap.isOpened():
            raise IOError(f"Unable to open video source: {video_source}")

        self.reset()
        idx = 0
        try:
            while True:
                ret, frame = cap.read()
                if not ret or frame is None:
                    break

                idx += 1
                yield self.process_frame(frame, frame_idx=idx)

                if max_frames is not None and idx >= max_frames:
                    break
        finally:
            cap.release()
