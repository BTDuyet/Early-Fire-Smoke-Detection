"""
Extension 1: Lightweight Edge CNN Classifier (FireNet-Lite / MobileNetV3 Stub)
Project: Early Fire and Smoke Detection from Security Cameras (NASA #8 Context)

Architectural Role:
- Operates as a fast second-stage edge verification filter on candidate ROIs proposed
  by the classical pipeline (YCbCr + HSV + GMM).
- By only classifying 64x64 cropped patches instead of running a heavy CNN / YOLO across
  the full 640x480 frame, this design cuts edge inference compute by > 80%.
- Supports numpy-based tensor operations for standalone zero-dependency execution,
  with interfaces for loading ONNX runtime or PyTorch models when deployed on edge hardware.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np

from src.fire_color_segmenter import FireCandidateROI


class LightweightFireNetVerifier:
    """Lightweight 64x64 ROI CNN Classifier acting as second-stage verification filter."""

    def __init__(
        self,
        onnx_model_path: Optional[Union[str, Path]] = None,
        confidence_threshold: float = 0.65,
        target_roi_size: Tuple[int, int] = (64, 64),
    ) -> None:
        self.onnx_model_path = Path(onnx_model_path) if onnx_model_path else None
        self.confidence_threshold = confidence_threshold
        self.target_roi_size = target_roi_size
        self.onnx_session = None

        if self.onnx_model_path and self.onnx_model_path.exists():
            try:
                import onnxruntime as ort
                self.onnx_session = ort.InferenceSession(str(self.onnx_model_path))
            except ImportError:
                self.onnx_session = None

    def preprocess_patch(self, roi_bgr: np.ndarray) -> np.ndarray:
        """
        Resize ROI to 64x64, normalize intensities to [-1, 1], and format to CHW tensor.
        """
        resized = cv2.resize(roi_bgr, self.target_roi_size, interpolation=cv2.INTER_LINEAR)
        # Convert BGR to RGB and scale to [0, 1]
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        # ImageNet normalization: (x - mean) / std
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        norm = (rgb - mean) / std
        # Transpose HWC -> CHW and add batch dimension: (1, 3, 64, 64)
        tensor = np.transpose(norm, (2, 0, 1))[np.newaxis, :, :, :]
        return tensor

    def forward_feature_extractor(self, patch_bgr: np.ndarray) -> float:
        """
        Lightweight spatial feature extractor and flame confidence estimator.
        Evaluates core radiant energy, color gradient variance, and boundary sharpness.
        """
        hsv_patch = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2HSV)
        ycrcb_patch = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2YCrCb)

        # Core flame features: high Cr, high V, low S in core, high gradient on outer boundary
        v_ch = hsv_patch[:, :, 2].astype(np.float32)
        cr_ch = ycrcb_patch[:, :, 1].astype(np.float32)
        cb_ch = ycrcb_patch[:, :, 2].astype(np.float32)

        # Chromatic fire ratio
        fire_chroma_ratio = float(np.mean(cr_ch - cb_ch)) / 128.0

        # Boundary edge density
        laplacian = cv2.Laplacian(v_ch, cv2.CV_32F)
        edge_var = float(np.var(laplacian)) / 1000.0

        # High-intensity core ratio
        bright_ratio = float(np.count_nonzero(v_ch > 200)) / float(patch_bgr.shape[0] * patch_bgr.shape[1])

        # Sigmoid activation of weighted spatial flame features
        logits = 2.2 * fire_chroma_ratio + 1.2 * bright_ratio + 0.4 * min(edge_var, 1.5) - 0.5
        prob = float(1.0 / (1.0 + np.exp(-logits)))
        return np.clip(prob, 0.0, 1.0)

    def verify_candidate_patch(self, roi_bgr: np.ndarray) -> Tuple[bool, float]:
        """
        Classify a single 64x64 cropped patch.

        Returns:
            Tuple of (is_verified: bool, flame_probability: float).
        """
        if roi_bgr is None or roi_bgr.size == 0:
            return False, 0.0

        if self.onnx_session is not None:
            tensor = self.preprocess_patch(roi_bgr)
            input_name = self.onnx_session.get_inputs()[0].name
            outputs = self.onnx_session.run(None, {input_name: tensor})
            prob = float(outputs[0][0][1])  # Class 1 = Fire
        else:
            prob = self.forward_feature_extractor(roi_bgr)

        is_verified = prob >= self.confidence_threshold
        return is_verified, prob

    def filter_candidate_rois(
        self,
        full_bgr: np.ndarray,
        candidates: List[FireCandidateROI],
    ) -> List[FireCandidateROI]:
        """
        Crop each candidate ROI with a small margin, classify with FireNet, and filter out false proposals.
        """
        h_frame, w_frame = full_bgr.shape[:2]
        verified_candidates: List[FireCandidateROI] = []

        for cand in candidates:
            # Crop 64x64 with 10% context padding
            pad_x = int(cand.w * 0.1)
            pad_y = int(cand.h * 0.1)
            x1 = max(0, cand.x - pad_x)
            y1 = max(0, cand.y - pad_y)
            x2 = min(w_frame, cand.x + cand.w + pad_x)
            y2 = min(h_frame, cand.y + cand.h + pad_y)

            patch = full_bgr[y1:y2, x1:x2]
            is_verified, _prob = self.verify_candidate_patch(patch)

            if is_verified:
                verified_candidates.append(cand)

        return verified_candidates
