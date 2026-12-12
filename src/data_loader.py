"""
Module: Video Data Loader & Storage Management
Project: Early Fire and Smoke Detection from Security Cameras (NASA #8 Context)

Features:
1. Automated Directory Management:
   - data/uploaded_videos/1_co_chay_khoi/ (Fire & Smoke positive videos)
   - data/uploaded_videos/2_khong_chay_ao_do_den_nhay/ (Hard negative non-fire videos)
2. Automated Ground Truth & Scenario Inference from Filenames / Directory Paths.
3. Automatic Stream Handling & Video Metadata Extraction.
"""

import os
import re
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np


# Standard project data directories
DATA_DIR = Path("data")
UPLOAD_BASE_DIR = DATA_DIR / "uploaded_videos"
DIR_POSITIVE = UPLOAD_BASE_DIR / "1_co_chay_khoi"
DIR_NEGATIVE = UPLOAD_BASE_DIR / "2_khong_chay_ao_do_den_nhay"

# Negative indicator keywords in filenames
NEGATIVE_KEYWORDS = [
    "neg", "non", "khong_chay", "ao_do", "red_shirt",
    "redshirt", "blink", "nhay", "den", "den_nhay",
    "light", "false", "ambient", "normal", "negative"
]


def ensure_upload_dirs() -> Dict[str, Path]:
    """
    Ensure dedicated upload folders exist inside the project workspace.

    Returns:
        Dictionary containing paths to base, positive, and negative directories.
    """
    UPLOAD_BASE_DIR.mkdir(parents=True, exist_ok=True)
    DIR_POSITIVE.mkdir(parents=True, exist_ok=True)
    DIR_NEGATIVE.mkdir(parents=True, exist_ok=True)

    # Place a README in each folder if not already present
    readme_pos = DIR_POSITIVE / "README.txt"
    if not readme_pos.exists():
        with open(readme_pos, "w", encoding="utf-8") as f:
            f.write("Thu muc chua cac video thuc te CO CHAY, CO KHOI.\nHe thong se tu dong tinh Precision, Recall va Thoi gian phat hien (Latency).\n")

    readme_neg = DIR_NEGATIVE / "README.txt"
    if not readme_neg.exists():
        with open(readme_neg, "w", encoding="utf-8") as f:
            f.write("Thu muc chua cac video KHONG CHAY (ao do, den nhay, nguoi qua lai, xe co).\nHe thong se tu dong do ti le bao dong gia (FAR: False Alarms / Hour).\n")

    return {
        "base": UPLOAD_BASE_DIR,
        "positive": DIR_POSITIVE,
        "negative": DIR_NEGATIVE,
    }


def is_negative_video(video_identifier: Union[str, Path]) -> bool:
    """
    Automatically determine whether a video is a Negative scenario (Non-fire)
    based on folder path or filename keywords.

    Args:
        video_identifier: File path or file name.

    Returns:
        True if video is classified as non-fire hard negative, False otherwise.
    """
    clean_str = str(video_identifier).lower().replace("\\", "/")
    
    # Check parent folder path
    if "2_khong_chay" in clean_str or "negative" in clean_str:
        return True
    if "1_co_chay" in clean_str:
        return False

    # Check filename keywords
    base_name = Path(video_identifier).name.lower()
    # Normalize underscores and dashes
    name_tokens = re.split(r"[\s_\-\.]+", base_name)
    
    for kw in NEGATIVE_KEYWORDS:
        if kw in name_tokens or kw in base_name:
            return True

    return False


def save_uploaded_video(
    file_bytes_or_buffer: Any,
    filename: str,
    is_negative: Optional[bool] = None,
) -> Tuple[Path, bool]:
    """
    Save an uploaded video stream into the appropriate dedicated subfolder.

    Args:
        file_bytes_or_buffer: Raw bytes or file-like buffer (e.g. Streamlit UploadedFile).
        filename: Original file name.
        is_negative: Optional manual override. If None, auto-detected.

    Returns:
        Tuple of (saved_file_path: Path, is_negative_detected: bool).
    """
    ensure_upload_dirs()

    # Auto-detect scenario type if not explicitly supplied
    if is_negative is None:
        neg_flag = is_negative_video(filename)
    else:
        neg_flag = bool(is_negative)

    target_dir = DIR_NEGATIVE if neg_flag else DIR_POSITIVE
    sanitized_name = Path(filename).name.replace(" ", "_")
    target_path = target_dir / sanitized_name

    # Write file bytes
    if hasattr(file_bytes_or_buffer, "getbuffer"):
        with open(target_path, "wb") as f:
            f.write(file_bytes_or_buffer.getbuffer())
    elif hasattr(file_bytes_or_buffer, "read"):
        with open(target_path, "wb") as f:
            f.write(file_bytes_or_buffer.read())
    elif isinstance(file_bytes_or_buffer, (bytes, bytearray)):
        with open(target_path, "wb") as f:
            f.write(file_bytes_or_buffer)
    else:
        # If it's already an existing file path, copy it
        shutil.copy2(str(file_bytes_or_buffer), str(target_path))

    return target_path, neg_flag


def get_video_metadata(video_source: Union[str, Path, int]) -> Dict[str, Any]:
    """
    Query video metadata including resolution, total frame count, and FPS.

    Args:
        video_source: File path or camera index.

    Returns:
        Dictionary containing width, height, fps, total_frames, and duration_sec.
    """
    cap = cv2.VideoCapture(str(video_source) if isinstance(video_source, Path) else video_source)
    if not cap.isOpened():
        return {
            "valid": False,
            "width": 640,
            "height": 480,
            "fps": 30.0,
            "total_frames": 0,
            "duration_sec": 0.0,
        }

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    if fps <= 0.0 or fps > 240.0 or np.isnan(fps):
        fps = 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration_sec = float(total_frames / fps) if (total_frames > 0 and fps > 0) else 0.0

    cap.release()
    return {
        "valid": True,
        "width": width,
        "height": height,
        "fps": fps,
        "total_frames": total_frames,
        "duration_sec": duration_sec,
    }


def list_existing_uploaded_videos() -> List[Dict[str, Any]]:
    """
    Enumerate all existing videos inside data/uploaded_videos/ across both categories.

    Returns:
        List of dictionaries with file details (path, filename, category, is_negative, size_mb).
    """
    ensure_upload_dirs()
    valid_exts = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
    videos = []

    for f in UPLOAD_BASE_DIR.glob("**/*"):
        if f.is_file() and f.suffix.lower() in valid_exts:
            is_neg = is_negative_video(f)
            cat_name = "2. Khong Chay (Hard Negative)" if is_neg else "1. Co Chay / Khoi"
            videos.append({
                "path": str(f),
                "filename": f.name,
                "category": cat_name,
                "is_negative": is_neg,
                "size_mb": round(f.stat().st_size / (1024 * 1024), 2),
                "modified": f.stat().st_mtime,
            })

    # Sort descending by modification time
    videos.sort(key=lambda v: v["modified"], reverse=True)
    return videos

