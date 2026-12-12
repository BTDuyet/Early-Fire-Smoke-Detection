"""
Synthetic Video Scene Generator for Fire, Smoke, and Hard-Negative Evaluation
Project: Early Fire and Smoke Detection from Security Cameras (NASA #8 Context)

Generates synthetic 640x480 video frames simulating:
1. Textured realistic indoor/outdoor background (walls, brick lines, floor, objects).
2. Moving Red Shirt (Hard Negative: moving red object with steady shape, no 2-10 Hz flicker).
3. 1 Hz Blinking Light (Hard Negative: periodic light flashing at 1.0 Hz, outside 2-10 Hz band).
4. Realistic 5.5 Hz Flickering Flame (Positive: turbulent buoyant flicker in 2-10 Hz, flame color).
5. Spreading Diffuse Smoke (Positive: semi-transparent aerosol scattering, WEDR > 0.6, CDR > 0.4).
6. 0g NASA Microgravity Flame (Spherical quiescent flame with pure molecular diffusion).
"""

from typing import Generator, Tuple
import cv2
import numpy as np


class SyntheticFireSmokeGenerator:
    """Generates synthetic video sequences testing positive fire/smoke and hard negative scenarios."""

    def __init__(
        self,
        width: int = 640,
        height: int = 480,
        fps: float = 30.0,
        nasa_mode: bool = False,
    ) -> None:
        self.width = width
        self.height = height
        self.fps = fps
        self.nasa_mode = nasa_mode

        # Pre-render a textured background with multi-scale geometric edges
        self.bg = np.zeros((height, width, 3), dtype=np.uint8)
        # Wall color
        self.bg[:320, :] = (120, 115, 110)
        # Floor color
        self.bg[320:, :] = (85, 80, 75)

        # Draw architectural brick/tile lines on wall (provides rich high-frequency edge energy for wavelet)
        for y in range(0, 320, 24):
            cv2.line(self.bg, (0, y), (width, y), (70, 65, 60), 2)
        for y in range(0, 320, 48):
            for x in range(0, width, 48):
                cv2.line(self.bg, (x, y), (x, y + 24), (70, 65, 60), 2)
        for y in range(24, 320, 48):
            for x in range(24, width, 48):
                cv2.line(self.bg, (x, y), (x, y + 24), (70, 65, 60), 2)

        # Floor tile perspective lines
        for x in range(0, width, 40):
            cv2.line(self.bg, (x, 320), (int(x * 1.3) - 80, height), (50, 45, 40), 2)
        for y in range(320, height, 32):
            cv2.line(self.bg, (0, y), (width, y), (50, 45, 40), 2)

        # Door frame & poster on wall
        cv2.rectangle(self.bg, (50, 80), (140, 320), (50, 40, 35), 4)
        cv2.rectangle(self.bg, (460, 60), (580, 180), (40, 90, 130), -1)
        cv2.putText(self.bg, "SAFETY FIRST", (470, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)

    def generate_frames(
        self,
        total_frames: int = 450,
    ) -> Generator[Tuple[int, np.ndarray, str], None, None]:
        """
        Stream synthetic frames demonstrating the full progression:
        - Frames 0 - 45: GMM background stabilization (clean scene).
        - Frames 46 - 150: Hard Negatives (Moving red shirt + 1 Hz blinking emergency light).
        - Frames 151 - 450: True Fire (5.5 Hz buoyant flame) + Spreading Smoke Plume.
        """
        for frame_idx in range(total_frames):
            frame = self.bg.copy()
            t_sec = float(frame_idx / self.fps)
            scene_desc = "Background Warmup"

            # -------------------------------------------------------------
            # Stage 1: Hard Negatives (Frames 46 to 180)
            # -------------------------------------------------------------
            if 45 <= frame_idx <= 180:
                scene_desc = "Hard Negative: Moving Red Shirt + 1Hz Blinking Light"
                # 1. Moving person with Red Shirt
                # Moves across the corridor from x=160 to x=440
                person_x = int(160 + (frame_idx - 45) * 2.1)
                person_y = 210

                # Red shirt (High Cr, low Cb, Hue in red range, BUT NO 2-10 Hz flicker!)
                cv2.rectangle(frame, (person_x, person_y), (person_x + 38, person_y + 65), (25, 25, 220), -1)
                # Head
                cv2.circle(frame, (person_x + 19, person_y - 12), 14, (140, 180, 210), -1)
                # Trousers
                cv2.rectangle(frame, (person_x + 4, person_y + 65), (person_x + 34, person_y + 125), (70, 50, 40), -1)

                # 2. 1 Hz Blinking LED Light on ceiling (Flashing at 1 Hz, outside 2-10 Hz band)
                blink_on = (int(t_sec * 2.0) % 2) == 0
                led_color = (40, 210, 255) if blink_on else (20, 60, 80)
                cv2.circle(frame, (320, 35), 12, led_color, -1)
                if blink_on:
                    cv2.circle(frame, (320, 35), 24, (20, 150, 200), 2)

            # -------------------------------------------------------------
            # Stage 2: True Fire & Smoke (Frames 181 to 450)
            # -------------------------------------------------------------
            if frame_idx > 180:
                scene_desc = "TRUE THREAT: 5.5Hz Buoyant Fire & Spreading Smoke"
                burn_frame = frame_idx - 180

                # 1. Flame Modeling
                flame_base_x = 260
                flame_base_y = 310

                if self.nasa_mode:
                    # NASA #8 Microgravity Flame: Stable spherical flame, no 2-10 Hz buoyant flicker
                    radius = 22 + int(np.sin(t_sec * 0.4) * 2)
                    cv2.circle(frame, (flame_base_x, flame_base_y - 20), radius, (20, 130, 255), -1)
                    cv2.circle(frame, (flame_base_x, flame_base_y - 20), int(radius * 0.6), (60, 220, 255), -1)
                else:
                    # 1g Earth Flame: Buoyant convection shedding at 5.5 Hz (within [2, 10] Hz band)
                    flicker_phase = 2.0 * np.pi * 5.5 * (burn_frame / self.fps)
                    flame_h = int(55 + 24 * np.sin(flicker_phase) + 8 * np.cos(flicker_phase * 1.8))
                    flame_w = int(32 + 10 * np.cos(flicker_phase))

                    # Flame geometry contour (teardrop)
                    flame_pts = np.array([
                        [flame_base_x - flame_w // 2, flame_base_y],
                        [flame_base_x - flame_w // 3, flame_base_y - flame_h // 2],
                        [flame_base_x, flame_base_y - flame_h],  # flickering tip
                        [flame_base_x + flame_w // 3, flame_base_y - flame_h // 2],
                        [flame_base_x + flame_w // 2, flame_base_y],
                    ], dtype=np.int32)

                    # Outer flame (Orange-Red: B=15, G=120, R=250)
                    cv2.fillPoly(frame, [flame_pts], (15, 120, 250))
                    # Inner core (Yellow: B=80, G=225, R=255)
                    core_pts = np.array([
                        [flame_base_x - flame_w // 4, flame_base_y],
                        [flame_base_x, flame_base_y - int(flame_h * 0.65)],
                        [flame_base_x + flame_w // 4, flame_base_y],
                    ], dtype=np.int32)
                    cv2.fillPoly(frame, [core_pts], (80, 225, 255))

                # 2. Smoke Modeling (Rising, spreading diffuse aerosol)
                smoke_spread = min(120, int(burn_frame * 0.45))
                sx1 = max(0, flame_base_x - 55 - smoke_spread // 2)
                sx2 = min(self.width, flame_base_x + 55 + smoke_spread // 2)
                sy1 = max(0, flame_base_y - 180 - smoke_spread // 3)
                sy2 = min(self.height, flame_base_y - 25)

                if sx2 > sx1 and sy2 > sy1:
                    roi = frame[sy1:sy2, sx1:sx2].astype(np.float32)
                    blurred_roi = cv2.GaussianBlur(roi, (11, 11), 3.0)
                    haze_color = np.array([145.0, 140.0, 138.0], dtype=np.float32)
                    rh, rw = roi.shape[:2]
                    dist_edge = np.minimum(
                        np.minimum(np.arange(rh)[:, None], rh - 1 - np.arange(rh)[:, None]),
                        np.minimum(np.arange(rw)[None, :], rw - 1 - np.arange(rw)[None, :]),
                    ).astype(np.float32)
                    feather = np.clip(dist_edge / 12.0, 0.0, 1.0)
                    yy_grid = np.arange(rh, dtype=np.float32)[:, None]
                    turb = 0.78 + 0.22 * np.sin(0.30 * burn_frame + 0.09 * yy_grid)
                    alpha_smoke = np.clip(0.75 * feather * turb, 0.0, 0.85)[:, :, np.newaxis]
                    smoke_layer = 0.30 * blurred_roi + 0.70 * haze_color
                    blended_smoke = np.clip((1.0 - alpha_smoke) * roi + alpha_smoke * smoke_layer, 0, 255).astype(np.uint8)
                    frame[sy1:sy2, sx1:sx2] = blended_smoke

            yield frame_idx + 1, frame, scene_desc
