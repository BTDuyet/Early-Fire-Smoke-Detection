"""
Extension 2: IoT Multi-Sensor Fusion & Relay Siren Bridge
Project: Early Fire and Smoke Detection from Security Cameras (NASA #8 Context)

Architectural Role:
- Fuses optical camera vision probabilities with physical thermistor / smoke sensors:
  * Absolute Temperature T (°C) (Threshold e.g. > 55°C).
  * Rate-of-Rise (RoR = Delta T / Delta t in °C/min) (Threshold e.g. > 5°C/min).
  * Combustible Gas / Aerosol concentration (PPM).
- Executes multi-sensor Bayesian / heuristic evidence fusion.
- Dispatches emergency siren relay triggers via MQTT / Serial callback interface.
"""

import time
from collections import deque
from dataclasses import dataclass
from typing import Callable, Deque, Dict, List, Optional, Tuple


@dataclass
class IoTSensorReading:
    """Individual environmental telemetry reading."""

    timestamp: float
    temperature_celsius: float
    gas_ppm: float
    humidity_percent: float = 50.0


@dataclass
class FusedAlarmStatus:
    """Consolidated optical-thermal alarm decision."""

    is_alarm: bool
    combined_threat_score: float
    camera_confidence: float
    temperature_celsius: float
    rate_of_rise_c_per_min: float
    gas_ppm: float
    siren_relay_active: bool
    trigger_reason: str


class IoTSensorBridge:
    """Bridges optical CCTV alerts with real-time temperature, gas, and relay hardware."""

    def __init__(
        self,
        temp_threshold_c: float = 55.0,
        ror_threshold_c_per_min: float = 5.0,
        gas_threshold_ppm: float = 350.0,
        weight_camera: float = 0.50,
        weight_temp: float = 0.30,
        weight_gas: float = 0.20,
        alarm_threshold: float = 0.70,
        relay_callback: Optional[Callable[[bool, str], None]] = None,
    ) -> None:
        self.temp_threshold_c = temp_threshold_c
        self.ror_threshold_c_per_min = ror_threshold_c_per_min
        self.gas_threshold_ppm = gas_threshold_ppm

        self.w_cam = weight_camera
        self.w_temp = weight_temp
        self.w_gas = weight_gas
        self.alarm_threshold = alarm_threshold
        self.relay_callback = relay_callback

        self.reading_history: Deque[IoTSensorReading] = deque(maxlen=60)
        self.siren_active: bool = False

    def add_telemetry(self, temp_c: float, gas_ppm: float, timestamp: Optional[float] = None) -> None:
        """Record fresh telemetry sample."""
        ts = timestamp if timestamp is not None else time.time()
        self.reading_history.append(IoTSensorReading(timestamp=ts, temperature_celsius=temp_c, gas_ppm=gas_ppm))

    def compute_rate_of_rise(self) -> float:
        """
        Calculate Rate-of-Rise (Delta T / Delta t in °C/min) over recent telemetry samples.
        """
        if len(self.reading_history) < 2:
            return 0.0

        first = self.reading_history[0]
        last = self.reading_history[-1]

        dt_sec = max(1.0, last.timestamp - first.timestamp)
        dt_min = dt_sec / 60.0
        d_temp = last.temperature_celsius - first.temperature_celsius

        ror = max(0.0, float(d_temp / dt_min))
        return ror

    def evaluate_fusion(
        self,
        camera_confidence: float,
        current_temp_c: Optional[float] = None,
        current_gas_ppm: Optional[float] = None,
    ) -> FusedAlarmStatus:
        """
        Fuse camera confidence with telemetry to trigger hardware sirens.
        """
        if current_temp_c is not None and current_gas_ppm is not None:
            self.add_telemetry(current_temp_c, current_gas_ppm)

        if len(self.reading_history) > 0:
            latest = self.reading_history[-1]
            temp = latest.temperature_celsius
            gas = latest.gas_ppm
        else:
            temp = 25.0
            gas = 50.0

        ror = self.compute_rate_of_rise()

        # Thermal score (Normalized against thresholds)
        temp_score = min(1.0, max(temp / self.temp_threshold_c, ror / self.ror_threshold_c_per_min))
        # Gas score
        gas_score = min(1.0, gas / self.gas_threshold_ppm)

        # Fused threat score
        fused_score = (
            self.w_cam * camera_confidence
            + self.w_temp * temp_score
            + self.w_gas * gas_score
        )

        # Dual Confirmation Logic:
        # 1. Very high camera confidence (>0.85) triggers alarm immediately
        # 2. Or moderate camera confidence (>0.50) confirmed by rising temp / gas triggers alarm
        reasons = []
        is_alarm = False

        if fused_score >= self.alarm_threshold:
            is_alarm = True
            reasons.append(f"Combined score {fused_score:.2f} >= {self.alarm_threshold}")

        if camera_confidence >= 0.85:
            is_alarm = True
            reasons.append("High-confidence optical fire/smoke verified")

        if (camera_confidence >= 0.50) and ((temp >= self.temp_threshold_c) or (ror >= self.ror_threshold_c_per_min)):
            is_alarm = True
            reasons.append(f"Dual confirmation: Camera ({camera_confidence:.2f}) + Thermal spike ({temp:.1f}°C, RoR={ror:.1f}°C/min)")

        # Trigger relay callback on state change
        if is_alarm != self.siren_active:
            self.siren_active = is_alarm
            if self.relay_callback:
                self.relay_callback(self.siren_active, "; ".join(reasons))

        return FusedAlarmStatus(
            is_alarm=is_alarm,
            combined_threat_score=float(fused_score),
            camera_confidence=float(camera_confidence),
            temperature_celsius=float(temp),
            rate_of_rise_c_per_min=float(ror),
            gas_ppm=float(gas),
            siren_relay_active=self.siren_active,
            trigger_reason="; ".join(reasons) if reasons else "Normal conditions",
        )
