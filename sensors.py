import math
from collections import deque
 
 
class KinematicsEstimator:
    """
    Estimates per-vehicle speed and acceleration from pixel-space
    bounding box history. Applies EMA smoothing and acceleration clamping.
    """
 
    def __init__(
        self,
        meter_per_pixel: float = 0.05,
        smoothing_alpha: float = 0.35,
        max_abs_acceleration: float = 15.0,
    ) -> None:
        self.meter_per_pixel = meter_per_pixel
        self.smoothing_alpha = smoothing_alpha
        self.max_abs_acceleration = max_abs_acceleration
 
    def calibrate(self, known_distance_meters: float, known_distance_pixels: float) -> None:
        """
        Calibrate meter_per_pixel using a known real-world reference.
        Example: a lane marking that is 3.0m long spans 60px on screen
            → estimator.calibrate(3.0, 60)
        """
        if known_distance_pixels > 0:
            self.meter_per_pixel = known_distance_meters / known_distance_pixels
            print(f"[Kinematics] Calibrated: {self.meter_per_pixel:.5f} m/px")
 
    def update_track(self, track: dict, timestamp: float) -> None:
        """
        Update speed and acceleration estimates for a single track dict.
        Mutates track in-place, adding 'speed' and 'acceleration' keys.
        """
        history = track.get("history", [])
        if len(history) < 2:
            track["speed"] = 0.0
            track["acceleration"] = 0.0
            return
 
        # Use a wider window for more stable speed estimate
        base_idx = -5 if len(history) >= 5 else -2
        prev_t, prev_center = history[base_idx]
        cur_t, cur_center = history[-1]
        dt = max(cur_t - prev_t, 1e-6)
 
        dx = cur_center[0] - prev_center[0]
        dy = cur_center[1] - prev_center[1]
        distance_px = math.hypot(dx, dy)
        raw_speed_mps = (distance_px * self.meter_per_pixel) / dt
 
        # EMA smoothing
        prev_smoothed_speed = track.get("speed", 0.0)
        speed_mps = (
            self.smoothing_alpha * raw_speed_mps
            + (1.0 - self.smoothing_alpha) * prev_smoothed_speed
        )
 
        # FIX: use setdefault so this never crashes on a missing key
        speed_history = track.setdefault("speed_history", deque(maxlen=30))
        speed_history.append((timestamp, speed_mps))
 
        acceleration = 0.0
        if len(speed_history) >= 2:
            v_prev_t, v_prev = speed_history[-2]
            v_cur_t, v_cur = speed_history[-1]
            dv_t = max(v_cur_t - v_prev_t, 1e-6)
            raw_accel = (v_cur - v_prev) / dv_t
            acceleration = max(
                -self.max_abs_acceleration,
                min(self.max_abs_acceleration, raw_accel),
            )
 
        track["speed"] = speed_mps
        track["acceleration"] = acceleration
 