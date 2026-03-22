from collections import deque
from datetime import datetime
from typing import Deque, Dict, List

import cv2
import numpy as np


class DashboardState:
    def __init__(self, history_size: int = 120, panel_width: int = 380) -> None:
        self.history_size = history_size
        self.panel_width = panel_width

        self.time_history: Deque[float] = deque(maxlen=history_size)
        self.vehicle_count_history: Deque[int] = deque(maxlen=history_size)
        self.avg_speed_history: Deque[float] = deque(maxlen=history_size)

        self.alert_type_counts: Dict[str, int] = {
            "sudden_speed_drop": 0,
            "proximity_risk": 0,
            "accident_detected": 0,
        }
        self.recent_alert_messages: Deque[str] = deque(maxlen=5)

        self.last_vehicle_count = 0
        self.last_avg_speed = 0.0
        self.last_congestion = False
        self.last_fps = 0.0
        self.risk_score = 0.0

    def update(self, timestamp: float, traffic_metrics: Dict, alerts: List[Dict], fps: float) -> None:
        vehicle_count = int(traffic_metrics.get("vehicle_count", 0))
        avg_speed = float(traffic_metrics.get("avg_speed_mps", 0.0))
        congested = bool(traffic_metrics.get("congested", False))

        self.time_history.append(timestamp)
        self.vehicle_count_history.append(vehicle_count)
        self.avg_speed_history.append(avg_speed)

        self.last_vehicle_count = vehicle_count
        self.last_avg_speed = avg_speed
        self.last_congestion = congested
        self.last_fps = fps

        for alert in alerts:
            alert_type = alert.get("type", "unknown")
            if alert_type in self.alert_type_counts:
                self.alert_type_counts[alert_type] += 1
            message = alert.get("message", "Alert")
            if len(message) > 45:
                message = message[:42] + "..."
            self.recent_alert_messages.appendleft(message)

        accident_count = sum(1 for alert in alerts if alert.get("type") == "accident_detected")
        self.risk_score = self._compute_risk_score(
            len(alerts),
            vehicle_count,
            avg_speed,
            congested,
            accident_count,
        )

    @staticmethod
    def _compute_risk_score(
        alert_count: int,
        vehicle_count: int,
        avg_speed: float,
        congested: bool,
        accident_count: int,
    ) -> float:
        congestion_component = 25.0 if congested else 0.0
        density_component = min(25.0, vehicle_count * 2.0)
        alert_component = min(35.0, alert_count * 12.0)
        speed_component = max(0.0, min(15.0, (3.0 - avg_speed) * 5.0))
        accident_component = min(25.0, accident_count * 20.0)

        score = congestion_component + density_component + alert_component + speed_component + accident_component
        return max(0.0, min(100.0, score))

    def render(self, frame) -> np.ndarray:
        h, w, _ = frame.shape
        dashboard = np.zeros((h, self.panel_width, 3), dtype=np.uint8)
        dashboard[:] = (30, 30, 30)

        cv2.putText(
            dashboard,
            "Traffic Dashboard",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
        )

        timestamp_text = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        cv2.putText(dashboard, timestamp_text, (20, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)

        y = 95
        y = self._metric_line(dashboard, y, f"FPS: {self.last_fps:.1f}", (200, 255, 200))
        y = self._metric_line(dashboard, y, f"Vehicle Count: {self.last_vehicle_count}", (255, 255, 255))
        y = self._metric_line(dashboard, y, f"Avg Speed: {self.last_avg_speed:.2f} m/s", (255, 255, 255))

        congestion_text = "Congestion: YES" if self.last_congestion else "Congestion: NO"
        congestion_color = (60, 60, 255) if self.last_congestion else (60, 255, 60)
        y = self._metric_line(dashboard, y, congestion_text, congestion_color)

        risk_color = (0, 255, 255) if self.risk_score < 45 else (0, 165, 255) if self.risk_score < 70 else (0, 0, 255)
        y = self._metric_line(dashboard, y, f"Risk Score: {self.risk_score:.1f}/100", risk_color)

        cv2.line(dashboard, (20, y), (self.panel_width - 20, y), (90, 90, 90), 1)
        y += 20

        cv2.putText(dashboard, "Alert Totals", (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 1)
        y += 24
        y = self._metric_line(
            dashboard,
            y,
            f"Sudden speed drops: {self.alert_type_counts['sudden_speed_drop']}",
            (0, 180, 255),
            0.5,
        )
        y = self._metric_line(
            dashboard,
            y,
            f"Proximity risks: {self.alert_type_counts['proximity_risk']}",
            (0, 180, 255),
            0.5,
        )
        y = self._metric_line(
            dashboard,
            y,
            f"Accidents detected: {self.alert_type_counts['accident_detected']}",
            (0, 80, 255),
            0.5,
        )

        y += 6
        cv2.line(dashboard, (20, y), (self.panel_width - 20, y), (90, 90, 90), 1)
        y += 18

        cv2.putText(dashboard, "Recent Alerts", (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 1)
        y += 22
        for message in list(self.recent_alert_messages)[:4]:
            cv2.putText(dashboard, f"- {message}", (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (220, 220, 220), 1)
            y += 18

        chart_top = max(y + 12, int(h * 0.63))
        chart_bottom = h - 20
        chart_height = chart_bottom - chart_top

        if chart_height > 60:
            half = chart_height // 2
            self._draw_sparkline(
                dashboard,
                list(self.vehicle_count_history),
                20,
                chart_top,
                self.panel_width - 40,
                half - 8,
                (0, 255, 255),
                "Vehicle Count Trend",
            )
            self._draw_sparkline(
                dashboard,
                list(self.avg_speed_history),
                20,
                chart_top + half,
                self.panel_width - 40,
                half - 8,
                (255, 180, 0),
                "Avg Speed Trend",
            )

        return np.hstack([frame, dashboard])

    @staticmethod
    def _metric_line(canvas, y: int, text: str, color, scale: float = 0.57) -> int:
        cv2.putText(canvas, text, (20, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1)
        return y + 24

    @staticmethod
    def _draw_sparkline(canvas, values: List[float], x: int, y: int, width: int, height: int, color, title: str) -> None:
        cv2.rectangle(canvas, (x, y), (x + width, y + height), (80, 80, 80), 1)
        cv2.putText(canvas, title, (x + 5, y + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 200, 200), 1)

        if len(values) < 2:
            return

        min_v = min(values)
        max_v = max(values)
        if abs(max_v - min_v) < 1e-6:
            max_v = min_v + 1.0

        points = []
        for idx, val in enumerate(values):
            px = x + int((idx / (len(values) - 1)) * (width - 1))
            normalized = (val - min_v) / (max_v - min_v)
            py = y + height - 4 - int(normalized * (height - 22))
            points.append((px, py))

        cv2.polylines(canvas, [np.array(points, dtype=np.int32)], False, color, 2)
