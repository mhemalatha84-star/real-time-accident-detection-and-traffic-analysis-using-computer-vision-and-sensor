import argparse
import csv
import time
from pathlib import Path
from threading import Lock, Thread
from typing import Dict, List, Set

import cv2

from dashboard import DashboardState
from detector import YOLOVehicleDetector
from logic import AccidentDetector, TrafficAnalyzer
from sensors import KinematicsEstimator
from tracker import VehicleTracker


# ---------------------------------------------------------------------------
# Threaded video capture — reads frames in a background thread so the main
# loop is never blocked waiting for the next frame from the camera/file.
# ---------------------------------------------------------------------------

class VideoStream:
    def __init__(self, src) -> None:
        self.src = src
        self.is_camera_source = isinstance(src, int)
        self.cap = cv2.VideoCapture(src)
        if not self.cap.isOpened():
            raise RuntimeError(
                "Could not access video source. "
                "Check the camera index or file path."
            )
        self._lock = Lock()
        self._running = False

        if self.is_camera_source:
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            self.ret, self.frame = self.cap.read()
            self._running = True
            Thread(target=self._update, daemon=True).start()
        else:
            self.ret, self.frame = True, None

    def _update(self) -> None:
        while self._running:
            ret, frame = self.cap.read()
            with self._lock:
                self.ret, self.frame = ret, frame

    def read(self):
        if not self.is_camera_source:
            return self.cap.read()
        with self._lock:
            return self.ret, self.frame.copy() if self.frame is not None else None

    def get(self, prop_id):
        return self.cap.get(prop_id)

    def stop(self) -> None:
        self._running = False
        self.cap.release()


# ---------------------------------------------------------------------------
# Drawing helpers
# ---------------------------------------------------------------------------

def draw_tracks(frame, tracks: List[Dict], accident_track_ids: Set[int]) -> None:
    for track in tracks:
        x1, y1, x2, y2 = track["bbox"]
        color = (0, 0, 255) if track["id"] in accident_track_ids else (0, 255, 0)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        label = (
            f"ID {track['id']} {track['label']} "
            f"V:{track.get('speed', 0.0):.2f}m/s "
            f"A:{track.get('acceleration', 0.0):.2f}m/s2"
        )
        cv2.putText(frame, label, (x1, max(20, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 2)


def draw_traffic_metrics(frame, traffic_metrics: Dict) -> None:
    cv2.putText(frame, f"Vehicle Count: {traffic_metrics['vehicle_count']}",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(frame, f"Avg Speed: {traffic_metrics['avg_speed_mps']:.2f} m/s",
                (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    congestion_text = "CONGESTION: YES" if traffic_metrics["congested"] else "CONGESTION: NO"
    congestion_color = (0, 0, 255) if traffic_metrics["congested"] else (0, 255, 0)
    cv2.putText(frame, congestion_text, (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, congestion_color, 2)


def draw_alerts(frame, alerts: List[Dict]) -> None:
    for idx, alert in enumerate(alerts[:3]):
        y = 120 + (idx * 30)
        cv2.putText(frame, alert["message"], (10, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)


def draw_accident_status(frame, alerts: List[Dict]) -> None:
    accident_messages = [
        alert.get("message", "")
        for alert in alerts
        if alert.get("type") == "accident_detected"
    ]
    if not accident_messages:
        return

    cv2.rectangle(frame, (0, 0), (frame.shape[1], 55), (0, 0, 160), -1)
    banner_text = "!!! ACCIDENT DETECTED !!!"
    if any("PEDESTRIAN IMPACT" in message for message in accident_messages):
        banner_text = "!!! PEDESTRIAN ACCIDENT !!!"
    cv2.putText(
        frame,
        banner_text,
        (12, 36),
        cv2.FONT_HERSHEY_DUPLEX,
        1.0,
        (255, 255, 255),
        2,
    )


# ---------------------------------------------------------------------------
# CSV event logger
# ---------------------------------------------------------------------------

class AlertEventLogger:
    def __init__(self, output_file: str = "events.csv") -> None:
        self.output_path = Path(output_file)
        self.file = self.output_path.open("a", newline="", encoding="utf-8")
        self.writer = csv.DictWriter(
            self.file,
            fieldnames=["timestamp", "type", "track_ids", "message"],
        )
        if self.output_path.stat().st_size == 0:
            self.writer.writeheader()
            self.file.flush()

    def log(self, alerts: List[Dict]) -> None:
        if not alerts:
            return
        timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
        for alert in alerts:
            self.writer.writerow({
                "timestamp": timestamp,
                "type": alert.get("type", "unknown"),
                "track_ids": "|".join(map(str, alert.get("track_ids", []))),
                "message": alert.get("message", ""),
            })
        self.file.flush()

    def close(self) -> None:
        self.file.close()


# ---------------------------------------------------------------------------
# CLI argument parsing
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Real-Time Accident Detection and Traffic Analysis"
    )
    parser.add_argument("--source", default="0",
                        help="Camera index (e.g. 0) or video file path")
    parser.add_argument("--log-events", action="store_true",
                        help="Log detected alert events to events.csv")
    parser.add_argument("--hide-dashboard", action="store_true",
                        help="Disable right-side analytics dashboard panel")
    parser.add_argument("--record", action="store_true",
                        help="Save annotated output to output.avi")
    parser.add_argument("--heatmap", action="store_true",
                        help="Overlay risk heatmap on the video feed")
    parser.add_argument("--detect-every", type=int, default=3,
                        help="Run YOLO detection every N frames (default: 3)")
    return parser.parse_args()


def parse_source(source_value: str):
    try:
        return int(source_value)
    except ValueError:
        return source_value


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()
    source = parse_source(args.source)

    detector = YOLOVehicleDetector(
        model_path="yolov8n.pt",
        conf_threshold=0.45,
        detect_every=args.detect_every,
        include_person=True,
    )
    tracker = VehicleTracker(max_lost=14, max_distance=110.0)
    sensors = KinematicsEstimator(
        meter_per_pixel=0.05,
        smoothing_alpha=0.35,
        max_abs_acceleration=15.0,
    )
    accident_detector = AccidentDetector(
        speed_drop_threshold=6.0,
        proximity_threshold=35.0,
        collision_distance_threshold=10.0,
        collision_iou_threshold=0.12,
        min_prev_speed=2.0,
        stalled_speed_threshold=0.8,
        min_motion_speed=1.4,
        min_track_history=6,
        closing_delta_threshold=6.0,
        severe_brake_accel=-4.0,
        cooldown_seconds=3.0,
        confirmation_frames=3,       # require 3 consecutive frames → no false positives
        accident_cooldown_seconds=6.0,
        accident_confirmation_frames=2,
        incident_merge_seconds=20.0,
        incident_merge_distance=140.0,
    )
    traffic_analyzer = TrafficAnalyzer(
        low_speed_threshold=2.5,
        congestion_vehicle_count=5,
    )
    dashboard = DashboardState(history_size=150, panel_width=380)
    event_logger = AlertEventLogger("events.csv") if args.log_events else None

    vs = VideoStream(source)
    source_fps = vs.get(cv2.CAP_PROP_FPS)
    file_frame_interval = (
        (1.0 / source_fps)
        if isinstance(source, str) and source_fps and source_fps > 1.0
        else None
    )

    # Setup video writer if --record flag is set
    video_writer = None
    if args.record:
        frame_w = int(vs.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_h = int(vs.get(cv2.CAP_PROP_FRAME_HEIGHT))
        out_w = frame_w + (dashboard.panel_width if not args.hide_dashboard else 0)
        fourcc = cv2.VideoWriter_fourcc(*"XVID")
        video_writer = cv2.VideoWriter("output.avi", fourcc, 20.0, (out_w, frame_h))
        print("[Recorder] Saving annotated output to output.avi")

    prev_frame_ts = time.time()

    print("[Main] Starting — press 'q' to quit, 'h' to toggle heatmap")

    try:
        show_heatmap = args.heatmap

        while True:
            frame_loop_start = time.time()
            ok, frame = vs.read()
            if not ok or frame is None:
                break

            timestamp = time.time()
            dt = max(timestamp - prev_frame_ts, 1e-6)
            fps = 1.0 / dt
            prev_frame_ts = timestamp

            # Detection (internally skips frames based on detect_every)
            detections = detector.detect(frame)
            tracks = tracker.update(detections, timestamp)

            for track in tracks:
                sensors.update_track(track, timestamp)

            alerts = accident_detector.detect(tracks)
            traffic_metrics = traffic_analyzer.analyze(tracks)
            dashboard.update(timestamp, traffic_metrics, alerts, fps)

            if event_logger is not None:
                event_logger.log(alerts)

            accident_track_ids = {
                track_id for alert in alerts for track_id in alert["track_ids"]
            }

            # Draw annotations
            draw_tracks(frame, tracks, accident_track_ids)
            draw_traffic_metrics(frame, traffic_metrics)
            draw_accident_status(frame, alerts)
            draw_alerts(frame, alerts)

            # Optional heatmap overlay
            if show_heatmap:
                frame = accident_detector.render_heatmap(frame)

            display_frame = dashboard.render(frame) if not args.hide_dashboard else frame

            if video_writer is not None:
                video_writer.write(display_frame)

            cv2.imshow("Real-Time Accident Detection and Traffic Analysis", display_frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("h"):
                show_heatmap = not show_heatmap
                print(f"[Heatmap] {'ON' if show_heatmap else 'OFF'}")

            if file_frame_interval is not None:
                spent = time.time() - frame_loop_start
                remaining = file_frame_interval - spent
                if remaining > 0:
                    time.sleep(remaining)

    finally:
        if event_logger is not None:
            event_logger.close()
        if video_writer is not None:
            video_writer.release()
            print("[Recorder] output.avi saved.")
        vs.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()