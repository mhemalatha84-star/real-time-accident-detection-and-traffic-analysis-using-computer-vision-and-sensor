import math
import time
from collections import defaultdict, deque
from typing import Dict, List, Tuple
 
import cv2
import numpy as np
 
 
class AccidentDetector:
    """
    Detects accident-related events:
      - Sudden speed drops (severe braking)
      - Proximity risks between vehicle pairs
 
    Improvements over v1:
      - Alert cooldown per vehicle pair (no spam)
      - Accident confirmation: requires N consecutive frames before firing
      - Heatmap accumulation for high-risk zone overlay
    """
 
    def __init__(
        self,
        speed_drop_threshold: float = 6.0,
        proximity_threshold: float = 35.0,
        collision_distance_threshold: float = 12.0,
        collision_iou_threshold: float = 0.08,
        min_prev_speed: float = 2.0,
        stalled_speed_threshold: float = 0.8,
        min_motion_speed: float = 1.2,
        min_track_history: int = 5,
        closing_delta_threshold: float = 8.0,
        severe_brake_accel: float = -4.0,
        cooldown_seconds: float = 3.0,
        confirmation_frames: int = 3,
        accident_cooldown_seconds: float = 6.0,
        accident_confirmation_frames: int = 2,
        incident_merge_seconds: float = 10.0,
        incident_merge_distance: float = 90.0,
    ) -> None:
        self.speed_drop_threshold = speed_drop_threshold
        self.proximity_threshold = proximity_threshold
        self.collision_distance_threshold = collision_distance_threshold
        self.collision_iou_threshold = collision_iou_threshold
        self.min_prev_speed = min_prev_speed
        self.stalled_speed_threshold = stalled_speed_threshold
        self.min_motion_speed = min_motion_speed
        self.min_track_history = min_track_history
        self.closing_delta_threshold = closing_delta_threshold
        self.severe_brake_accel = severe_brake_accel
        self.cooldown_seconds = cooldown_seconds
        self.confirmation_frames = confirmation_frames
        self.accident_cooldown_seconds = accident_cooldown_seconds
        self.accident_confirmation_frames = accident_confirmation_frames
        self.incident_merge_seconds = incident_merge_seconds
        self.incident_merge_distance = incident_merge_distance
 
        # Cooldown tracker: pair key → last alert timestamp
        self._cooldowns: Dict[Tuple, float] = {}
 
        # Confirmation counter: pair key → consecutive frame count
        self._confirmation_counts: Dict[Tuple, int] = defaultdict(int)
 
        # Heatmap: accumulates risk event locations (centers)
        self._heatmap_points: deque = deque(maxlen=500)
        self._pair_distance_history: Dict[Tuple, deque] = defaultdict(lambda: deque(maxlen=6))
        self._recent_incidents: deque = deque(maxlen=20)
 
    @staticmethod
    def _bbox_edge_distance(first_bbox, second_bbox) -> float:
        fx1, fy1, fx2, fy2 = first_bbox
        sx1, sy1, sx2, sy2 = second_bbox
        dx = max(fx1 - sx2, sx1 - fx2, 0)
        dy = max(fy1 - sy2, sy1 - fy2, 0)
        return math.hypot(dx, dy)
 
    @staticmethod
    def _bbox_center(bbox) -> Tuple[int, int]:
        x1, y1, x2, y2 = bbox
        return ((x1 + x2) // 2, (y1 + y2) // 2)

    @staticmethod
    def _bbox_iou(first_bbox, second_bbox) -> float:
        fx1, fy1, fx2, fy2 = first_bbox
        sx1, sy1, sx2, sy2 = second_bbox

        ix1 = max(fx1, sx1)
        iy1 = max(fy1, sy1)
        ix2 = min(fx2, sx2)
        iy2 = min(fy2, sy2)

        iw = max(0, ix2 - ix1)
        ih = max(0, iy2 - iy1)
        inter = iw * ih

        first_area = max(0, fx2 - fx1) * max(0, fy2 - fy1)
        second_area = max(0, sx2 - sx1) * max(0, sy2 - sy1)
        union = first_area + second_area - inter
        if union <= 0:
            return 0.0
        return inter / union

    @staticmethod
    def _is_vehicle(track: Dict) -> bool:
        return track.get("label") in {"car", "motorcycle", "bus", "truck"}

    @staticmethod
    def _is_person(track: Dict) -> bool:
        return track.get("label") == "person"

    def _recently_moving(self, track: Dict) -> bool:
        speed_history = track.get("speed_history", [])
        if not speed_history:
            return False
        window = list(speed_history)[-min(6, len(speed_history)) :]
        peak_recent_speed = max(speed for _, speed in window)
        return peak_recent_speed >= self.min_motion_speed
 
    def _is_on_cooldown(self, key: Tuple) -> bool:
        last = self._cooldowns.get(key, 0.0)
        cooldown_window = self.accident_cooldown_seconds if key[0] == "acc" else self.cooldown_seconds
        return (time.time() - last) < cooldown_window
 
    def _set_cooldown(self, key: Tuple) -> None:
        self._cooldowns[key] = time.time()

    def _is_duplicate_incident(self, center: Tuple[int, int], now_ts: float) -> bool:
        for incident_ts, incident_center in self._recent_incidents:
            if (now_ts - incident_ts) > self.incident_merge_seconds:
                continue
            if math.hypot(center[0] - incident_center[0], center[1] - incident_center[1]) <= self.incident_merge_distance:
                return True
        return False
 
    def _sudden_drop(self, track: Dict) -> bool:
        speed_history = track.get("speed_history", [])
        if len(speed_history) < 2:
            return False
        prev_speed = speed_history[-2][1]
        curr_speed = speed_history[-1][1]
        drop = prev_speed - curr_speed
        accel = track.get("acceleration", 0.0)
        return (
            prev_speed >= self.min_prev_speed
            and drop >= self.speed_drop_threshold
            and curr_speed <= (prev_speed * 0.5)
            and accel <= self.severe_brake_accel
        )
 
    def detect(self, tracks: List[Dict]) -> List[Dict]:
        alerts: List[Dict] = []
        active_pairs = set()
        active_accident_pairs = set()
        sudden_drop_ids = set()
 
        # --- Sudden speed drop alerts ---
        for track in tracks:
            if self._sudden_drop(track):
                sudden_drop_ids.add(track["id"])
                key = ("drop", track["id"])
                if not self._is_on_cooldown(key):
                    self._confirmation_counts[key] += 1
                    if self._confirmation_counts[key] >= self.confirmation_frames:
                        self._set_cooldown(key)
                        self._confirmation_counts[key] = 0
                        center = self._bbox_center(track["bbox"])
                        self._heatmap_points.append(center)
                        alerts.append(
                            {
                                "type": "sudden_speed_drop",
                                "track_ids": [track["id"]],
                                "message": f"Track {track['id']} sudden speed drop",
                                "center": center,
                            }
                        )
            else:
                self._confirmation_counts[("drop", track["id"])] = 0
 
        # --- Proximity risk alerts ---
        proximity_candidates = []
        for idx in range(len(tracks)):
            for jdx in range(idx + 1, len(tracks)):
                first = tracks[idx]
                second = tracks[jdx]

                vehicle_person_pair = (
                    (self._is_vehicle(first) and self._is_person(second))
                    or (self._is_vehicle(second) and self._is_person(first))
                )
                vehicle_vehicle_pair = self._is_vehicle(first) and self._is_vehicle(second)
                if not (vehicle_person_pair or vehicle_vehicle_pair):
                    continue

                distance = self._bbox_edge_distance(first["bbox"], second["bbox"])
 
                if distance <= self.proximity_threshold:
                    pair_key = ("prox", min(first["id"], second["id"]), max(first["id"], second["id"]))
                    active_pairs.add(pair_key)
                    self._pair_distance_history[pair_key].append(distance)
                    proximity_candidates.append((pair_key, distance, first, second))
 
        # Reset confirmation counts for pairs no longer close
        for key in list(self._confirmation_counts.keys()):
            if key[0] == "prox" and key not in active_pairs:
                self._confirmation_counts[key] = 0
 
        proximity_candidates.sort(key=lambda item: item[1])
 
        for pair_key, distance, first, second in proximity_candidates[:3]:
            if self._is_on_cooldown(pair_key):
                continue
 
            self._confirmation_counts[pair_key] += 1
            if self._confirmation_counts[pair_key] >= self.confirmation_frames:
                self._set_cooldown(pair_key)
                self._confirmation_counts[pair_key] = 0
 
                cx = (self._bbox_center(first["bbox"])[0] + self._bbox_center(second["bbox"])[0]) // 2
                cy = (self._bbox_center(first["bbox"])[1] + self._bbox_center(second["bbox"])[1]) // 2
                self._heatmap_points.append((cx, cy))
 
                alerts.append(
                    {
                        "type": "proximity_risk",
                        "track_ids": [first["id"], second["id"]],
                        "message": f"Proximity risk: {first['id']} & {second['id']} ({distance:.0f}px)",
                        "distance": distance,
                        "center": (cx, cy),
                    }
                )

            has_enough_history = (
                len(first.get("history", [])) >= self.min_track_history
                and len(second.get("history", [])) >= self.min_track_history
            )
            hard_brake = (
                first["id"] in sudden_drop_ids
                or second["id"] in sudden_drop_ids
                or first.get("acceleration", 0.0) <= (self.severe_brake_accel * 1.5)
                or second.get("acceleration", 0.0) <= (self.severe_brake_accel * 1.5)
            )
            both_recently_moving = self._recently_moving(first) and self._recently_moving(second)
            close_contact = distance <= self.collision_distance_threshold
            overlap_iou = self._bbox_iou(first["bbox"], second["bbox"])
            overlap_contact = overlap_iou >= self.collision_iou_threshold
            strong_overlap = overlap_iou >= max(self.collision_iou_threshold * 1.8, 0.22)
            distance_history = self._pair_distance_history.get(pair_key, [])
            closing_evidence = False
            if len(distance_history) >= 3:
                closing_evidence = (distance_history[0] - distance_history[-1]) >= self.closing_delta_threshold
            stalled_pair = (
                first.get("speed", 0.0) <= self.stalled_speed_threshold
                and second.get("speed", 0.0) <= self.stalled_speed_threshold
            )
            impact_brake_evidence = hard_brake or (stalled_pair and (first["id"] in sudden_drop_ids or second["id"] in sudden_drop_ids))
            sudden_drop_pair = first["id"] in sudden_drop_ids or second["id"] in sudden_drop_ids
            contact_evidence = close_contact or overlap_contact

            accident_candidate = (
                has_enough_history
                and contact_evidence
                and both_recently_moving
                and (
                    (impact_brake_evidence and closing_evidence)
                    or (impact_brake_evidence and strong_overlap)
                    or (sudden_drop_pair and close_contact and overlap_contact)
                )
            )

            if accident_candidate:
                acc_key = ("acc", pair_key[1], pair_key[2])
                active_accident_pairs.add(acc_key)

                if not self._is_on_cooldown(acc_key):
                    self._confirmation_counts[acc_key] += 1

                    if self._confirmation_counts[acc_key] >= self.accident_confirmation_frames:
                        self._set_cooldown(acc_key)
                        self._confirmation_counts[acc_key] = 0

                        cx = (self._bbox_center(first["bbox"])[0] + self._bbox_center(second["bbox"])[0]) // 2
                        cy = (self._bbox_center(first["bbox"])[1] + self._bbox_center(second["bbox"])[1]) // 2
                        incident_center = (cx, cy)
                        now_ts = time.time()
                        if not self._is_duplicate_incident(incident_center, now_ts):
                            self._recent_incidents.append((now_ts, incident_center))
                            self._heatmap_points.append(incident_center)
                            alerts.append(
                                {
                                    "type": "accident_detected",
                                    "track_ids": [first["id"], second["id"]],
                                    "message": (
                                        f"PEDESTRIAN IMPACT: {first['id']} & {second['id']}"
                                        if vehicle_person_pair
                                        else f"ACCIDENT DETECTED: {first['id']} & {second['id']}"
                                    ),
                                    "distance": distance,
                                    "iou": overlap_iou,
                                    "center": incident_center,
                                }
                            )
        for key in list(self._confirmation_counts.keys()):
            if key[0] == "acc" and key not in active_accident_pairs:
                self._confirmation_counts[key] = 0

        for key in list(self._pair_distance_history.keys()):
            if key not in active_pairs:
                self._pair_distance_history.pop(key, None)
 
        return alerts
 
    def render_heatmap(self, frame: np.ndarray, alpha: float = 0.4) -> np.ndarray:
        """
        Overlay a heatmap of accumulated risk event locations onto the frame.
        Call this in the main loop after draw_tracks().
        """
        if not self._heatmap_points:
            return frame
 
        h, w = frame.shape[:2]
        heatmap = np.zeros((h, w), dtype=np.float32)
 
        for cx, cy in self._heatmap_points:
            if 0 <= cx < w and 0 <= cy < h:
                cv2.circle(heatmap, (cx, cy), 40, 1.0, -1)
 
        # Normalize and apply colormap
        cv2.normalize(heatmap, heatmap, 0, 255, cv2.NORM_MINMAX)
        heatmap_uint8 = heatmap.astype(np.uint8)
        heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
 
        # Blend only where there is heat
        mask = heatmap_uint8 > 10
        output = frame.copy()
        output[mask] = cv2.addWeighted(frame, 1 - alpha, heatmap_color, alpha, 0)[mask]
        return output
 
 
class TrafficAnalyzer:
    """
    Computes traffic-level metrics: vehicle count, average speed, congestion.
    Congestion uses density-aware logic instead of a fixed vehicle count threshold.
    """
 
    def __init__(
        self,
        low_speed_threshold: float = 2.5,
        congestion_vehicle_count: int = 5,
        roi_area_px: float = 0.0,
    ) -> None:
        self.low_speed_threshold = low_speed_threshold
        self.congestion_vehicle_count = congestion_vehicle_count
        self.roi_area_px = roi_area_px  # set this if using ROI for density calc
 
    def analyze(self, tracks: List[Dict]) -> Dict:
        vehicle_tracks = [
            track
            for track in tracks
            if track.get("label") in {"car", "motorcycle", "bus", "truck"}
        ]
        vehicle_count = len(vehicle_tracks)
        avg_speed = (
            sum(track.get("speed", 0.0) for track in vehicle_tracks) / vehicle_count
            if vehicle_count > 0
            else 0.0
        )
 
        # Density-aware congestion: vehicles per 100k px² if ROI set
        if self.roi_area_px > 0:
            density = (vehicle_count / self.roi_area_px) * 100_000
            congested = density > 2.0 and avg_speed <= self.low_speed_threshold
        else:
            congested = (
                vehicle_count >= self.congestion_vehicle_count
                and avg_speed <= self.low_speed_threshold
            )
 
        return {
            "vehicle_count": vehicle_count,
            "avg_speed_mps": avg_speed,
            "congested": congested,
        }