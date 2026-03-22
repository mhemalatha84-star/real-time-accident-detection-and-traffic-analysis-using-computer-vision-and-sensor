from collections import deque
from typing import Deque, Dict, List, Tuple

import numpy as np


class VehicleTracker:
    def __init__(self, max_lost: int = 12, max_distance: float = 90.0) -> None:
        self.max_lost = max_lost
        self.max_distance = max_distance
        self.next_track_id = 1
        self.tracks: Dict[int, Dict] = {}

    @staticmethod
    def _center(bbox: Tuple[int, int, int, int]) -> Tuple[float, float]:
        x1, y1, x2, y2 = bbox
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

    def _new_track(self, detection: Dict, timestamp: float) -> None:
        center = self._center(detection["bbox"])
        self.tracks[self.next_track_id] = {
            "id": self.next_track_id,
            "bbox": detection["bbox"],
            "center": center,
            "label": detection["label"],
            "conf": detection["conf"],
            "lost": 0,
            "last_seen": timestamp,
            "history": deque([(timestamp, center)], maxlen=30),
            "speed_history": deque(maxlen=30),
            "speed": 0.0,
            "acceleration": 0.0,
        }
        self.next_track_id += 1

    def update(self, detections: List[Dict], timestamp: float) -> List[Dict]:
        if not self.tracks:
            for detection in detections:
                self._new_track(detection, timestamp)
            return list(self.tracks.values())

        track_ids = list(self.tracks.keys())
        track_centers = np.array([self.tracks[track_id]["center"] for track_id in track_ids], dtype=float)
        det_centers = np.array([self._center(detection["bbox"]) for detection in detections], dtype=float)

        assigned_tracks = set()
        assigned_dets = set()

        if len(detections) > 0 and len(track_ids) > 0:
            distances = np.linalg.norm(track_centers[:, None, :] - det_centers[None, :, :], axis=2)
            candidates = np.dstack(np.unravel_index(np.argsort(distances, axis=None), distances.shape))[0]

            for t_idx, d_idx in candidates:
                if t_idx in assigned_tracks or d_idx in assigned_dets:
                    continue

                if distances[t_idx, d_idx] > self.max_distance:
                    continue

                track_id = track_ids[t_idx]
                detection = detections[d_idx]
                center = det_centers[d_idx]

                track = self.tracks[track_id]
                track["bbox"] = detection["bbox"]
                track["center"] = (float(center[0]), float(center[1]))
                track["label"] = detection["label"]
                track["conf"] = detection["conf"]
                track["lost"] = 0
                track["last_seen"] = timestamp
                track["history"].append((timestamp, track["center"]))

                assigned_tracks.add(t_idx)
                assigned_dets.add(d_idx)

        for t_idx, track_id in enumerate(track_ids):
            if t_idx not in assigned_tracks:
                self.tracks[track_id]["lost"] += 1

        stale_track_ids = [track_id for track_id, track in self.tracks.items() if track["lost"] > self.max_lost]
        for track_id in stale_track_ids:
            del self.tracks[track_id]

        for d_idx, detection in enumerate(detections):
            if d_idx not in assigned_dets:
                self._new_track(detection, timestamp)

        return list(self.tracks.values())
