"""MediaPipe Pose → 33 landmarks. §5.1.2 Spatial Extraction"""
import cv2
import mediapipe as mp
from typing import Optional, List, Dict


class PoseExtractor:
    """Wraps MediaPipe BlazePose for per-frame landmark extraction."""

    def __init__(self, model_complexity: int = 1, min_detection_confidence: float = 0.5):
        self._mp_pose = mp.solutions.pose
        self._pose = self._mp_pose.Pose(
            static_image_mode=False,
            model_complexity=model_complexity,
            smooth_landmarks=True,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=0.5,
        )

    def extract(self, frame_bgr) -> Optional[List[Dict]]:
        """Input: BGR frame (numpy array). Output: 33 landmarks or None."""
        if frame_bgr is None:
            return None
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        results = self._pose.process(rgb)
        if not results.pose_landmarks:
            return None
        return [
            {"x": lm.x, "y": lm.y, "z": lm.z, "visibility": lm.visibility}
            for lm in results.pose_landmarks.landmark
        ]

    def close(self):
        self._pose.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
