"""33 MediaPipe landmarks → 8 height-invariant joint angles.
Report reference: §5.1.2 Spatial Extraction and §5.1.3 Mathematical Normalization
"""
import numpy as np
from typing import Dict, List, Tuple

# BlazePose 33-point landmark indices (only the ones we use)
NOSE = 0
L_SHOULDER, R_SHOULDER = 11, 12
L_ELBOW, R_ELBOW = 13, 14
L_WRIST, R_WRIST = 15, 16
L_HIP, R_HIP = 23, 24
L_KNEE, R_KNEE = 25, 26
L_ANKLE, R_ANKLE = 27, 28

# The 8 joint-angle triplets: (A, B, C) → angle at vertex B
JOINT_TRIPLETS: List[Tuple[int, int, int]] = [
    (L_SHOULDER, L_ELBOW, L_WRIST),     # 0: left elbow
    (R_SHOULDER, R_ELBOW, R_WRIST),     # 1: right elbow
    (L_HIP, L_KNEE, L_ANKLE),           # 2: left knee
    (R_HIP, R_KNEE, R_ANKLE),           # 3: right knee
    (L_SHOULDER, L_HIP, L_KNEE),        # 4: left hip
    (R_SHOULDER, R_HIP, R_KNEE),        # 5: right hip
    (L_HIP, L_SHOULDER, R_HIP),         # 6: torso lean
    (L_SHOULDER, L_ELBOW, R_SHOULDER),  # 7: shoulder abduction
]


def _angle_between(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Angle at point b in triangle (a, b, c). Returns degrees 0–180."""
    ba = a - b
    bc = c - b
    denom = np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-8
    cos_theta = np.clip(np.dot(ba, bc) / denom, -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_theta)))


def extract_joint_angles(landmarks: List[Dict]) -> np.ndarray:
    """Convert 33 landmarks (list of {x,y,z,visibility}) to 8 joint angles.
    
    Args:
        landmarks: 33 dicts, each with 'x','y','z','visibility'
    Returns:
        np.ndarray of shape (8,), values in degrees [0, 180]
    """
    pts = np.array([[l["x"], l["y"], l["z"]] for l in landmarks], dtype=np.float32)
    angles = np.zeros(8, dtype=np.float32)
    for i, (a, b, c) in enumerate(JOINT_TRIPLETS):
        angles[i] = _angle_between(pts[a], pts[b], pts[c])
    return angles


def normalize_angle_vector(angles: np.ndarray) -> np.ndarray:
    """Optional: z-score style scaling to [-1, 1]. Uses fixed reference stats.
    
    Values are already in degrees; the model can consume them raw,
    but this keeps them numerically stable across subjects.
    """
    return (angles / 180.0) * 2.0 - 1.0