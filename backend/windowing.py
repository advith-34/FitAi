"""30-frame temporal FIFO buffer. §5.1.4 Temporal Sequence Windowing"""
import numpy as np
from collections import deque
from typing import Optional


class TemporalBuffer:
    """Rolling buffer of N frames, each frame = 8 joint angles."""

    def __init__(self, window_size: int = 30, num_angles: int = 8):
        self.window_size = window_size
        self.num_angles = num_angles
        self._buf: deque = deque(maxlen=window_size)

    def push(self, angles: np.ndarray) -> None:
        """Add one frame of 8 angles."""
        if angles.shape != (self.num_angles,):
            raise ValueError(f"Expected shape ({self.num_angles},), got {angles.shape}")
        self._buf.append(angles.astype(np.float32))

    def is_ready(self) -> bool:
        """True when buffer has >= window_size frames."""
        return len(self._buf) == self.window_size

    def get_window(self) -> Optional[np.ndarray]:
        """Returns (window_size, num_angles) or None if not full."""
        if not self.is_ready():
            return None
        return np.stack(self._buf, axis=0)

    def reset(self):
        self._buf.clear()

    def __len__(self):
        return len(self._buf)
