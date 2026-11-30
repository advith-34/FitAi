"""Real-time WebSocket pipeline. §5.3.2 - §5.3.6"""
import base64
import json
import cv2
import numpy as np
from fastapi import WebSocket, WebSocketDisconnect

from backend.pose import PoseExtractor
from backend.normalizer import extract_joint_angles
from backend.windowing import TemporalBuffer
from backend.counter import HysteresisFSM
from backend.inference import InferenceEngine
from backend.config import settings


class WorkoutSession:
    """Per-connection state."""

    def __init__(self, exercise: str = "squat"):
        self.exercise = exercise
        self.pose = PoseExtractor()
        self.buffer = TemporalBuffer(settings.WINDOW_SIZE, settings.NUM_ANGLES)
        self.fsm = HysteresisFSM(up_thresh=160, down_thresh=90)
        self.engine = InferenceEngine(
            exercise_path="backend/models/exercise_classifier.pt",
            form_path="backend/models/form_assessor.pt",
            device="cpu",
        )
        self.frame_count = 0

    def close(self):
        self.pose.close()


def _decode_frame(data_url: str) -> np.ndarray:
    """base64 data URL → BGR frame."""
    if "," in data_url:
        data_url = data_url.split(",", 1)[1]
    raw = base64.b64decode(data_url)
    arr = np.frombuffer(raw, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


async def workout_websocket(ws: WebSocket):
    await ws.accept()
    session = WorkoutSession()
    try:
        while True:
            msg = await ws.receive_text()
            payload = json.loads(msg)

            if payload.get("type") == "start":
                session = WorkoutSession(exercise=payload.get("exercise", "squat"))
                await ws.send_json({"type": "ready", "exercise": session.exercise})
                continue

            if payload.get("type") != "frame":
                continue

            frame = _decode_frame(payload["data"])
            if frame is None:
                await ws.send_json({"type": "error", "message": "bad frame"})
                continue

            session.frame_count += 1
            landmarks = session.pose.extract(frame)
            if landmarks is None:
                await ws.send_json({"type": "no_person", "frame": session.frame_count})
                continue

            angles = extract_joint_angles(landmarks)
            session.buffer.push(angles)

            knee_angle = float(angles[2])
            reps = session.fsm.update(knee_angle)
            rom = session.fsm.range_of_motion

            result = {
                "type": "frame_result",
                "frame": session.frame_count,
                "reps": reps,
                "rom": round(rom, 1),
                "knee_angle": round(knee_angle, 1),
                "state": session.fsm.state.value,
                "ready": session.buffer.is_ready(),
            }

            if session.buffer.is_ready():
                window = session.buffer.get_window()
                preds = session.engine.predict(window)
                result.update(preds)

            await ws.send_json(result)

    except WebSocketDisconnect:
        print("[ws] client disconnected")
    finally:
        session.close()
