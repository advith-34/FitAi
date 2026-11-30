"""Standalone webcam demo — proves the full pipeline works.
Run: python webcam_demo.py
Press Q to quit.
"""
import cv2
import numpy as np
from backend.pose import PoseExtractor
from backend.normalizer import extract_joint_angles
from backend.counter import HysteresisFSM

def draw_skeleton(frame, landmarks):
    """Draw simple skeleton lines on the frame."""
    connections = [
        (11,12),(11,13),(13,15),(12,14),(14,16),        # arms
        (11,23),(12,24),(23,24),                         # torso
        (23,25),(25,27),(24,26),(26,28),                 # legs
    ]
    h, w = frame.shape[:2]
    for a, b in connections:
        if landmarks[a]["visibility"] > 0.5 and landmarks[b]["visibility"] > 0.5:
            pt1 = (int(landmarks[a]["x"] * w), int(landmarks[a]["y"] * h))
            pt2 = (int(landmarks[b]["x"] * w), int(landmarks[b]["y"] * h))
            cv2.line(frame, pt1, pt2, (0, 255, 0), 2)
    for lm in landmarks:
        if lm["visibility"] > 0.5:
            pt = (int(lm["x"] * w), int(lm["y"] * h))
            cv2.circle(frame, pt, 3, (0, 0, 255), -1)
    return frame

def main():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    pose = PoseExtractor()
    fsm = HysteresisFSM(up_thresh=160, down_thresh=90)

    print("[demo] Camera started. Show your body. Press Q to quit.")
    print("[demo] Try squatting — watch reps increment.")

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        landmarks = pose.extract(frame)

        if landmarks is not None:
            angles = extract_joint_angles(landmarks)
            knee = float(angles[2])
            reps = fsm.update(knee)
            rom = fsm.range_of_motion

            frame = draw_skeleton(frame, landmarks)

            cv2.putText(frame, f"Reps: {reps}", (10, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
            cv2.putText(frame, f"Knee: {knee:.0f} deg  State: {fsm.state.value}",
                        (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            cv2.putText(frame, f"ROM: {rom:.0f} deg", (10, 110),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        else:
            cv2.putText(frame, "No person detected", (10, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)

        cv2.imshow("FitAI Demo - Press Q to quit", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    pose.close()
    print(f"[demo] Done. Total reps: {fsm.reps}, ROM: {fsm.range_of_motion:.0f} deg")

if __name__ == "__main__":
    main()
