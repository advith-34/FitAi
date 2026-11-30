"""Quick test — verify counter + normalizer work."""
import numpy as np
from backend.counter import HysteresisFSM
from backend.normalizer import extract_joint_angles


def test_fsm_squat():
    print("=" * 50)
    print("TEST 1: HysteresisFSM — 2 squats")
    print("=" * 50)
    fsm = HysteresisFSM(up_thresh=160, down_thresh=90)
    angles = [175, 160, 130, 100, 85, 95, 130, 160, 175, 170, 150, 110, 80, 90, 140, 170]
    for a in angles:
        reps = fsm.update(a)
        print(f"  angle={a:5.1f}  state={fsm.state.value:5s}  reps={reps}")
    assert fsm.reps == 2, f"Expected 2 reps, got {fsm.reps}"
    print(f"PASS - {fsm.reps} reps, ROM={fsm.range_of_motion:.1f} deg\n")


def test_fsm_jitter():
    print("=" * 50)
    print("TEST 2: HysteresisFSM — jitter must NOT count")
    print("=" * 50)
    fsm = HysteresisFSM(up_thresh=160, down_thresh=90)
    for a in [165, 158, 162, 157, 163, 159, 161]:
        fsm.update(a)
    assert fsm.reps == 0, f"Jitter created false reps: {fsm.reps}"
    print(f"PASS - jitter ignored, reps={fsm.reps}\n")


def test_angles():
    print("=" * 50)
    print("TEST 3: extract_joint_angles — straight left arm = 180 deg")
    print("=" * 50)
    lms = [{"x": 0.0, "y": 0.0, "z": 0.0, "visibility": 1.0} for _ in range(33)]
    lms[11] = {"x": 0.0, "y": 0.0, "z": 0.0, "visibility": 1.0}
    lms[13] = {"x": 0.0, "y": 1.0, "z": 0.0, "visibility": 1.0}
    lms[15] = {"x": 0.0, "y": 2.0, "z": 0.0, "visibility": 1.0}
    angles = extract_joint_angles(lms)
    print(f"  Left elbow angle = {angles[0]:.1f} deg (expected ~180)")
    assert abs(angles[0] - 180.0) < 1.0, f"Expected 180, got {angles[0]}"
    print(f"  Shape = {angles.shape}, all angles = {angles.round(1).tolist()}")
    print("PASS\n")


if __name__ == "__main__":
    test_fsm_squat()
    test_fsm_jitter()
    test_angles()
    print("ALL TESTS PASSED")
