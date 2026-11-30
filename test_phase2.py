"""Test pose + windowing + models."""
import numpy as np
import torch
from backend.windowing import TemporalBuffer
from ml_training.models import ExerciseCNNBiLSTM, FormCNNGRU


def test_windowing():
    print("=" * 50)
    print("TEST 1: TemporalBuffer — 30-frame FIFO")
    print("=" * 50)
    buf = TemporalBuffer(window_size=30, num_angles=8)
    assert not buf.is_ready()
    for i in range(30):
        fake = np.random.rand(8).astype(np.float32) * 180
        buf.push(fake)
    assert buf.is_ready()
    w = buf.get_window()
    print(f"  Window shape = {w.shape} (expected (30, 8))")
    assert w.shape == (30, 8)
    buf.push(np.ones(8, dtype=np.float32))
    assert len(buf) == 30  # still 30 (FIFO dropped oldest)
    print(f"  After 31 pushes, len = {len(buf)} (FIFO works)")
    print("PASS\n")


def test_models():
    print("=" * 50)
    print("TEST 2: PyTorch models forward pass")
    print("=" * 50)
    x = torch.randn(4, 30, 8)  # batch=4, 30 frames, 8 angles
    ex = ExerciseCNNBiLSTM()
    fm = FormCNNGRU()
    out_ex = ex(x)
    out_fm = fm(x)
    print(f"  Exercise output shape = {tuple(out_ex.shape)} (expected (4, 7))")
    print(f"  Form output shape     = {tuple(out_fm.shape)} (expected (4, 2))")
    assert out_ex.shape == (4, 7)
    assert out_fm.shape == (4, 2)
    print(f"  Exercise params = {sum(p.numel() for p in ex.parameters()):,}")
    print(f"  Form params     = {sum(p.numel() for p in fm.parameters()):,}")
    print("PASS\n")


def test_pose_init():
    print("=" * 50)
    print("TEST 3: PoseExtractor — MediaPipe loads")
    print("=" * 50)
    from backend.pose import PoseExtractor
    with PoseExtractor() as ext:
        print("  ✅ MediaPipe Pose initialized")
        # Test with blank image (no person → None)
        blank = np.zeros((480, 640, 3), dtype=np.uint8)
        result = ext.extract(blank)
        print(f"  Blank image → {result} (expected None — no person)")
        assert result is None
    print("PASS\n")


if __name__ == "__main__":
    test_windowing()
    test_models()
    test_pose_init()
    print("🎉 ALL TESTS PASSED")
