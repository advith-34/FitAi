"""Video -> CSV extraction using MediaPipe. Section 6.6"""
import csv
import sys
import cv2
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from backend.pose import PoseExtractor
from backend.normalizer import extract_joint_angles

COLUMNS = [f"lm{i}_{ax}" for i in range(33) for ax in ("x","y","z","v")] + ["frame_id","timestamp_ms","angles_json"]


def extract_video(video_path: str, out_csv: str):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"[skip] Can't open {video_path}")
        return 0

    pose = PoseExtractor()
    rows = 0
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    frame_id = 0

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(COLUMNS)
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            lms = pose.extract(frame)
            if lms is not None:
                row = []
                for lm in lms:
                    row.extend([lm["x"], lm["y"], lm["z"], lm["visibility"]])
                angles = extract_joint_angles(lms)
                row.extend([frame_id, round(frame_id * 1000 / fps, 1), ",".join(f"{a:.1f}" for a in angles)])
                writer.writerow(row)
                rows += 1
            frame_id += 1

    cap.release()
    pose.close()
    return rows


def batch_extract(input_dir: str, output_dir: str):
    in_path = Path(input_dir)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    videos = list(in_path.rglob("*.mp4")) + list(in_path.rglob("*.avi")) + list(in_path.rglob("*.mov"))
    print(f"[batch] Found {len(videos)} videos")

    for i, v in enumerate(videos, 1):
        rel = v.relative_to(in_path)
        out_csv = out_path / rel.with_suffix(".csv")
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        if out_csv.exists():
            print(f"[{i}/{len(videos)}] SKIP {rel} (already exists)")
            continue
        print(f"[{i}/{len(videos)}] {rel} ...", end=" ", flush=True)
        try:
            n = extract_video(str(v), str(out_csv))
            print(f"{n} frames")
        except Exception as e:
            print(f"ERROR: {e}")

    print(f"\n[batch] Done -> {out_path}")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python extractor.py <input_dir> <output_dir>")
        sys.exit(1)
    batch_extract(sys.argv[1], sys.argv[2])