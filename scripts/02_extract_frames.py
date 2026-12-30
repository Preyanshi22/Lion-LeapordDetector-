"""Smart sequential frame extraction with blur filtering, deduplication, and video-level splits."""

import csv
import json
from pathlib import Path
import cv2
import numpy as np

RAW_DIR = Path(r"c:\WildLife\raw_videos")
DATASET_DIR = Path(r"c:\WildLife\dataset")
REPORT_DIR = Path(r"c:\WildLife\reports")
INVENTORY_PATH = REPORT_DIR / "video_inventory.json"

# Video index -> (split, target_frame_count, expected_class_note, trim_end_sec)
VIDEO_PLAN = {
    1: ("train", 110, "mixed_leopard_lion", 0.0),
    2: ("train", 40, "leopard", 0.0),
    3: ("val", 60, "leopard", 0.0),
    4: ("train", 35, "lion", 0.0),
    5: ("train", 30, "lion", 0.0),
    6: ("train", 55, "leopard", 0.0),
    7: ("train", 50, "leopard_cctv", 0.0),
    8: ("train", 65, "leopard_plus_dog", 0.0),
    9: ("train", 40, "lion_cctv", 0.0),
    10: ("test", 20, "lion", 0.0),
    11: ("train", 35, "lion_distant", 0.0),
    12: ("val", 25, "lion", 0.0),
    13: ("val", 25, "lion", 0.0),
    14: ("train", 25, "lion", 0.0),
    15: ("test", 20, "lion", 0.0),
    16: ("test", 60, "leopard", 0.0),
    17: ("train", 25, "lion", 0.0),
    18: ("val", 20, "lion_night", 0.0),
    19: ("test", 20, "lion_night", 4.5),  # skip white news outro card at end
    20: ("train", 55, "lion_pride", 0.0),
    21: ("train", 25, "lion", 0.0),
}


def frame_signature(frame: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA)
    return small.astype(np.float32)


def laplacian_sharpness(frame: np.ndarray) -> float:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (360, 360), interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(small, cv2.CV_64F).var())


def extract_video(video_meta: dict, split: str, target_count: int, trim_end_sec: float) -> list[dict]:
    v_idx = video_meta["index"]
    rel_path = video_meta["rel_path"]
    video_path = RAW_DIR / rel_path
    out_img_dir = DATASET_DIR / "images" / split
    out_lbl_dir = DATASET_DIR / "labels" / split
    out_img_dir.mkdir(parents=True, exist_ok=True)
    out_lbl_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    max_frame = total_frames - int(trim_end_sec * fps) if trim_end_sec > 0 else total_frames

    # Sample ~3-5 candidate frames per second sequentially to avoid H.264 seek artifacts
    stride = max(1, int(round(fps / 4.0)))
    candidates = []
    f_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        if f_idx >= max_frame:
            break
        if f_idx % stride == 0:
            # Skip solid blank/fade frames
            if float(frame.std()) > 12.0:
                candidates.append(
                    {
                        "frame_idx": f_idx,
                        "sharpness": laplacian_sharpness(frame),
                        "sig": frame_signature(frame),
                        "frame": frame,
                    }
                )
        f_idx += 1
    cap.release()

    if not candidates:
        return []

    # Drop bottom 15% blurriest frames relative to this video
    sharp_vals = sorted(c["sharpness"] for c in candidates)
    thresh = sharp_vals[int(len(sharp_vals) * 0.15)] if len(sharp_vals) > 10 else 0.0
    crisp = [c for c in candidates if c["sharpness"] >= thresh]
    if len(crisp) < target_count:
        crisp = candidates

    # Perceptual deduplication pass (adaptive threshold if needed)
    unique = []
    for diff_thresh in (4.0, 2.0, 0.8, 0.0):
        unique = []
        last_sig = None
        for c in crisp:
            if last_sig is None or float(np.mean(np.abs(c["sig"] - last_sig))) >= diff_thresh:
                unique.append(c)
                last_sig = c["sig"]
        if len(unique) >= target_count:
            break

    # Uniformly select target_count frames across the unique timeline
    if len(unique) > target_count:
        chosen_indices = np.linspace(0, len(unique) - 1, target_count, dtype=int)
        selected = [unique[i] for i in chosen_indices]
    else:
        selected = unique

    saved_rows = []
    for c in selected:
        stem = f"v{v_idx:02d}_f{c['frame_idx']:06d}"
        img_path = out_img_dir / f"{stem}.jpg"
        cv2.imwrite(str(img_path), c["frame"], [cv2.IMWRITE_JPEG_QUALITY, 95])
        saved_rows.append(
            {
                "stem": stem,
                "split": split,
                "video_index": v_idx,
                "video_file": rel_path,
                "frame_idx": c["frame_idx"],
                "sharpness": round(c["sharpness"], 2),
                "image_path": str(img_path),
            }
        )
    return saved_rows


def main() -> None:
    inventory = json.loads(INVENTORY_PATH.read_text(encoding="utf-8"))
    # Clean previous images if re-running
    for split in ("train", "val", "test"):
        img_dir = DATASET_DIR / "images" / split
        if img_dir.exists():
            for old in img_dir.glob("*.jpg"):
                old.unlink()

    all_rows = []
    split_counts = {"train": 0, "val": 0, "test": 0}
    for v in inventory["videos"]:
        idx = v["index"]
        split, target, note, trim_end = VIDEO_PLAN[idx]
        rows = extract_video(v, split, target, trim_end)
        all_rows.extend(rows)
        split_counts[split] += len(rows)
        print(f"Video [{idx:02d}] ({split:5s} | {note:16s}): saved {len(rows):3d} / target {target}")

    manifest_path = REPORT_DIR / "extraction_manifest.csv"
    with open(manifest_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)

    total = sum(split_counts.values())
    print("-" * 60)
    print(f"Split counts: {split_counts} | TOTAL IMAGES: {total} (Limit: < 1000)")
    assert total < 1000, f"Dataset exceeded 1000 image limit: {total}"


if __name__ == "__main__":
    main()
