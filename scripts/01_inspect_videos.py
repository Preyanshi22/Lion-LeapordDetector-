"""Inspect all downloaded videos in raw_videos/ and print/save metadata."""

import csv
import json
from pathlib import Path
import cv2

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v", ".ts", ".flv"}
RAW_DIR = Path(r"c:\WildLife\raw_videos")
OUT_DIR = Path(r"c:\WildLife\reports")


def inspect_videos() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if not RAW_DIR.exists():
        print(f"Directory not found: {RAW_DIR}")
        return

    files = sorted(
        p for p in RAW_DIR.rglob("*") if p.is_file() and p.suffix.lower() in VIDEO_EXTS
    )
    other_files = sorted(
        p for p in RAW_DIR.rglob("*") if p.is_file() and p.suffix.lower() not in VIDEO_EXTS
    )

    records = []
    total_duration = 0.0
    total_frames = 0

    for idx, path in enumerate(files, start=1):
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            records.append(
                {
                    "index": idx,
                    "rel_path": str(path.relative_to(RAW_DIR)),
                    "status": "FAILED_TO_OPEN",
                    "width": 0,
                    "height": 0,
                    "fps": 0.0,
                    "frame_count": 0,
                    "duration_sec": 0.0,
                    "size_mb": round(path.stat().st_size / (1024 * 1024), 2),
                }
            )
            continue

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = round(frame_count / fps, 2) if fps > 0 else 0.0
        cap.release()

        total_duration += duration
        total_frames += frame_count
        records.append(
            {
                "index": idx,
                "rel_path": str(path.relative_to(RAW_DIR)),
                "status": "OK",
                "width": width,
                "height": height,
                "fps": round(fps, 2),
                "frame_count": frame_count,
                "duration_sec": duration,
                "size_mb": round(path.stat().st_size / (1024 * 1024), 2),
            }
        )

    csv_path = OUT_DIR / "video_inventory.csv"
    if records:
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
            writer.writeheader()
            writer.writerows(records)

    json_path = OUT_DIR / "video_inventory.json"
    summary = {
        "total_videos": len(records),
        "total_duration_sec": round(total_duration, 2),
        "total_frames": total_frames,
        "other_files": [str(p.relative_to(RAW_DIR)) for p in other_files],
        "videos": records,
    }
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Found {len(records)} videos ({round(total_duration, 1)}s total, {total_frames} frames).")
    if other_files:
        print(f"Non-video files found ({len(other_files)}): {summary['other_files']}")
    for r in records:
        print(
            f"[{r['index']:02d}] {r['rel_path']} | {r['width']}x{r['height']} | "
            f"{r['fps']} fps | {r['duration_sec']}s ({r['frame_count']} frames) | {r['size_mb']} MB | {r['status']}"
        )


if __name__ == "__main__":
    inspect_videos()
