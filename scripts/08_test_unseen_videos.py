"""Test submission/predict_live.py on all 4 held-out unseen videos and extract preview frames."""

import json
import subprocess
import sys
from pathlib import Path
import cv2

RAW_DIR = Path(r"c:\WildLife\raw_videos")
OUT_DIR = Path(r"c:\WildLife\test_outputs")
SCRIPT = Path(r"c:\WildLife\submission\predict_live.py")
WEIGHTS = Path(r"c:\WildLife\submission\models\best.pt")
INV = json.loads(Path(r"c:\WildLife\reports\video_inventory.json").read_text(encoding="utf-8"))

UNSEEN = [10, 15, 16, 19]


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    by_idx = {v["index"]: v["rel_path"] for v in INV["videos"]}

    for idx in UNSEEN:
        src = RAW_DIR / by_idx[idx]
        dst = OUT_DIR / f"tested_v{idx:02d}.mp4"
        print(f"\n--- Testing unseen video v{idx:02d}: {src.name} ---", flush=True)
        proc = subprocess.run(
            [
                sys.executable,
                str(SCRIPT),
                "--weights",
                str(WEIGHTS),
                "--source",
                str(src),
                "--save",
                str(dst),
                "--conf",
                "0.25",
                "--device",
                "0",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        print(proc.stdout.strip(), flush=True)

        # Save a preview snapshot from 35% into the predicted video
        cap = cv2.VideoCapture(str(dst))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(total * 0.35)))
        ok, frame = cap.read()
        cap.release()
        if ok and frame is not None:
            cv2.imwrite(str(OUT_DIR / f"preview_v{idx:02d}.jpg"), frame)


if __name__ == "__main__":
    main()
