"""Generate a visual contact sheet (4 frames per video) to inspect video contents."""

import json
from pathlib import Path
import cv2
import numpy as np

INVENTORY_PATH = Path(r"c:\WildLife\reports\video_inventory.json")
RAW_DIR = Path(r"c:\WildLife\raw_videos")
OUT_DIR = Path(r"c:\WildLife\reports\video_previews")


def make_contact_sheets() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data = json.loads(INVENTORY_PATH.read_text(encoding="utf-8"))
    videos = data["videos"]

    thumb_w, thumb_h = 320, 180
    header_h = 32
    cols = 4
    rows_per_sheet = 7

    for sheet_idx in range(0, len(videos), rows_per_sheet):
        chunk = videos[sheet_idx : sheet_idx + rows_per_sheet]
        canvas_h = len(chunk) * (thumb_h + header_h)
        canvas_w = cols * thumb_w
        canvas = np.full((canvas_h, canvas_w, 3), 24, dtype=np.uint8)

        for r_i, v in enumerate(chunk):
            y0 = r_i * (thumb_h + header_h)
            label = (
                f"[{v['index']:02d}] {v['rel_path'][:62]} | "
                f"{v['width']}x{v['height']} | {v['duration_sec']}s"
            )
            cv2.putText(
                canvas,
                label,
                (8, y0 + 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (230, 230, 230),
                1,
                cv2.LINE_AA,
            )

            cap = cv2.VideoCapture(str(RAW_DIR / v["rel_path"]))
            total = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
            for c_i, frac in enumerate([0.15, 0.40, 0.65, 0.85]):
                frame_idx = min(total - 1, max(0, int(total * frac)))
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                ok, frame = cap.read()
                if ok and frame is not None:
                    resized = cv2.resize(frame, (thumb_w, thumb_h))
                else:
                    resized = np.zeros((thumb_h, thumb_w, 3), dtype=np.uint8)
                x0 = c_i * thumb_w
                canvas[y0 + header_h : y0 + header_h + thumb_h, x0 : x0 + thumb_w] = resized
            cap.release()

        out_file = OUT_DIR / f"contact_sheet_{sheet_idx // rows_per_sheet + 1}.jpg"
        cv2.imwrite(str(out_file), canvas, [cv2.IMWRITE_JPEG_QUALITY, 88])
        print(f"Saved {out_file}")


if __name__ == "__main__":
    make_contact_sheets()
