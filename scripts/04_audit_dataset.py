"""Validate YOLO labels, check <1000 image rule, summarize class balance, and render sample previews."""

import json
from pathlib import Path
import cv2
import numpy as np

DATASET_DIR = Path(r"c:\WildLife\dataset")
REPORT_DIR = Path(r"c:\WildLife\reports")
PREVIEW_DIR = REPORT_DIR / "label_previews"
CLASSES = {0: ("Lion", (0, 165, 255)), 1: ("Leopard", (255, 200, 0))}


def audit() -> None:
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    total_images = 0
    errors = []
    stats = {}

    for split in ("train", "val", "test"):
        img_dir = DATASET_DIR / "images" / split
        lbl_dir = DATASET_DIR / "labels" / split
        imgs = sorted(img_dir.glob("*.jpg"))
        total_images += len(imgs)

        unreviewed = 0
        empty_bg = 0
        cls_boxes = {0: 0, 1: 0}
        cls_imgs = {0: 0, 1: 0}
        annotated_samples = []

        for img_path in imgs:
            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            if not lbl_path.exists():
                unreviewed += 1
                continue
            lines = [ln.strip() for ln in lbl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if not lines:
                empty_bg += 1
                continue

            seen_cls = set()
            boxes = []
            for ln in lines:
                parts = ln.split()
                if len(parts) != 5:
                    errors.append(f"Bad format in {lbl_path}: {ln}")
                    continue
                cls = int(parts[0])
                cx, cy, w, h = map(float, parts[1:])
                if cls not in CLASSES:
                    errors.append(f"Invalid class {cls} in {lbl_path}")
                    continue
                if not (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0 and 0.0 < w <= 1.0 and 0.0 < h <= 1.0):
                    errors.append(f"Out-of-bounds box in {lbl_path}: {ln}")
                if w < 0.008 or h < 0.008:
                    errors.append(f"Tiny box warning in {lbl_path}: {ln}")
                cls_boxes[cls] += 1
                seen_cls.add(cls)
                boxes.append((cls, cx, cy, w, h))

            for c in seen_cls:
                cls_imgs[c] += 1
            if boxes and len(annotated_samples) < 16:
                annotated_samples.append((img_path, boxes))

        stats[split] = {
            "images": len(imgs),
            "unreviewed": unreviewed,
            "empty_bg": empty_bg,
            "lion_boxes": cls_boxes[0],
            "leopard_boxes": cls_boxes[1],
            "lion_images": cls_imgs[0],
            "leopard_images": cls_imgs[1],
        }

        if annotated_samples:
            tiles = []
            for img_path, boxes in annotated_samples:
                img = cv2.imread(str(img_path))
                if img is None:
                    continue
                h_img, w_img = img.shape[:2]
                for cls, cx, cy, bw, bh in boxes:
                    x1 = int((cx - bw / 2) * w_img)
                    y1 = int((cy - bh / 2) * h_img)
                    x2 = int((cx + bw / 2) * w_img)
                    y2 = int((cy + bh / 2) * h_img)
                    name, color = CLASSES[cls]
                    cv2.rectangle(img, (x1, y1), (x2, y2), color, 3)
                    cv2.putText(img, name, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                tile = cv2.resize(img, (320, 320))
                cv2.putText(tile, img_path.stem, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                tiles.append(tile)
            while len(tiles) % 4 != 0:
                tiles.append(np.zeros((320, 320, 3), dtype=np.uint8))
            rows = [np.hstack(tiles[i : i + 4]) for i in range(0, len(tiles), 4)]
            cv2.imwrite(str(PREVIEW_DIR / f"{split}_sample_labels.jpg"), np.vstack(rows))

    summary = {"total_images": total_images, "under_1000_limit": total_images < 1000, "splits": stats, "error_count": len(errors), "errors": errors[:50]}
    (REPORT_DIR / "dataset_audit.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    audit()
