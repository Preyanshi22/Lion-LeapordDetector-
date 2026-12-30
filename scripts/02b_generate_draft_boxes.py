"""Generate unverified draft bounding-box proposals into dataset/draft_labels/."""

import os
from pathlib import Path

os.environ.setdefault("YOLO_CONFIG_DIR", r"c:\WildLife\.ultralytics")

from ultralytics import YOLO, YOLOWorld

DATASET_DIR = Path(r"c:\WildLife\dataset")
WEIGHTS_DIR = Path(r"c:\WildLife\weights")
LEOPARD_VIDEOS = {"v02", "v03", "v06", "v07", "v08", "v16"}


def default_cls_for_stem(stem: str) -> int:
    vid = stem.split("_")[0]
    return 1 if vid in LEOPARD_VIDEOS else 0


def main() -> None:
    world = YOLOWorld(str(WEIGHTS_DIR / "yolov8s-worldv2.pt"))
    world.set_classes(["lion", "lioness", "leopard", "big cat"])
    coco = YOLO(str(WEIGHTS_DIR / "yolo11s.pt"))

    total_imgs = 0
    total_boxes = 0
    empty_drafts = 0

    for split in ("train", "val", "test"):
        img_dir = DATASET_DIR / "images" / split
        draft_dir = DATASET_DIR / "draft_labels" / split
        draft_dir.mkdir(parents=True, exist_ok=True)

        world_res = world.predict(
            source=str(img_dir),
            imgsz=960,
            batch=8,
            conf=0.08,
            iou=0.45,
            device=0,
            stream=True,
            verbose=False,
        )

        need_fallback = []
        for res in world_res:
            img_path = Path(res.path)
            total_imgs += 1
            lines = []
            if res.boxes is not None and len(res.boxes) > 0:
                xywhn = res.boxes.xywhn.cpu().tolist()
                clss = res.boxes.cls.cpu().tolist()
                vid = img_path.stem.split("_")[0]
                for cls_f, (cx, cy, w, h) in zip(clss, xywhn):
                    c = int(cls_f)
                    # 0: lion, 1: lioness -> Lion(0); 2: leopard -> Leopard(1); 3: big cat -> video hint
                    mapped = 0 if c in (0, 1) else (1 if c == 2 else default_cls_for_stem(img_path.stem))
                    # Keep video-consistent hint for pure single-species videos
                    if vid != "v01":
                        mapped = default_cls_for_stem(img_path.stem)
                    lines.append(f"{mapped} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
            if lines:
                total_boxes += len(lines)
                (draft_dir / f"{img_path.stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
            else:
                need_fallback.append(img_path)

        if need_fallback:
            for i in range(0, len(need_fallback), 16):
                chunk = need_fallback[i : i + 16]
                coco_res = coco.predict(
                    source=[str(p) for p in chunk],
                    imgsz=960,
                    conf=0.12,
                    iou=0.45,
                    classes=[15, 16, 21],
                    device=0,
                    verbose=False,
                )
                for img_path, res in zip(chunk, coco_res):
                    lines = []
                    if res.boxes is not None and len(res.boxes) > 0:
                        mapped = default_cls_for_stem(img_path.stem)
                        for cx, cy, w, h in res.boxes.xywhn.cpu().tolist():
                            lines.append(f"{mapped} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
                    if lines:
                        total_boxes += len(lines)
                    else:
                        empty_drafts += 1
                    (draft_dir / f"{img_path.stem}.txt").write_text(
                        "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8"
                    )

        print(f"Drafted {split} complete.")

    print(f"Done! {total_imgs} images drafted, {total_boxes} draft boxes ({empty_drafts} empty).")


if __name__ == "__main__":
    main()
