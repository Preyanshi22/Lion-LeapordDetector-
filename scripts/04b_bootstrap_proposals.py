"""Train a quick bootstrap model on currently-labeled non-empty train images
to propose boxes for frames that were accidentally saved as empty (0 boxes).
Does NOT modify dataset/labels/; writes proposals only to dataset/draft_labels/.
"""

import os
import shutil
from pathlib import Path

os.environ.setdefault("YOLO_CONFIG_DIR", r"c:\WildLife\.ultralytics")

from ultralytics import YOLO

DATASET_DIR = Path(r"c:\WildLife\dataset")
BOOTSTRAP_DIR = Path(r"c:\WildLife\runs\bootstrap_tmp")
WEIGHTS = Path(r"c:\WildLife\weights\yolo11s.pt")


def prepare_nonempty_train() -> Path:
    if BOOTSTRAP_DIR.exists():
        shutil.rmtree(BOOTSTRAP_DIR)
    for sub in ("images/train", "labels/train", "images/val", "labels/val"):
        (BOOTSTRAP_DIR / sub).mkdir(parents=True, exist_ok=True)

    train_kept = 0
    for img in sorted((DATASET_DIR / "images" / "train").glob("*.jpg")):
        lbl = DATASET_DIR / "labels" / "train" / f"{img.stem}.txt"
        if lbl.exists() and lbl.read_text(encoding="utf-8").strip():
            shutil.copy2(img, BOOTSTRAP_DIR / "images" / "train" / img.name)
            shutil.copy2(lbl, BOOTSTRAP_DIR / "labels" / "train" / lbl.name)
            train_kept += 1

    val_kept = 0
    for img in sorted((DATASET_DIR / "images" / "val").glob("*.jpg")):
        lbl = DATASET_DIR / "labels" / "val" / f"{img.stem}.txt"
        if lbl.exists() and lbl.read_text(encoding="utf-8").strip():
            shutil.copy2(img, BOOTSTRAP_DIR / "images" / "val" / img.name)
            shutil.copy2(lbl, BOOTSTRAP_DIR / "labels" / "val" / lbl.name)
            val_kept += 1

    yaml_path = BOOTSTRAP_DIR / "data.yaml"
    yaml_path.write_text(
        f"path: {BOOTSTRAP_DIR.as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "nc: 2\n"
        "names:\n  0: Lion\n  1: Leopard\n",
        encoding="utf-8",
    )
    print(f"Prepared non-empty bootstrap data: train={train_kept}, val={val_kept}")
    return yaml_path


def main() -> None:
    yaml_path = prepare_nonempty_train()
    model = YOLO(str(WEIGHTS))
    model.train(
        data=str(yaml_path),
        epochs=35,
        imgsz=640,
        batch=16,
        device=0,
        workers=2,
        project=r"c:\WildLife\runs",
        name="bootstrap_model",
        exist_ok=True,
        verbose=False,
    )

    best_pt = Path(r"c:\WildLife\runs\bootstrap_model\weights\best.pt")
    det = YOLO(str(best_pt))

    recovered = {"train": 0, "val": 0, "test": 0}
    total_empty = {"train": 0, "val": 0, "test": 0}
    for split in ("train", "val", "test"):
        empty_imgs = []
        for img in sorted((DATASET_DIR / "images" / split).glob("*.jpg")):
            lbl = DATASET_DIR / "labels" / split / f"{img.stem}.txt"
            if not lbl.exists() or not lbl.read_text(encoding="utf-8").strip():
                empty_imgs.append(img)
        total_empty[split] = len(empty_imgs)
        if not empty_imgs:
            continue

        draft_dir = DATASET_DIR / "draft_labels" / split
        draft_dir.mkdir(parents=True, exist_ok=True)
        for i in range(0, len(empty_imgs), 16):
            chunk = empty_imgs[i : i + 16]
            results = det.predict(
                source=[str(p) for p in chunk],
                imgsz=640,
                conf=0.22,
                iou=0.45,
                device=0,
                verbose=False,
            )
            for img_path, res in zip(chunk, results):
                lines = []
                if res.boxes is not None and len(res.boxes) > 0:
                    for cls_f, (cx, cy, w, h) in zip(
                        res.boxes.cls.cpu().tolist(), res.boxes.xywhn.cpu().tolist()
                    ):
                        lines.append(f"{int(cls_f)} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
                if lines:
                    recovered[split] += 1
                    (draft_dir / f"{img_path.stem}.txt").write_text(
                        "\n".join(lines) + "\n", encoding="utf-8"
                    )

    print(f"Empty frames checked: {total_empty}")
    print(f"Frames with new bootstrap proposals: {recovered}")


if __name__ == "__main__":
    main()
