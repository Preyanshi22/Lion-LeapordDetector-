"""Download pretrained YOLO base weights into c:/WildLife/weights/."""

import os
from pathlib import Path

os.environ.setdefault("YOLO_CONFIG_DIR", r"c:\WildLife\.ultralytics")

from ultralytics import YOLO, YOLOWorld

WEIGHTS_DIR = Path(r"c:\WildLife\weights")


def main() -> None:
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    for name in ("yolo11n.pt", "yolo11s.pt"):
        print(f"Downloading {name}...")
        YOLO(str(WEIGHTS_DIR / name))
    print("Downloading yolov8s-worldv2.pt + CLIP text encoder...")
    w = YOLOWorld(str(WEIGHTS_DIR / "yolov8s-worldv2.pt"))
    w.set_classes(["lion", "leopard"])
    print("All weights cached successfully.")


if __name__ == "__main__":
    main()
