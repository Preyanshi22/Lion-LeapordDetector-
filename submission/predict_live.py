"""Live inference script for Lion (0) & Leopard (1) detection on images, videos, webcam, or RTSP streams."""

import argparse
import os
import time
from pathlib import Path

os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(__file__).resolve().parent.parent / ".ultralytics"))

import cv2
from ultralytics import YOLO

COLORS = {0: (0, 165, 255), 1: (255, 200, 0)}  # Lion=Orange(BGR), Leopard=Cyan(BGR)
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
WIN_NAME = "WildLife Detection (Lion / Leopard)"


def fit_for_display(img, max_w: int = 1100, max_h: int = 680):
    h, w = img.shape[:2]
    scale = min(max_w / w, max_h / h, 1.0)
    if scale < 1.0:
        return cv2.resize(img, (int(w * scale), int(h * scale)))
    return img


def draw_detections(frame, res, names):
    if res.boxes is None or len(res.boxes) == 0:
        return frame, {0: 0, 1: 0}
    counts = {0: 0, 1: 0}
    for box in res.boxes:
        cls_id = int(box.cls[0])
        conf = float(box.conf[0])
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        counts[cls_id] = counts.get(cls_id, 0) + 1
        color = COLORS.get(cls_id, (0, 255, 0))
        label = f"{names[cls_id]} {conf:.2f}"
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.75, 2)
        cv2.rectangle(frame, (x1, max(0, y1 - th - 10)), (x1 + tw + 10, y1), color, -1)
        cv2.putText(frame, label, (x1 + 5, max(th + 3, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 2)
    return frame, counts


def run_image_or_dir(model, source: Path, out_dir: Path | None, imgsz: int, conf: float, iou: float, device: str, show: bool):
    files = [source] if source.is_file() else sorted(p for p in source.rglob("*") if p.suffix.lower() in IMAGE_EXTS)
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
    if show:
        cv2.namedWindow(WIN_NAME, cv2.WINDOW_NORMAL)
    try:
        for p in files:
            img = cv2.imread(str(p))
            if img is None:
                continue
            t0 = time.perf_counter()
            res = model.predict(img, imgsz=imgsz, conf=conf, iou=iou, agnostic_nms=False, device=device, verbose=False)[0]
            dt = (time.perf_counter() - t0) * 1000.0
            vis, counts = draw_detections(img.copy(), res, model.names)
            print(f"{p.name}: Lion={counts.get(0, 0)}, Leopard={counts.get(1, 0)} ({dt:.1f} ms)")
            if out_dir:
                cv2.imwrite(str(out_dir / p.name), vis)
            if show:
                cv2.imshow(WIN_NAME, fit_for_display(vis))
                if (cv2.waitKey(0) & 0xFF) == ord("q"):
                    break
    finally:
        if show:
            cv2.destroyAllWindows()


def run_stream(model, source: str, out_video: Path | None, imgsz: int, conf: float, iou: float, device: str, show: bool):
    src = int(source) if source.isdigit() else source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video/stream source: {source}")

    fps_in = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = None
    if out_video:
        out_video.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(out_video), cv2.VideoWriter_fourcc(*"mp4v"), fps_in, (w, h))
    if show:
        cv2.namedWindow(WIN_NAME, cv2.WINDOW_NORMAL)

    frame_idx = 0
    total_lion = 0
    total_leopard = 0
    t_start = time.perf_counter()
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            t0 = time.perf_counter()
            res = model.predict(frame, imgsz=imgsz, conf=conf, iou=iou, agnostic_nms=False, device=device, verbose=False)[0]
            infer_ms = (time.perf_counter() - t0) * 1000.0
            vis, counts = draw_detections(frame, res, model.names)
            total_lion += counts.get(0, 0)
            total_leopard += counts.get(1, 0)
            hud = f"FPS: {1000.0 / max(infer_ms, 1e-3):.1f} | Lion: {counts.get(0, 0)} | Leopard: {counts.get(1, 0)}"
            cv2.rectangle(vis, (8, 8), (520, 42), (0, 0, 0), -1)
            cv2.putText(vis, hud, (14, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            if writer:
                writer.write(vis)
            if show:
                disp = fit_for_display(vis)
                cv2.imshow(WIN_NAME, disp)
                cv2.resizeWindow(WIN_NAME, disp.shape[1], disp.shape[0])
                if (cv2.waitKey(1) & 0xFF) == ord("q"):
                    break
            frame_idx += 1
    finally:
        cap.release()
        if writer:
            writer.release()
        if show:
            cv2.destroyAllWindows()

    elapsed = time.perf_counter() - t_start
    print(
        f"Processed {frame_idx} frames in {elapsed:.2f}s ({frame_idx / max(elapsed, 1e-6):.1f} FPS avg) | "
        f"Total detections -> Lion: {total_lion}, Leopard: {total_leopard}"
    )


def main() -> None:
    default_weights = str(Path(__file__).resolve().parent / "models" / "best.pt")
    parser = argparse.ArgumentParser(description="Live Lion & Leopard YOLO Inference")
    parser.add_argument("--weights", default=default_weights, help="Path to .pt or .onnx weights")
    parser.add_argument("--source", required=True, help="Image, folder, video path, webcam index (0), or rtsp:// URL")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--device", default="0")
    parser.add_argument("--save", default="", help="Optional output folder (for images) or .mp4 file (for video/stream)")
    parser.add_argument("--show", action="store_true", help="Display live window (press 'q' to quit)")
    args = parser.parse_args()

    model = YOLO(args.weights)
    src_path = Path(args.source)
    if not args.source.startswith("rtsp://") and not args.source.isdigit() and src_path.exists():
        if src_path.is_dir() or src_path.suffix.lower() in IMAGE_EXTS:
            run_image_or_dir(model, src_path, Path(args.save) if args.save else None, args.imgsz, args.conf, args.iou, args.device, args.show)
            return

    run_stream(model, args.source, Path(args.save) if args.save else None, args.imgsz, args.conf, args.iou, args.device, args.show)


if __name__ == "__main__":
    main()
