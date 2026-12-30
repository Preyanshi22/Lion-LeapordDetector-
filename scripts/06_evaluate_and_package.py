"""Evaluate best model on held-out test set, run Lion+Leopard co-occurrence & video tests, export ONNX, and package submission."""

import json
import os
import shutil
import time
from pathlib import Path

os.environ.setdefault("YOLO_CONFIG_DIR", r"c:\WildLife\.ultralytics")

import cv2
import numpy as np
from ultralytics import YOLO

DATA_YAML = r"c:\WildLife\dataset_clean\data.yaml"
DATASET_DIR = Path(r"c:\WildLife\dataset_clean")
RAW_VIDEOS = Path(r"c:\WildLife\raw_videos")
REPORT_DIR = Path(r"c:\WildLife\reports")
SUB_DIR = Path(r"c:\WildLife\submission")

COLORS = {0: (0, 165, 255), 1: (255, 200, 0)}


def draw_boxes(img: np.ndarray, res, names: dict) -> tuple[np.ndarray, dict]:
    vis = img.copy()
    counts = {0: 0, 1: 0}
    if res.boxes is None or len(res.boxes) == 0:
        return vis, counts
    for b in res.boxes:
        cls_id = int(b.cls[0])
        conf = float(b.conf[0])
        x1, y1, x2, y2 = map(int, b.xyxy[0].tolist())
        counts[cls_id] = counts.get(cls_id, 0) + 1
        col = COLORS.get(cls_id, (0, 255, 0))
        lbl = f"{names[cls_id]} {conf:.2f}"
        cv2.rectangle(vis, (x1, y1), (x2, y2), col, 2)
        (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(vis, (x1, max(0, y1 - th - 6)), (x1 + tw + 6, y1), col, -1)
        cv2.putText(vis, lbl, (x1 + 3, max(th + 2, y1 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
    return vis, counts


def run_cooccurrence_tests(model: YOLO, imgsz: int, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    # 1. Real co-occurring v01 frames from train
    real_both = []
    for lbl in sorted((DATASET_DIR / "labels" / "train").glob("v01_*.txt")):
        clss = {int(ln.split()[0]) for ln in lbl.read_text().splitlines() if ln.strip()}
        if clss == {0, 1}:
            real_both.append(DATASET_DIR / "images" / "train" / f"{lbl.stem}.jpg")

    real_detected_both = 0
    for p in real_both:
        img = cv2.imread(str(p))
        res = model.predict(img, imgsz=imgsz, conf=0.25, iou=0.45, agnostic_nms=False, device=0, verbose=False)[0]
        vis, counts = draw_boxes(img, res, model.names)
        if counts[0] > 0 and counts[1] > 0:
            real_detected_both += 1
        cv2.imwrite(str(out_dir / f"real_{p.name}"), vis)

    # 2. Unseen test-split side-by-side Lion + Leopard composites
    test_lions = sorted((DATASET_DIR / "images" / "test").glob("v10_*.jpg"))[:2] + sorted(
        (DATASET_DIR / "images" / "test").glob("v15_*.jpg")
    )[:2]
    test_leos = sorted((DATASET_DIR / "images" / "test").glob("v16_*.jpg"))[:4]
    comp_detected_both = 0
    for idx, (p_lion, p_leo) in enumerate(zip(test_lions, test_leos), start=1):
        im1 = cv2.resize(cv2.imread(str(p_lion)), (640, 640))
        im2 = cv2.resize(cv2.imread(str(p_leo)), (640, 640))
        comp = np.hstack([im1, im2])
        res = model.predict(comp, imgsz=imgsz, conf=0.25, iou=0.45, agnostic_nms=False, device=0, verbose=False)[0]
        vis, counts = draw_boxes(comp, res, model.names)
        if counts[0] > 0 and counts[1] > 0:
            comp_detected_both += 1
        cv2.imwrite(str(out_dir / f"unseen_composite_{idx}_{p_lion.stem}_vs_{p_leo.stem}.jpg"), vis)

    return {
        "real_v01_cooccurring_total": len(real_both),
        "real_v01_detected_both": real_detected_both,
        "unseen_composites_total": len(test_lions),
        "unseen_composites_detected_both": comp_detected_both,
    }


def benchmark_speed(best_pt: Path, onnx_path: Path, imgsz: int) -> dict:
    test_imgs = sorted((DATASET_DIR / "images" / "test").glob("*.jpg"))[:40]
    pt_model = YOLO(str(best_pt))
    # Warmup
    pt_model.predict(str(test_imgs[0]), imgsz=imgsz, device=0, verbose=False)
    t0 = time.perf_counter()
    for p in test_imgs:
        pt_model.predict(str(p), imgsz=imgsz, device=0, verbose=False)
    pt_sec = time.perf_counter() - t0

    onnx_model = YOLO(str(onnx_path))
    onnx_model.predict(str(test_imgs[0]), imgsz=imgsz, device="cpu", verbose=False)
    t1 = time.perf_counter()
    for p in test_imgs[:15]:
        onnx_model.predict(str(p), imgsz=imgsz, device="cpu", verbose=False)
    onnx_sec = time.perf_counter() - t1

    return {
        "pytorch_gpu_fps": round(len(test_imgs) / pt_sec, 2),
        "pytorch_gpu_ms_per_img": round((pt_sec / len(test_imgs)) * 1000, 2),
        "onnx_cpu_fps": round(15 / onnx_sec, 2),
        "onnx_cpu_ms_per_img": round((onnx_sec / 15) * 1000, 2),
    }


def run_unseen_video_demos(model: YOLO, imgsz: int, out_dir: Path) -> list[dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    inv = json.loads((REPORT_DIR / "video_inventory.json").read_text(encoding="utf-8"))
    unseen_indices = {10, 15, 16, 19}
    summaries = []
    for v in inv["videos"]:
        if v["index"] not in unseen_indices:
            continue
        vid_path = RAW_VIDEOS / v["rel_path"]
        cap = cv2.VideoCapture(str(vid_path))
        fps_in = cap.get(cv2.CAP_PROP_FPS) or 25.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        out_mp4 = out_dir / f"pred_v{v['index']:02d}.mp4"
        writer = cv2.VideoWriter(str(out_mp4), cv2.VideoWriter_fourcc(*"mp4v"), fps_in, (w, h))

        frames = 0
        lion_frames = 0
        leopard_frames = 0
        t0 = time.perf_counter()
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            res = model.predict(frame, imgsz=imgsz, conf=0.30, iou=0.45, agnostic_nms=False, device=0, verbose=False)[0]
            vis, counts = draw_boxes(frame, res, model.names)
            if counts[0] > 0:
                lion_frames += 1
            if counts[1] > 0:
                leopard_frames += 1
            cv2.putText(
                vis,
                f"v{v['index']:02d} | Lion: {counts[0]} | Leopard: {counts[1]}",
                (12, 32),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.85,
                (255, 255, 255),
                2,
            )
            writer.write(vis)
            frames += 1
        cap.release()
        writer.release()
        elapsed = time.perf_counter() - t0
        summaries.append(
            {
                "video_index": v["index"],
                "file": v["rel_path"],
                "frames": frames,
                "lion_detected_frames": lion_frames,
                "leopard_detected_frames": leopard_frames,
                "processing_fps": round(frames / max(elapsed, 1e-6), 2),
                "output_video": str(out_mp4),
            }
        )
        print(f"Video v{v['index']:02d}: {frames} frames | Lion={lion_frames}, Leopard={leopard_frames} | {round(frames/elapsed,1)} FPS")
    return summaries


def main() -> None:
    exps = json.loads((REPORT_DIR / "training_experiments.json").read_text(encoding="utf-8"))
    best_exp = max(exps, key=lambda r: (r["mAP50_95"], r["mAP50"]))
    best_pt = Path(best_exp["best_pt"])
    best_imgsz = int(best_exp["imgsz"])
    print(f"Selected best model: {best_exp['name']} (imgsz={best_imgsz})")

    model = YOLO(str(best_pt))

    # Held-out test evaluation
    test_res = model.val(
        data=DATA_YAML,
        split="test",
        imgsz=best_imgsz,
        device=0,
        workers=0,
        plots=True,
        project=r"c:\WildLife\runs",
        name="final_test_eval",
        exist_ok=True,
    )
    box = test_res.box
    test_metrics = {
        "model_name": best_exp["name"],
        "imgsz": best_imgsz,
        "precision": round(float(box.mp), 4),
        "recall": round(float(box.mr), 4),
        "mAP50": round(float(box.map50), 4),
        "mAP50_95": round(float(box.map), 4),
        "per_class": {
            test_res.names[i]: {
                "precision": round(float(box.p[i]), 4),
                "recall": round(float(box.r[i]), 4),
                "ap50": round(float(box.ap50[i]), 4),
                "ap50_95": round(float(box.ap[i]), 4),
            }
            for i in range(len(box.ap50))
        },
    }

    # Package clean submission folder
    if SUB_DIR.exists():
        shutil.rmtree(SUB_DIR)
    (SUB_DIR / "models").mkdir(parents=True, exist_ok=True)
    (SUB_DIR / "evaluation" / "plots").mkdir(parents=True, exist_ok=True)

    # Copy labeled dataset (<1000 images)
    shutil.copytree(DATASET_DIR, SUB_DIR / "labeled_dataset")
    shutil.copy2(best_pt, SUB_DIR / "models" / "best.pt")

    # Export ONNX
    onnx_exported = Path(model.export(format="onnx", imgsz=best_imgsz, simplify=True, opset=17))
    onnx_dst = SUB_DIR / "models" / "best.onnx"
    shutil.copy2(onnx_exported, onnx_dst)

    # Copy plots from best run and final test eval
    best_run_dir = best_pt.parent.parent
    test_run_dir = Path(r"c:\WildLife\runs\final_test_eval")
    for src_dir, prefix in [(best_run_dir, "train_val_"), (test_run_dir, "test_")]:
        for img_p in list(src_dir.glob("*.png")) + list(src_dir.glob("*.svg")):
            shutil.copy2(img_p, SUB_DIR / "evaluation" / "plots" / f"{prefix}{img_p.name}")
        for csv_p in src_dir.glob("*.csv"):
            shutil.copy2(csv_p, SUB_DIR / "evaluation" / "plots" / f"{prefix}{csv_p.name}")

    coocc = run_cooccurrence_tests(model, best_imgsz, SUB_DIR / "evaluation" / "cooccurrence_tests")
    speed = benchmark_speed(SUB_DIR / "models" / "best.pt", onnx_dst, best_imgsz)
    vid_demos = run_unseen_video_demos(model, best_imgsz, SUB_DIR / "evaluation" / "unseen_videos")
    shutil.copy2(r"c:\WildLife\scripts\predict_live.py", SUB_DIR / "predict_live.py")

    final_report = {
        "experiments_val": exps,
        "selected_model": best_exp["name"],
        "held_out_test_metrics": test_metrics,
        "cooccurrence_tests": coocc,
        "speed_benchmark": speed,
        "unseen_video_demos": vid_demos,
    }
    (SUB_DIR / "evaluation" / "final_evaluation.json").write_text(json.dumps(final_report, indent=2), encoding="utf-8")
    (REPORT_DIR / "final_evaluation.json").write_text(json.dumps(final_report, indent=2), encoding="utf-8")
    print("\nFINAL EVALUATION REPORT:\n", json.dumps(final_report, indent=2))


if __name__ == "__main__":
    main()
