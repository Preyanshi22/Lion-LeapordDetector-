"""Train and compare Baseline vs Tuned YOLO11 models on RTX 3050 GPU."""

import json
import os
from pathlib import Path

os.environ.setdefault("YOLO_CONFIG_DIR", r"c:\WildLife\.ultralytics")

from ultralytics import YOLO

DATA_YAML = r"c:\WildLife\dataset_clean\data.yaml"
WEIGHTS_DIR = Path(r"c:\WildLife\weights")
PROJECT_DIR = r"c:\WildLife\runs"
REPORT_DIR = Path(r"c:\WildLife\reports")


def extract_metrics(val_res) -> dict:
    box = val_res.box
    per_class = {}
    names = val_res.names
    for i, ap50 in enumerate(box.ap50):
        per_class[names[i]] = {
            "precision": round(float(box.p[i]), 4),
            "recall": round(float(box.r[i]), 4),
            "ap50": round(float(ap50), 4),
            "ap50_95": round(float(box.ap[i]), 4),
        }
    return {
        "precision": round(float(box.mp), 4),
        "recall": round(float(box.mr), 4),
        "mAP50": round(float(box.map50), 4),
        "mAP50_95": round(float(box.map), 4),
        "fitness": round(float(val_res.fitness), 4),
        "per_class": per_class,
    }


def run_experiment(name: str, weights: str, kwargs: dict) -> dict:
    print(f"\n{'='*60}\nStarting experiment: {name}\n{'='*60}", flush=True)
    model = YOLO(str(WEIGHTS_DIR / weights))
    model.train(
        data=DATA_YAML,
        project=PROJECT_DIR,
        name=name,
        exist_ok=True,
        device=0,
        workers=0,
        deterministic=True,
        seed=42,
        plots=True,
        **kwargs,
    )
    best_pt = Path(PROJECT_DIR) / name / "weights" / "best.pt"
    best_model = YOLO(str(best_pt))
    val_res = best_model.val(data=DATA_YAML, split="val", imgsz=kwargs["imgsz"], device=0, workers=0, plots=True)
    metrics = extract_metrics(val_res)
    metrics["name"] = name
    metrics["weights_init"] = weights
    metrics["best_pt"] = str(best_pt)
    metrics["imgsz"] = kwargs["imgsz"]
    print(f"Finished {name} -> val mAP50={metrics['mAP50']}, mAP50-95={metrics['mAP50_95']}", flush=True)
    return metrics


def main() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    experiments = [
        (
            "exp1_yolo11n_baseline",
            "yolo11n.pt",
            dict(
                epochs=60,
                patience=20,
                imgsz=640,
                batch=16,
                cos_lr=False,
                lr0=0.01,
                mosaic=1.0,
                mixup=0.0,
                close_mosaic=10,
            ),
        ),
        (
            "exp2_yolo11s_tuned640",
            "yolo11s.pt",
            dict(
                epochs=100,
                patience=25,
                imgsz=640,
                batch=16,
                cos_lr=True,
                lr0=0.005,
                lrf=0.01,
                mosaic=1.0,
                mixup=0.15,
                close_mosaic=15,
                hsv_h=0.015,
                hsv_s=0.6,
                hsv_v=0.4,
                degrees=8.0,
                scale=0.5,
                fliplr=0.5,
                erasing=0.25,
            ),
        ),
        (
            "exp3_yolo11s_hi_res800",
            "yolo11s.pt",
            dict(
                epochs=100,
                patience=25,
                imgsz=800,
                batch=8,
                cos_lr=True,
                lr0=0.005,
                lrf=0.01,
                mosaic=1.0,
                mixup=0.15,
                close_mosaic=15,
                hsv_h=0.015,
                hsv_s=0.6,
                hsv_v=0.4,
                degrees=8.0,
                scale=0.5,
                fliplr=0.5,
                erasing=0.25,
            ),
        ),
    ]

    results = []
    for name, weights, kwargs in experiments:
        res = run_experiment(name, weights, kwargs)
        results.append(res)
        (REPORT_DIR / "training_experiments.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Select best model by val mAP50-95 (tiebreak mAP50)
    best = max(results, key=lambda r: (r["mAP50_95"], r["mAP50"]))
    print("\nBest validation model:", json.dumps(best, indent=2), flush=True)


if __name__ == "__main__":
    main()
