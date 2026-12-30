"""Run clean converged YOLO11s experiments (640 & 800) with RAM caching and compare against baseline."""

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
        cache="ram",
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
    exp_file = REPORT_DIR / "training_experiments.json"
    results = json.loads(exp_file.read_text(encoding="utf-8")) if exp_file.exists() else []
    results = [r for r in results if r["name"] not in ("exp4_yolo11s_640_converged", "exp5_yolo11s_800_converged")]

    experiments = [
        (
            "exp4_yolo11s_640_converged",
            "yolo11s.pt",
            dict(
                epochs=85,
                patience=0,
                imgsz=640,
                batch=16,
                optimizer="AdamW",
                lr0=0.0015,
                lrf=0.01,
                cos_lr=True,
                mosaic=1.0,
                mixup=0.05,
                close_mosaic=15,
                hsv_h=0.015,
                hsv_s=0.6,
                hsv_v=0.4,
                degrees=0.0,
                scale=0.5,
                fliplr=0.5,
                erasing=0.1,
            ),
        ),
        (
            "exp5_yolo11s_800_converged",
            "yolo11s.pt",
            dict(
                epochs=85,
                patience=0,
                imgsz=800,
                batch=8,
                optimizer="AdamW",
                lr0=0.0015,
                lrf=0.01,
                cos_lr=True,
                mosaic=1.0,
                mixup=0.05,
                close_mosaic=15,
                hsv_h=0.015,
                hsv_s=0.6,
                hsv_v=0.4,
                degrees=0.0,
                scale=0.5,
                fliplr=0.5,
                erasing=0.1,
            ),
        ),
    ]

    for name, weights, kwargs in experiments:
        res = run_experiment(name, weights, kwargs)
        results.append(res)
        exp_file.write_text(json.dumps(results, indent=2), encoding="utf-8")

    best = max(results, key=lambda r: (r["mAP50_95"], r["mAP50"]))
    print("\nBest validation model overall:", json.dumps(best, indent=2), flush=True)


if __name__ == "__main__":
    main()
