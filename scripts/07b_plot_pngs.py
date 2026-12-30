"""Generate crisp 200-DPI PNG photos of training curves, PR/F1/P/R curves, and confusion matrices."""

import csv
import os
import shutil
from pathlib import Path

os.environ.setdefault("YOLO_CONFIG_DIR", r"c:\WildLife\.ultralytics")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from ultralytics import YOLO

EXP_DIR = Path(r"c:\WildLife\runs\exp4_yolo11s_640_converged")
SUB_DIR = Path(r"c:\WildLife\submission")
OUT_DIR = SUB_DIR / "evaluation" / "curves_png"
DATA_YAML = r"c:\WildLife\dataset_clean\data.yaml"


def plot_training_results(csv_path: Path, out_png: Path) -> None:
    rows = [{k.strip(): float(v.strip()) for k, v in r.items()} for r in csv.DictReader(csv_path.open())]
    ep = [r["epoch"] for r in rows]
    cols = [
        ("train/box_loss", "train/box_loss"),
        ("train/cls_loss", "train/cls_loss"),
        ("train/dfl_loss", "train/dfl_loss"),
        ("metrics/precision(B)", "metrics/precision(B)"),
        ("metrics/recall(B)", "metrics/recall(B)"),
        ("val/box_loss", "val/box_loss"),
        ("val/cls_loss", "val/cls_loss"),
        ("val/dfl_loss", "val/dfl_loss"),
        ("metrics/mAP50(B)", "metrics/mAP50(B)"),
        ("metrics/mAP50-95(B)", "metrics/mAP50-95(B)"),
    ]
    fig, axes = plt.subplots(2, 5, figsize=(18, 7.5))
    for ax, (key, title) in zip(axes.flat, cols):
        vals = [r[key] for r in rows]
        ax.plot(ep, vals, marker="o", markersize=2.5, linewidth=1.8, color="#1f77b4")
        ax.set_title(title, fontsize=11)
        ax.grid(True, alpha=0.3)
    fig.suptitle("Training & Validation Curves (exp4_yolo11s_640_converged)", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_png, dpi=200)
    plt.close(fig)


def plot_confusion(matrix: np.ndarray, names: list[str], out_png: Path, normalize: bool) -> None:
    labels = names + ["background"]
    mat = matrix.astype(float)
    if normalize:
        col_sums = mat.sum(axis=0, keepdims=True) + 1e-9
        mat_disp = mat / col_sums
        fmt = ".2f"
        title = "Normalized Confusion Matrix"
    else:
        mat_disp = mat
        fmt = ".0f"
        title = "Confusion Matrix"

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(mat_disp, cmap="Blues", vmin=0, vmax=(1.0 if normalize else mat_disp.max()))
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_yticklabels(labels, fontsize=11)
    ax.set_xlabel("True", fontsize=12)
    ax.set_ylabel("Predicted", fontsize=12)
    ax.set_title(title, fontsize=13, fontweight="bold")

    thresh = mat_disp.max() / 2.0
    for i in range(len(labels)):
        for j in range(len(labels)):
            val = mat_disp[i, j]
            ax.text(
                j, i, format(val, fmt),
                ha="center", va="center",
                color="white" if val > thresh else "black",
                fontsize=12, fontweight="bold",
            )
    fig.tight_layout()
    fig.savefig(out_png, dpi=200)
    plt.close(fig)


def plot_curves(val_res, prefix: str) -> None:
    names = [val_res.names[i] for i in sorted(val_res.names)]
    # curves_results in Ultralytics: list of [x, y_array(nc, N), x_label, y_label]
    curve_names = ["BoxPR_curve", "BoxF1_curve", "BoxP_curve", "BoxR_curve"]
    for cname, item in zip(curve_names, val_res.curves_results):
        x, y, xlab, ylab = item
        fig, ax = plt.subplots(figsize=(7.5, 5.5))
        for i, cls_name in enumerate(names):
            ax.plot(x, y[i], linewidth=2.0, label=cls_name)
        mean_y = np.mean(y, axis=0)
        ax.plot(x, mean_y, linewidth=2.8, color="#111111", linestyle="--", label="all classes (mean)")
        ax.set_xlabel(xlab, fontsize=11)
        ax.set_ylabel(ylab, fontsize=11)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.05)
        ax.set_title(f"{prefix.upper()} {cname}", fontsize=13, fontweight="bold")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best", fontsize=10)
        fig.tight_layout()
        fig.savefig(OUT_DIR / f"{prefix}_{cname}.png", dpi=200)
        plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    plot_training_results(EXP_DIR / "results.csv", OUT_DIR / "train_results.png")

    model = YOLO(str(SUB_DIR / "models" / "best.pt"))
    for split in ("val", "test"):
        res = model.val(
            data=DATA_YAML,
            split=split,
            imgsz=640,
            device=0,
            workers=0,
            plots=True,
            project=r"c:\WildLife\runs",
            name=f"_png_{split}",
            exist_ok=True,
            verbose=False,
        )
        names = [res.names[i] for i in sorted(res.names)]
        plot_confusion(res.confusion_matrix.matrix, names, OUT_DIR / f"{split}_confusion_matrix.png", normalize=False)
        plot_confusion(res.confusion_matrix.matrix, names, OUT_DIR / f"{split}_confusion_matrix_normalized.png", normalize=True)
        plot_curves(res, split)

    # Cleanup temp render folders
    for d in [Path(r"c:\WildLife\runs\_svg_render_tmp"), Path(r"c:\WildLife\runs\_png_render_tmp"), Path(r"c:\WildLife\runs\_png_val"), Path(r"c:\WildLife\runs\_png_test")]:
        if d.exists():
            shutil.rmtree(d, ignore_errors=True)

    files = sorted(p.name for p in OUT_DIR.glob("*.png"))
    print(f"Generated {len(files)} PNG files:", files)


if __name__ == "__main__":
    main()
