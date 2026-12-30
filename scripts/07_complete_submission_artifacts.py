"""Complete submission artifacts: .pth state_dict, training args.yaml, PNG curves, and all batch label/pred JPGs."""

import os
import shutil
from pathlib import Path

os.environ.setdefault("YOLO_CONFIG_DIR", r"c:\WildLife\.ultralytics")

import matplotlib
matplotlib.use("Agg")
from matplotlib.figure import Figure
import torch
from ultralytics import YOLO
from ultralytics.utils.plotting import plot_results

EXP_DIR = Path(r"c:\WildLife\runs\exp4_yolo11s_640_converged")
TEST_DIR = Path(r"c:\WildLife\runs\final_test_eval")
SUB_DIR = Path(r"c:\WildLife\submission")
DATA_YAML = r"c:\WildLife\dataset_clean\data.yaml"

# Patch Figure.savefig in memory so Ultralytics saves crisp 200-DPI .png alongside every .svg
_orig_savefig = Figure.savefig


def _savefig_with_png(self, fname, *args, **kwargs):
    _orig_savefig(self, fname, *args, **kwargs)
    p = Path(str(fname))
    if p.suffix.lower() == ".svg":
        png_path = p.with_suffix(".png")
        kw = dict(kwargs)
        kw.pop("format", None)
        kw["dpi"] = 200
        _orig_savefig(self, str(png_path), *args, **kw)


Figure.savefig = _savefig_with_png


def main() -> None:
    # 1. Clean invalid .pth copy if present and save proper PyTorch state_dict .pth + README
    bad_pth = SUB_DIR / "models" / "best.pth"
    if bad_pth.exists():
        bad_pth.unlink()

    best_pt = SUB_DIR / "models" / "best.pt"
    model = YOLO(str(best_pt))
    torch.save(model.model.state_dict(), SUB_DIR / "models" / "best_state_dict.pth")
    (SUB_DIR / "models" / "README.txt").write_text(
        "Model Files:\n"
        "- best.pt : Primary Ultralytics YOLO11s PyTorch checkpoint (use with YOLO('best.pt') or predict_live.py).\n"
        "- best_state_dict.pth : Pure PyTorch state_dict weights (load with torch.load).\n"
        "- best.onnx : Exported ONNX graph (opset 17, imgsz=640).\n",
        encoding="utf-8",
    )

    # 2. Copy training parameters & CSV logs
    tp_dir = SUB_DIR / "training_parameters"
    tp_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(EXP_DIR / "args.yaml", tp_dir / "args.yaml")
    shutil.copy2(EXP_DIR / "results.csv", tp_dir / "results.csv")
    shutil.copy2(r"c:\WildLife\reports\training_experiments.json", tp_dir / "experiment_comparison.json")

    # 3. Copy all training, validation, and test batch label/prediction JPGs
    tv_batch_dir = SUB_DIR / "evaluation" / "training_and_val_batches"
    tv_batch_dir.mkdir(parents=True, exist_ok=True)
    for jpg in EXP_DIR.glob("*.jpg"):
        shutil.copy2(jpg, tv_batch_dir / jpg.name)

    test_batch_dir = SUB_DIR / "evaluation" / "test_batches"
    test_batch_dir.mkdir(parents=True, exist_ok=True)
    for jpg in TEST_DIR.glob("*.jpg"):
        # Rename val_batch* generated during split='test' to test_batch* for clarity
        out_name = jpg.name.replace("val_batch", "test_batch")
        shutil.copy2(jpg, test_batch_dir / out_name)

    # 4. Generate crisp .png photos of all curves & confusion matrices
    png_dir = SUB_DIR / "evaluation" / "curves_png"
    png_dir.mkdir(parents=True, exist_ok=True)

    tmp_plot_dir = Path(r"c:\WildLife\runs\_png_render_tmp")
    tmp_plot_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(EXP_DIR / "results.csv", tmp_plot_dir / "results.csv")
    plot_results(file=str(tmp_plot_dir / "results.csv"), dir=tmp_plot_dir)
    if (tmp_plot_dir / "results.png").exists():
        shutil.copy2(tmp_plot_dir / "results.png", png_dir / "train_results.png")

    for split_name in ("val", "test"):
        out_sub = Path(r"c:\WildLife\runs") / f"_png_{split_name}"
        model.val(
            data=DATA_YAML,
            split=split_name,
            imgsz=640,
            device=0,
            workers=0,
            plots=True,
            project=r"c:\WildLife\runs",
            name=f"_png_{split_name}",
            exist_ok=True,
            verbose=False,
        )
        for png in out_sub.glob("*.png"):
            shutil.copy2(png, png_dir / f"{split_name}_{png.name}")

    # Copy updated predict_live.py into submission/
    shutil.copy2(r"c:\WildLife\scripts\predict_live.py", SUB_DIR / "predict_live.py")

    print("All submission artifacts completed:")
    print(" - training_parameters:", sorted(p.name for p in tp_dir.iterdir()))
    print(" - training_and_val_batches:", len(list(tv_batch_dir.glob("*.jpg"))), "JPGs")
    print(" - test_batches:", len(list(test_batch_dir.glob("*.jpg"))), "JPGs")
    print(" - curves_png:", sorted(p.name for p in png_dir.iterdir()))


if __name__ == "__main__":
    main()
