# Lion & Leopard Wildlife Detector (YOLO11)

A two-class object detection project for spotting and distinguishing **Lions** (`0`) and **Leopards** (`1`) across mixed wildlife footage — camera traps, roadside phone clips, and night-time recordings.

Built strictly from the 21 provided project videos (no external datasets) while keeping the complete labeled dataset well under the 1,000-image cap.

---

## Project Notes & Constraints

- **Classes:** `0: Lion`, `1: Leopard`
- **Data source:** 21 videos (`699.3s`, `20,530` raw frames) — mix of handheld clips, WhatsApp forwards, and two 1080p CCTV/camera-trap `.avi` streams.
- **No external datasets:** Started from official pretrained COCO weights (`yolo11n.pt`, `yolo11s.pt`) for transfer learning, and trained exclusively on frames extracted from the 21 videos.
- **Dataset budget:** `448` verified images total (`train: 277`, `val: 81`, `test: 90`), keeping all augmentations on-the-fly during training.

---

## Dataset Curation & Splitting

Two things mattered a lot while preparing the data:

1. **Sequential decoding & filtering:** Random frame seeking on the `.avi` CCTV files caused H.264 macroblock glitches, so frames were read sequentially from frame `0`. Sharpness filtering (Laplacian variance) and grayscale similarity deduplication kept diverse, crisp frames instead of hundreds of near-identical stills.
2. **Video-level split (no frame leakage):** Adjacent frames from a video look almost identical, so splitting randomly at the frame level gives misleadingly high validation scores. Here, entire videos were assigned to `train` (13 videos), `val` (4 unseen videos), or `test` (4 held-out unseen videos). Two leopard clips filmed at the same fort wall (`v02` and `v06`) were kept together in `train` so the validation split never saw that location.

Some tricky edge cases inside the clips also shaped labeling:
- `v01` has **13 frames where a lioness and leopard cub appear together** — both are labeled separately so the model learns to separate them in the same frame.
- `v08` has a leopard alongside a black Rottweiler, and `v17` has a lion with prey; the non-target animals were intentionally left unlabeled as distractors.
- `16` verified pure-background frames (empty CCTV and scenery shots) were kept across `train` (`11`) and `val` (`5`) to reduce false positives on bushes and rocks.

Full split breakdown in `submission/labeled_dataset/`:

| Split | Images | Positive Images | Verified Empty BG | Lion Boxes | Leopard Boxes | Both Species Frames |
|---|---:|---:|---:|---:|---:|---:|
| `train` | 277 | 266 | 11 | 262 | 120 | 13 |
| `val` | 81 | 76 | 5 | 75 | 67 | 0 |
| `test` | 90 | 90 | 0 | 47 | 56 | 0 |
| **Total** | **448** | **432** | **16** | **384** | **243** | **13** |

---

## Training & Experiments

All training ran on an **NVIDIA GeForce RTX 3050 (6 GB Laptop GPU)** using PyTorch `2.14.1+cu126` and Ultralytics `8.4.247`.

| Run | Base Weights | Image Size | Notes | Val Precision | Val Recall | Val mAP@50 | Val mAP@50-95 |
|---|---|---:|---|---:|---:|---:|---:|
| `exp1_yolo11n_baseline` | `yolo11n.pt` | 640 | 60 epochs, default auto LR | 0.8082 | 0.3726 | 0.4415 | 0.2135 |
| `exp2_yolo11s_tuned640` | `yolo11s.pt` | 640 | Stopped early at ep 26 (`patience=25`) | 0.3177 | 0.3824 | 0.2436 | 0.0969 |
| `exp3_yolo11s_hi_res800` | `yolo11s.pt` | 800 | Stopped early at ep 26 (`patience=25`) | 0.3748 | 0.4543 | 0.3214 | 0.1263 |
| **`exp4_yolo11s_640_converged`** | **`yolo11s.pt`** | **640** | **85 ep, `AdamW` (`lr0=0.0015`), `cos_lr`, `patience=0`, best ep 54** | **0.6111** | **0.5075** | **0.5287** | **0.2511** |
| `exp5_yolo11s_800_converged` | `yolo11s.pt` | 800 | 65 ep, `AdamW` (`lr0=0.0015`), `cos_lr` | 0.6515 | 0.4284 | 0.4472 | 0.1970 |

**What actually changed things:**
- In `exp2` and `exp3`, an epoch-1 spike combined with heavier augmentations (`mixup=0.15`, `degrees=8.0`, `erasing=0.25`) caused `patience=25` to kill training at epoch 26 before `YOLO11s` converged. Setting explicit `AdamW(lr0=0.0015)` with cosine decay, toning down augmentations (`mixup=0.05`, `erasing=0.1`, `close_mosaic=15`), and setting `patience=0` let `exp4` converge cleanly.
- Comparing `640px` (`exp4`) vs `800px` (`exp5`) showed `800px` gave slightly higher Lion precision (`0.679` vs `0.547`) but lower overall recall and mAP on this 277-image training set, so `exp4` was chosen as the final checkpoint (`submission/models/best.pt`).
- Keeping `agnostic_nms=False` during inference prevents overlapping or adjacent Lion and Leopard boxes from suppressing each other.

---

## Results on Held-Out Unseen Data

Evaluated once on the **90 held-out `test` images** (`103` instances from unseen videos `v10`, `v15`, `v16`, `v19`):

| Class | Precision | Recall | mAP@50 | mAP@50-95 |
|---|---:|---:|---:|---:|
| **All** | **0.9054** | **0.6286** | **0.6971** | **0.3524** |
| Lion | 0.8902 | 0.4894 | 0.5747 | 0.2954 |
| Leopard | 0.9206 | 0.7679 | 0.8195 | 0.4093 |

### Multi-Class Separation & Speed
- **Same-frame Lion + Leopard detection:** Detected both classes simultaneously in **11 / 13** real co-occurring `v01` frames and **3 / 4** unseen side-by-side `test` composites (`submission/evaluation/cooccurrence_tests/`).
- **Speed (`640px`, RTX 3050):** `11.4 ms` batch GPU inference (`~15–17 FPS` end-to-end video decode, inference, and write loop via `predict_live.py`).
- **Known weak spots:** Very blurry night-headlight footage (`v19`, where glare washes out coat features) and tiny far-away pride cubs (`v13`/`v15`) are the main recall gaps. Collecting more low-light Lion footage would be the first thing to add next.

| Held-out Test PR Curve | Real Co-occurrence (`v01`) | Unseen Side-by-Side Composite (`v10` + `v16`) |
|---|---|---|
| ![Test PR Curve](submission/evaluation/curves_png/test_BoxPR_curve.png) | ![Real Co-occurrence](submission/evaluation/cooccurrence_tests/real_v01_f000000.jpg) | ![Unseen Composite](submission/evaluation/cooccurrence_tests/unseen_composite_1_v10_f000000_vs_v16_f000000.jpg) |

---

## Setup & Running Inference

### 1. Environment Setup
```bash
git clone https://github.com/Preyanshi22/Lion-LeapordDetector-.git
cd Lion-LeapordDetector-

python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
# source .venv/bin/activate

# Install CUDA PyTorch first if using an NVIDIA GPU (example for CUDA 12.6):
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

### 2. Run Live Inference (`submission/predict_live.py`)
Supports single images, folders, video files, webcams, or `rtsp://` camera streams:

```bash
# Single image or folder of images
python submission/predict_live.py --source path/to/images --save out_images --show

# Video file
python submission/predict_live.py --source path/to/video.mp4 --save out_video.mp4 --show

# Webcam or RTSP stream
python submission/predict_live.py --source 0 --show
python submission/predict_live.py --source "rtsp://user:pass@ip:554/stream" --show
```

Use `--conf 0.18` for distant animals or `--conf 0.35` to tighten false positives, and `--device cpu` if running without an NVIDIA GPU.

### 3. Re-Evaluate on Test Split
```bash
yolo val model=submission/models/best.pt data=submission/labeled_dataset/data.yaml split=test imgsz=640
```

---

## Repository Structure

```text
.
├── README.md
├── requirements.txt
├── LICENSE
├── .gitignore
├── scripts/
│   ├── 00_download_weights.py             # Cache base YOLO11 / YOLOWorld weights
│   ├── 01_inspect_videos.py               # Inventory video resolutions, FPS, frame counts
│   ├── 01b_preview_strips.py              # Contact sheets for manual video review
│   ├── 02_extract_frames.py               # Sequential blur-filtered & deduplicated extraction
│   ├── 02b_generate_draft_boxes.py        # Optional draft box proposer
│   ├── 03_annotator_app.py                # Local browser YOLO bounding-box annotator
│   ├── 04_audit_dataset.py                # Label format & class balance checker
│   ├── 04b_bootstrap_proposals.py         # Bootstrap helper for missed empty frames
│   ├── 04c_build_clean_dataset.py         # Build clean <1,000 image train/val/test split
│   ├── 05_train_yolo.py                   # Baseline & initial tuned runs (exp1-exp3)
│   ├── 05b_train_converged.py             # Converged AdamW training (exp4)
│   ├── 05c_run_exp5_only.py               # High-res 800px comparison run (exp5)
│   ├── 06_evaluate_and_package.py         # Held-out test eval, co-occurrence, ONNX, packaging
│   ├── 07_complete_submission_artifacts.py# Export state_dict, training args, batch previews
│   ├── 07b_plot_pngs.py                   # Render 200-DPI PNG plots from training/eval data
│   ├── 08_test_unseen_videos.py           # Full-video inference check on unseen test clips
│   └── predict_live.py                    # Standalone live inference script
├── reports/                               # Video inventory, audit JSONs, experiment logs
└── submission/
    ├── METHODOLOGY.md
    ├── predict_live.py
    ├── models/
    │   ├── best.pt                        # Final YOLO11s checkpoint (18.27 MB)
    │   └── README.txt
    ├── training_parameters/
    │   ├── args.yaml                      # Full hyperparameters for exp4
    │   ├── model_parameters.pdf
    │   ├── model_parameters.txt
    │   ├── results.csv
    │   └── experiment_comparison.json
    ├── labeled_dataset/                   # 448 images + YOLO labels + data.yaml
    └── evaluation/
        ├── final_evaluation.json
        ├── curves_png/                    # 13 PNG curves & confusion matrices
        ├── plots/                         # Raw Ultralytics SVG plots
        ├── training_and_val_batches/      # Batch label vs prediction JPGs
        ├── test_batches/                  # Held-out test batch JPGs
        ├── cooccurrence_tests/            # Real & composite Lion+Leopard outputs
        └── dataset_label_previews/
```
