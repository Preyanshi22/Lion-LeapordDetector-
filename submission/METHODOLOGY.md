# AI Wildlife Detection Project — Round 1 Technical Methodology & Results

**Classes:** `0: Lion`, `1: Leopard`  
**Selected Model:** `YOLO11s` (`exp4_yolo11s_640_converged`, official COCO pretrained weights fine-tuned strictly on the provided Google Drive videos)

---

## 1. Data Understanding, Frame Selection & Leak-Free Splitting
All **21 provided videos** (`699.3s`, `20,530` total frames) were inventoried and visually inspected via contact sheets before training:
- **Diversity observed:** Handheld phone clips, WhatsApp clips, 1080p overhead CCTV/camera-trap `.avi` streams (`CP1C1_...avi`, `RP6C6_...avi`), night/headlight highway clips, distant camouflaged terrain, multi-lion prides, and distractor non-target animals (Rottweiler in `v08`, nilgai/prey in `v17`).
- **Sequential Extraction & Quality Filtering:** Frames were decoded **sequentially** (avoiding H.264 `.avi` keyframe seek corruption), filtered for relative sharpness (Laplacian variance) to drop motion blur, and deduplicated via downsampled grayscale L1 difference to maximize visual diversity under the `< 1,000` image cap.
- **Zero-Leakage Video-Level Splitting:** Splits were assigned strictly **by source video** (never randomly splitting adjacent frames across splits). Videos sharing the same physical location (`v02` and `v06`) were kept together in `train`:
  - **`train`:** `277` images (`266` positive + `11` visually verified pure-background negatives; `262` Lion boxes, `120` Leopard boxes, **`13` co-occurring Lion + Leopard frames** in `v01`)
  - **`val`:** `81` images from 4 unseen videos (`v03`, `v12`, `v13`, `v18`; `75` Lion boxes, `67` Leopard boxes, `5` verified negatives)
  - **`test`:** `90` images from 4 completely held-out unseen videos (`v10`, `v15`, `v16`, `v19`; `47` Lion boxes, `56` Leopard boxes)
  - **Total Dataset Size:** **448 images** (strictly `< 1,000`; zero unannotated positive frames; all augmentations run on-the-fly during training).

---

## 2. Model Selection, Training Methodology & Ablation Study
We used **transfer learning** from official Ultralytics YOLO11 pretrained weights (no external images/datasets) to adapt general visual features to `Lion` vs `Leopard` within the `< 1,000` image budget:

| Experiment | Model / Init | `imgsz` | Key Training Config | `val` Precision | `val` Recall | `val` mAP@50 | `val` mAP@50-95 | Notes |
|---|---|---|---|---:|---:|---:|---:|---|
| `exp1_yolo11n_baseline` | `yolo11n.pt` | 640 | 60 ep, auto LR | 0.8082 | 0.3726 | 0.4415 | 0.2135 | Fast baseline |
| `exp2_yolo11s_tuned640` | `yolo11s.pt` | 640 | `patience=25`, heavy augs | 0.3177 | 0.3824 | 0.2436 | 0.0969 | Stopped early at ep 26 (ep-1 spike) |
| `exp3_yolo11s_hi_res800` | `yolo11s.pt` | 800 | `patience=25`, heavy augs | 0.3748 | 0.4543 | 0.3214 | 0.1263 | Stopped early at ep 26 (ep-1 spike) |
| **`exp4_yolo11s_640_converged`** | **`yolo11s.pt`** | **640** | **85 ep, `AdamW(lr0=0.0015)`, `cos_lr`, `mosaic=1.0`, `mixup=0.05`, `close_mosaic=15`** | **0.6111** | **0.5075** | **0.5287** | **0.2511** | **Selected best model (peaked ep 54)** |
| `exp5_yolo11s_800_converged` | `yolo11s.pt` | 800 | 65 ep, `AdamW(lr0=0.0015)`, `cos_lr` | 0.6515 | 0.4284 | 0.4472 | 0.1970 | Higher Lion P (0.6786), lower overall mAP |

**Why `exp4` beat `exp2`/`exp3`/`exp5`:**
1. Disabling early `patience=25` stopping prevented an epoch-1 COCO-head spike from prematurely halting `YOLO11s` before convergence.
2. Explicit `AdamW(lr0=0.0015)` + cosine decay + moderate `mixup=0.05` + `close_mosaic=15` stabilized box regression on 277 training images better than `800px` (`exp5`) at this small sample size.
3. `mosaic=1.0` combined separate `Lion` and `Leopard` frames during training, teaching simultaneous multi-class separation alongside the `13` real co-occurring frames in `v01`.

---

## 3. Final Held-Out Test Evaluation (`exp4_yolo11s_640_converged`)
Evaluated once on the **90 unseen `test` images** (`103` ground-truth instances across `v10`, `v15`, `v16`, `v19`):

- **Overall:** **Precision = `0.9054`**, **Recall = `0.6286`**, **mAP@50 = `0.6971`**, **mAP@50-95 = `0.3524`**
- **Lion:** `Precision = 0.8902`, `Recall = 0.4894`, `AP@50 = 0.5747`, `AP@50-95 = 0.2954`
- **Leopard:** `Precision = 0.9206`, `Recall = 0.7679`, `AP@50 = 0.8195`, `AP@50-95 = 0.4093`

### Multi-Species Co-Occurrence & Live Video Checks
- **Same-frame Lion + Leopard separation (`agnostic_nms=False`):**
  - Detected **both** Lion and Leopard simultaneously in **`11 / 13`** real co-occurring `v01` frames and **`3 / 4`** unseen side-by-side `test` composites (`evaluation/cooccurrence_tests/`).
- **Unseen Full-Video Inference (`evaluation/unseen_videos/`):**
  - `v10` (Lion in leaves, 510 frames): `500` Lion / `0` Leopard
  - `v15` (Camouflaged dry-grass Lions, 542 frames): `376` Lion / `1` Leopard (`16.79 FPS`)
  - `v16` (Roadside Leopard, 1,271 frames): `1,139` Leopard / `293` Lion FPs (`17.52 FPS`)
  - `v19` (Night headlights Lion, 713 frames): `4` Lion / `115` Leopard (`17.12 FPS`) — highlights night-glare / low-light Lion appearance as the primary target for future data collection.
- **Inference Speed (`imgsz=640`):**
  - PyTorch on RTX 3050 Laptop GPU (`val` batch): **`11.4 ms`** network inference (`82.28 ms` / `12.15 FPS` single-image `predict()` loop; **`~17 FPS`** end-to-end video decode+infer+encode).
  - Exported ONNX (`models/best.onnx`, opset 17) on CPU: **`1.93 FPS`** (`519.37 ms/img`).

---

## 4. Deliverable Structure (`c:\WildLife\submission\`)
- `labeled_dataset/` — Final **448-image** YOLO dataset (`images/`, `labels/`, `data.yaml`, `classes.txt`)
- `models/` — `best.pt` (`exp4_yolo11s_640_converged`) and exported `best.onnx`
- `evaluation/` — `final_evaluation.json`, `plots/` (confusion matrices, PR/F1/results curves), `cooccurrence_tests/`, `unseen_videos/`, and `dataset_label_previews/`
- `predict_live.py` — Standalone script for live inference on images, folders, videos, webcams, or `rtsp://` streams.
