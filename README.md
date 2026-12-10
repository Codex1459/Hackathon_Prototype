# Neonatal Facial Pain Detection

An end-to-end local training, evaluation, and real-time inference pipeline for 4-class neonatal facial pain detection (**`No_Pain`**, **`Mild`**, **`Moderate`**, **`Severe`**), optimized for an **NVIDIA RTX 5070** GPU (Blackwell architecture, `sm_120`) using PyTorch CUDA 12.8, Ultralytics YOLO11n-cls, MediaPipe Tasks, and ONNX Runtime.

---

## Table of Contents

1. [Plain-Language Overview (For Non-Technical Readers)](#1-plain-language-overview-for-non-technical-readers)
2. [How the Pipeline Works (Technical Architecture)](#2-how-the-pipeline-works-technical-architecture)
3. [Hardware & Software Environment](#3-hardware--software-environment)
4. [Step-by-Step Pipeline Details](#4-step-by-step-pipeline-details)
5. [Evaluation Results & Benchmarks](#5-evaluation-results--benchmarks)
6. [Training Run Breakdown (`runs/classify/neonatal_pain/`)](#6-training-run-breakdown-runsclassifyneonatal_pain)
7. [Real-Time Monitoring & Caregiver Alerts](#7-real-time-monitoring--caregiver-alerts)
8. [Complete Project Files & Folders Guide](#8-complete-project-files--folders-guide)
9. [How to Run Each Step](#9-how-to-run-each-step)
10. [Known Notes & Runtime Behavior](#10-known-notes--runtime-behavior)

---

## 1. Plain-Language Overview (For Non-Technical Readers)

This project is an AI assistant designed to watch a newborn baby's face through a camera and alert caregivers (nurses or parents) when the baby shows sustained signs of pain—while explaining **why** it raised the alert in plain English.

1. **Focusing Only on the Baby's Face:** Starting from 8,000 photos of babies across four comfort/pain levels (*No Pain*, *Mild*, *Moderate*, and *Severe*), the system automatically finds and zooms in on the baby's face so blankets, cribs, and room backgrounds don't distract it. It also converts images to black-and-white so dim or bright room lighting doesn't confuse the model.
2. **Learning & Testing:** The AI studied 6,400 photos and was tested on 1,600 unseen photos. It correctly identified the pain level **95.94% of the time**, taking only a few milliseconds per image.
3. **Full Scorecard:** After testing, it generates easy-to-read spreadsheet reports inside `results/` showing the prediction for every single photo as well as overall accuracy per pain level.
4. **Smart Live Alerts (No False Alarms):** During live camera monitoring, the system smooths its readings across the last 15 video frames so a single blink or quick yawn doesn't trigger a false alarm. It only emits an alert when **Mild, Moderate, or Severe** pain lasts **at least 2.5 seconds continuously**, and attaches a clear reason based on visible facial expressions (such as *tightly squeezed eyes*, *furrowed/bulging brow*, or *wide-open stretched mouth*).

---

## 2. How the Pipeline Works (Technical Architecture)

```text
Raw Images (No_Pain, Mild, Moderate, Severe — 2,000 each)
   │
   ▼  [prepare_dataset.py]
MediaPipe FaceDetector crop (10% margin, 85% center-crop fallback)
   └─► BGR -> Grayscale -> 3-channel Grayscale -> 224x224 JPEG
   └─► Deterministic 80/20 split (seed=42) -> dataset/train (6,400) & dataset/val (1,600)
   │
   ▼  [train.py]
YOLO11n-cls (device=0 RTX 5070, imgsz=224, epochs=40, batch=64, amp=True, patience=10)
   └─► Best checkpoint: runs/classify/neonatal_pain/weights/best.pt
   └─► Exported ONNX (opset=12, 224x224): models/neonatal_pain_best.onnx + models/model_meta.json
   │
   ├──► [generate_results_csv.py]
   │       └─► results/dataset_predictions_report.csv (8,000 rows)
   │       └─► results/class_summary_metrics.csv (per-class + macro/weighted averages)
   │
   └──► [realtime_facial_pain.py]
           └─► RGB frame -> MediaPipe FaceLandmarker (Face Mesh crop + facial cues)
           └─► 3-ch grayscale 224x224 -> ONNX inference -> 15-frame rolling probability smoother
           └─► Pain >= 2.5s -> Structured JSON caregiver alert (NEONATAL_PAIN_ALERT)
```

---

## 3. Hardware & Software Environment

- **GPU:** `NVIDIA GeForce RTX 5070 Laptop GPU` (8,151 MiB VRAM, Blackwell `sm_120`, compute capability `12.0`)
- **Python Environment:** Isolated virtual environment at `.venv/` (`Python 3.11.0`)
- **Installed Core Packages:**
  - `torch 2.11.0+cu128` & `torchvision 0.26.0+cu128` (CUDA 12.8 index)
  - `ultralytics 8.4.233`
  - `mediapipe 1.3.0` (Tasks API: `FaceDetector` & `FaceLandmarker`)
  - `opencv-python 5.1.0.95`
  - `pandas 3.1.2` & `scikit-learn 1.9.1`
  - `onnx 1.23.2` & `onnxruntime-gpu 1.32.0`

---

## 4. Step-by-Step Pipeline Details

### Step 01 · Environment & GPU Verification
- Verified `torch.cuda.is_available() == True` and `torch.cuda.get_device_name(0) == "NVIDIA GeForce RTX 5070 Laptop GPU"` with `sm_120` support.

### Step 02 · Dataset Preparation (`prepare_dataset.py`)
- Scans `No_Pain/`, `Mild/`, `Moderate/`, and `Severe/` (8,000 valid images; 0 unreadable files logged in `dataset/unreadable_files.log`).
- Uses MediaPipe `FaceDetector` (`models/mediapipe/blaze_face_short_range.tflite`, `min_detection_confidence=0.30`) with `10%` bounding-box padding to crop tightly around the infant's face.
  - **Face detections:** `7,613` images (`95.16%`)
  - **Safe 85% square center-crop fallbacks:** `387` images (`4.84%`)
- Converts each crop `BGR -> Grayscale (cv2.COLOR_BGR2GRAY) -> 3-channel Grayscale (cv2.COLOR_GRAY2BGR)` and resizes to `224x224`.
- Splits 80/20 per class using `seed=42` into `dataset/train` (`6,400` images: `1,600`/class) and `dataset/val` (`1,600` images: `400`/class), saving standardized filenames (`<Class>_0001.jpg`, etc.) and lineage metadata in `dataset/dataset_manifest.csv`.

### Step 03 · Training & ONNX Export (`train.py`)
- Trains `yolo11n-cls.pt` (86 layers, 1,536,228 parameters; fused 47 layers, 1,531,148 parameters) on `device=0` with `imgsz=224`, `epochs=40`, `batch=64`, `amp=True` (FP16 mixed precision), `patience=10`, `workers=4`, `seed=42`.
- Completed all 40 epochs in `0.067 hours` (~4 minutes).
- Exports `best.pt` to `models/neonatal_pain_best.onnx` (`opset=12`, `imgsz=224`, 5.9 MB) and copies `best.pt` to `models/neonatal_pain_best.pt`.
- Saves `models/model_meta.json` to reconcile Ultralytics's alphabetical folder index order (`0: Mild, 1: Moderate, 2: No_Pain, 3: Severe`) with the canonical clinical label IDs (`No_Pain: 0, Mild: 1, Moderate: 2, Severe: 3`).

### Step 04 · Evaluation & CSV Reports (`generate_results_csv.py`)
- Evaluates `best.pt` on `device=0` across all 8,000 images (`dataset/train` + `dataset/val`) after CUDA warm-up and exports two zero-null CSV reports:
  1. `results/dataset_predictions_report.csv` (`8,000` rows × `15` columns):
     `image_id`, `split`, `original_filename`, `processed_filepath`, `true_label`, `true_label_id`, `predicted_label`, `predicted_label_id`, `is_correct`, `confidence_pct`, `prob_No_Pain`, `prob_Mild`, `prob_Moderate`, `prob_Severe`, `inference_time_ms`
  2. `results/class_summary_metrics.csv` (`6` rows × `10` columns):
     `class_name`, `total_images`, `train_count`, `val_count`, `val_correct`, `val_accuracy_pct`, `precision`, `recall`, `f1_score`, `avg_confidence_pct`

---

## 5. Evaluation Results & Benchmarks

- **Overall Validation Accuracy (`generate_results_csv.py`):** `95.94%` (`1,535 / 1,600`)
- **Macro / Weighted F1-Score:** `0.9595`
- **Average Inference Speed (`best.pt` on RTX 5070):** `3.957 ms/frame` across all 8,000 images (`3.776 ms/frame` on validation split)
- **ONNX vs. PyTorch Parity Check:** `40 / 40` exact class-prediction agreement across 10 validation images per class (`max_prob_diff = 0.006597`)

| Class | Total Images | Train | Val | Val Correct | Val Acc (%) | Precision | Recall | F1-Score | Avg Conf (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `No_Pain` | 2,000 | 1,600 | 400 | 384 | 96.00% | 0.9648 | 0.9600 | 0.9624 | 97.88% |
| `Mild` | 2,000 | 1,600 | 400 | 386 | 96.50% | 0.9415 | 0.9650 | 0.9531 | 96.77% |
| `Moderate` | 2,000 | 1,600 | 400 | 383 | 95.75% | 0.9457 | 0.9575 | 0.9516 | 97.48% |
| `Severe` | 2,000 | 1,600 | 400 | 382 | 95.50% | 0.9871 | 0.9550 | 0.9708 | 96.74% |
| `macro_avg` | 8,000 | 6,400 | 1,600 | 1,535 | 95.94% | 0.9598 | 0.9594 | 0.9595 | 97.22% |
| `weighted_avg` | 8,000 | 6,400 | 1,600 | 1,535 | 95.94% | 0.9598 | 0.9594 | 0.9595 | 97.22% |

---

## 6. Training Run Breakdown (`runs/classify/neonatal_pain/`)

This directory stores the full training history, charts, and checkpoints from the 40-epoch run (`241.2s` total):

- **Training Progression (`results.csv`):**
  - **Epoch 1:** Started at **73.13%** validation accuracy (`train/loss = 1.0804`, `val/loss = 0.6618`).
  - **Epoch 17:** Crossed 90% accuracy (**91.56%**, `val/loss = 0.2719`).
  - **Epoch 36 (Peak):** Reached **96.06%** validation accuracy (`val/loss = 0.1535`), saved as `best.pt` (Ultralytics final validation reported `0.961` top-1 accuracy).
  - **Epoch 40 (Final):** Finished with `train/loss = 0.0597`, `val/loss = 0.1467`, and **95.69%** accuracy.
- **Files Inside `runs/classify/neonatal_pain/`:**
  - `weights/best.pt`, `weights/last.pt`, `weights/best.onnx` — Best validation PyTorch checkpoint, final epoch checkpoint, and ONNX export.
  - `results.csv` & `results.png` — Epoch-by-epoch training/validation metrics table and loss/accuracy plots.
  - `confusion_matrix.png` & `confusion_matrix_normalized.png` — Raw and normalized 4-class confusion matrices.
  - `train_batch0..2.jpg` & `train_batch3000..3002.jpg` — Sample augmented training image grids from the start of training and the final 10 epochs (`close_mosaic=10`).
  - `val_batch0..2_labels.jpg` & `val_batch0..2_pred.jpg` — Validation image grids comparing true labels vs. predicted labels.
  - `args.yaml` — Exact hyperparameter and environment configuration used for reproducibility.

---

## 7. Real-Time Monitoring & Caregiver Alerts

`realtime_facial_pain.py` runs `NeonatalPainMonitor` on webcam, video, or static image inputs:

1. **Face Mesh Cropping & Preprocessing:** Uses MediaPipe `FaceLandmarker` (`models/mediapipe/face_landmarker.task`) to detect 468+ facial landmarks, crop tightly around the face (`12%` padding, `85%` square center-crop fallback), convert to 3-channel grayscale, and resize to `224x224` (`NCHW float32` normalized to `[0, 1]`).
2. **15-Frame Rolling Smoother:** Averages class probabilities over the most recent `15` frames (`collections.deque(maxlen=15)`) and maps ONNX outputs via `models/model_meta.json`.
3. **Clinical Facial Cue Extraction:** Computes scale-normalized landmark ratios from Face Mesh points:
   - **Squeezed Eyes:** `eye_aspect_ratio < 0.21`
   - **Furrowed / Bulging Brow:** `inner_brow_ratio < 0.36` or `brow_eye_ratio < 0.16`
   - **Wide-Open Stretched Mouth:** `mouth_aspect_ratio > 0.32`, `mouth_height_ratio > 0.085`, or (`mouth_stretch_ratio > 0.44` and `mouth_aspect_ratio > 0.18`)
4. **Persistence-Gated JSON Alerts (`>= 2.5s`):** Resets the timer whenever smoothed predictions return to `No_Pain`. Only emits a `NEONATAL_PAIN_ALERT` JSON object when `Mild`, `Moderate`, or `Severe` persists continuously for `>= 2.5` seconds:

```json
{
  "timestamp_utc": "2026-12-10T15:51:56.187544+00:00",
  "alert_type": "NEONATAL_PAIN_ALERT",
  "severity": "Severe",
  "severity_id": 3,
  "confidence_pct": 98.91,
  "persisted_seconds": 2.5,
  "rolling_window_frames": 15,
  "probabilities": {
    "No_Pain": 0.0002,
    "Mild": 0.0006,
    "Moderate": 0.0101,
    "Severe": 0.9891
  },
  "clinical_cues": {
    "face_mesh_detected": true,
    "squeezed_eyes": true,
    "furrowed_brow": true,
    "wide_open_mouth": true,
    "landmark_metrics": {
      "eye_aspect_ratio": 0.08,
      "inner_brow_ratio": 0.332,
      "brow_eye_ratio": 0.242,
      "mouth_aspect_ratio": 0.456,
      "mouth_stretch_ratio": 0.386
    }
  },
  "caregiver_reason": "Severe pain detected continuously for 2.5s (98.9% confidence) with tightly squeezed eyes, furrowed/bulging brow, wide-open stretched mouth. Please check the infant for discomfort, positioning, feeding, or clinical distress."
}
```

---

## 8. Complete Project Files & Folders Guide

### Core Scripts
- `main.py` — Original setup script that standardized raw image filenames (`Mild_0001.jpg`, etc.) and created `dataset_labels.csv`.
- `prepare_dataset.py` — Validates all 8,000 raw images, performs the 80/20 split (`seed=42`), crops faces via MediaPipe `FaceDetector`, converts to 3-channel grayscale `224x224`, and writes `dataset/dataset_manifest.csv`.
- `train.py` — Trains `yolo11n-cls.pt` on RTX 5070 (`device=0`), copies `best.pt` to `models/neonatal_pain_best.pt`, exports `models/neonatal_pain_best.onnx` (`opset=12`), and writes `models/model_meta.json`.
- `generate_results_csv.py` — Evaluates `best.pt` across all 8,000 train/val images and creates `results/dataset_predictions_report.csv` and `results/class_summary_metrics.csv`.
- `realtime_facial_pain.py` — Real-time webcam/video/image inference script with MediaPipe `FaceLandmarker`, 15-frame probability smoothing, clinical cue detection, and 2.5s caregiver JSON alerts.
- `README.md` — Complete project documentation.

### Raw & Prepared Dataset Files
- `No_Pain/`, `Mild/`, `Moderate/`, `Severe/` — Raw dataset folders containing 2,000 images per class (8,000 total).
- `dataset_labels.csv` — Master index mapping all 8,000 raw files to class names and IDs (`0`–`3`).
- `dataset/train/` & `dataset/val/` — Preprocessed `224x224` 3-channel grayscale face-cropped images (`6,400` train / `1,600` val).
- `dataset/dataset_manifest.csv` — Maps every processed image back to its original filename, split, label, and whether MediaPipe detected a face or used center-crop fallback.
- `dataset/unreadable_files.log` — Log of skipped corrupt/unreadable images (`No unreadable files found.`).
- `dataset/train.cache` & `dataset/val.cache` — Ultralytics binary dataset scan caches generated during training.

### Models & Training Outputs
- `yolo11n-cls.pt` — Pretrained base YOLO11 nano classification weights.
- `runs/` — Ultralytics training output directory (`runs/classify/neonatal_pain/`).
- `models/neonatal_pain_best.pt` — Best PyTorch classification checkpoint (`best.pt`).
- `models/neonatal_pain_best.onnx` — Exported ONNX model (`opset=12`, `224x224`) used by `realtime_facial_pain.py`.
- `models/model_meta.json` — Model index mapping and canonical clinical label IDs.
- `models/mediapipe/blaze_face_short_range.tflite` — MediaPipe face detection model used by `prepare_dataset.py`.
- `models/mediapipe/face_landmarker.task` — MediaPipe Face Mesh landmark model used by `realtime_facial_pain.py`.

### Evaluation Reports & Environment
- `results/dataset_predictions_report.csv` — Per-image evaluation report for all 8,000 train/val images.
- `results/class_summary_metrics.csv` — Per-class and macro/weighted validation accuracy, precision, recall, F1-score, and confidence summary.
- `.venv/` — Isolated Python 3.11 virtual environment with CUDA 12.8 PyTorch and all dependencies.
- `__pycache__/` — Python bytecode cache directory.

---

## 9. How to Run Each Step

```powershell
# 1. Prepare face-cropped 224x224 grayscale dataset (80/20 split)
.\.venv\Scripts\python.exe prepare_dataset.py

# 2. Train YOLO11n-cls on RTX 5070 and export ONNX
.\.venv\Scripts\python.exe train.py

# 3. Generate CSV evaluation reports
.\.venv\Scripts\python.exe generate_results_csv.py

# 4. Run live webcam monitoring (press Q or Esc to quit)
.\.venv\Scripts\python.exe realtime_facial_pain.py --source 0

# Optional: Run headless on a video file or test a single image
.\.venv\Scripts\python.exe realtime_facial_pain.py --source path\to\video.mp4 --headless
.\.venv\Scripts\python.exe realtime_facial_pain.py --source Severe\Severe_0002.jpg
```

---

## 10. Known Notes & Runtime Behavior

- **ONNX Runtime Execution Provider:** `onnxruntime-gpu 1.32.0` looks for CUDA 13 (`cublasLt64_13.dll`) and cuDNN 9 on the system `PATH`. When a system-wide CUDA 13 Toolkit is not installed, `realtime_facial_pain.py` cleanly falls back to `CPUExecutionProvider` (still real-time capable for the 0.4 GFLOP YOLO11n-cls ONNX model).
- **Class Index Alignment:** Ultralytics sorts class directories alphabetically (`0: Mild, 1: Moderate, 2: No_Pain, 3: Severe`), whereas clinical severity IDs follow `No_Pain: 0, Mild: 1, Moderate: 2, Severe: 3`. Both `generate_results_csv.py` and `realtime_facial_pain.py` explicitly remap probabilities by class name using model metadata (`models/model_meta.json`).
