"""Prepare the neonatal facial pain dataset for YOLO11 classification training.

Scans the 4 raw class folders (No_Pain, Mild, Moderate, Severe), validates image
readability, performs a deterministic 80/20 train/val split (seed=42), detects
and tightly crops faces via MediaPipe FaceDetector (with a safe center-crop
fallback), converts to 3-channel grayscale, resizes to 224x224, and saves
standardized JPEGs plus a manifest CSV for downstream evaluation.
"""

from __future__ import annotations

import csv
import os
import random
import zipfile
from pathlib import Path

os.environ.setdefault("GLOG_minloglevel", "3")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

CLASSES = ("No_Pain", "Mild", "Moderate", "Severe")
CLASS_TO_ID = {name: idx for idx, name in enumerate(CLASSES)}
VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

SEED = 42
TRAIN_RATIO = 0.8
TARGET_SIZE = (224, 224)
FACE_PADDING_RATIO = 0.10

ROOT_DIR = Path(__file__).resolve().parent
RAW_ZIP_PATH = ROOT_DIR / "dataset_raw.zip"
OUT_DATASET_DIR = ROOT_DIR / "dataset"
FACE_DETECTOR_MODEL = ROOT_DIR / "models" / "mediapipe" / "blaze_face_short_range.tflite"
MANIFEST_PATH = OUT_DATASET_DIR / "dataset_manifest.csv"
UNREADABLE_LOG_PATH = OUT_DATASET_DIR / "unreadable_files.log"


def create_face_detector() -> vision.FaceDetector:
    """Create a reusable MediaPipe FaceDetector instance."""
    if not FACE_DETECTOR_MODEL.exists():
        raise FileNotFoundError(
            f"MediaPipe FaceDetector model not found at {FACE_DETECTOR_MODEL}"
        )
    options = vision.FaceDetectorOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(FACE_DETECTOR_MODEL)),
        min_detection_confidence=0.30,
    )
    return vision.FaceDetector.create_from_options(options)


def safe_center_crop(image_bgr: cv2.typing.MatLike) -> cv2.typing.MatLike:
    """Return a square center crop covering 85% of the shorter image dimension."""
    h, w = image_bgr.shape[:2]
    crop_side = max(1, int(min(h, w) * 0.85))
    y1 = max(0, (h - crop_side) // 2)
    x1 = max(0, (w - crop_side) // 2)
    return image_bgr[y1 : y1 + crop_side, x1 : x1 + crop_side]


def crop_face(
    image_bgr: cv2.typing.MatLike,
    detector: vision.FaceDetector,
) -> tuple[cv2.typing.MatLike, bool]:
    """Crop tightly around the primary detected face, or fall back to center crop."""
    h, w = image_bgr.shape[:2]
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = detector.detect(mp_image)

    if not result.detections:
        return safe_center_crop(image_bgr), False

    best_det = max(
        result.detections,
        key=lambda d: (d.categories[0].score if d.categories else 0.0),
    )
    bbox = best_det.bounding_box
    pad_x = int(bbox.width * FACE_PADDING_RATIO)
    pad_y = int(bbox.height * FACE_PADDING_RATIO)

    x1 = max(0, bbox.origin_x - pad_x)
    y1 = max(0, bbox.origin_y - pad_y)
    x2 = min(w, bbox.origin_x + bbox.width + pad_x)
    y2 = min(h, bbox.origin_y + bbox.height + pad_y)

    if (x2 - x1) < 16 or (y2 - y1) < 16:
        return safe_center_crop(image_bgr), False

    return image_bgr[y1:y2, x1:x2], True


def preprocess_image(
    image_bgr: cv2.typing.MatLike,
    detector: vision.FaceDetector,
) -> tuple[cv2.typing.MatLike, bool]:
    """Face-crop, convert BGR -> Gray -> 3-channel BGR, and resize to 224x224."""
    cropped, face_found = crop_face(image_bgr, detector)
    gray = cv2.cvtColor(cropped, cv2.COLOR_BGR2GRAY)
    gray_3ch = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    interp = cv2.INTER_AREA if min(gray_3ch.shape[:2]) >= TARGET_SIZE[0] else cv2.INTER_LINEAR
    resized = cv2.resize(gray_3ch, TARGET_SIZE, interpolation=interp)
    return resized, face_found


def ensure_raw_folders_extracted() -> None:
    """Extract dataset_raw.zip automatically if any raw class folder is missing."""
    missing = [cls for cls in CLASSES if not (ROOT_DIR / cls).exists()]
    if not missing:
        return
    if not RAW_ZIP_PATH.exists():
        raise FileNotFoundError(
            f"Missing class folders {missing} and {RAW_ZIP_PATH} was not found."
        )
    print(f"Missing raw folders {missing}; extracting {RAW_ZIP_PATH.name}...")
    with zipfile.ZipFile(RAW_ZIP_PATH, "r") as zf:
        zf.extractall(ROOT_DIR)
    print("Extraction complete.")


def collect_valid_images() -> tuple[dict[str, list[Path]], list[str]]:
    """Scan class folders, verify OpenCV readability, and log unreadable files."""
    ensure_raw_folders_extracted()
    valid_by_class: dict[str, list[Path]] = {}
    unreadable: list[str] = []

    for class_name in CLASSES:
        class_dir = ROOT_DIR / class_name
        if not class_dir.exists():
            raise FileNotFoundError(f"Expected class directory missing: {class_dir}")

        candidates = sorted(
            p
            for p in class_dir.iterdir()
            if p.is_file() and p.suffix.lower() in VALID_EXTENSIONS
        )

        valid_paths: list[Path] = []
        for img_path in candidates:
            img = cv2.imread(str(img_path))
            if img is None or img.size == 0:
                unreadable.append(str(img_path.relative_to(ROOT_DIR)))
                continue
            valid_paths.append(img_path)

        valid_by_class[class_name] = valid_paths
        print(f"Scanned {class_name:<8}: {len(valid_paths)} valid images")

    return valid_by_class, unreadable


def main() -> None:
    rng = random.Random(SEED)

    for split in ("train", "val"):
        for class_name in CLASSES:
            (OUT_DATASET_DIR / split / class_name).mkdir(parents=True, exist_ok=True)

    valid_by_class, unreadable = collect_valid_images()

    if unreadable:
        UNREADABLE_LOG_PATH.write_text("\n".join(unreadable) + "\n", encoding="utf-8")
        print(f"Logged {len(unreadable)} unreadable files to {UNREADABLE_LOG_PATH}")
    else:
        UNREADABLE_LOG_PATH.write_text("No unreadable files found.\n", encoding="utf-8")
        print("All scanned images are readable (0 skipped).")

    manifest_rows: list[list[str | int | bool]] = [
        [
            "image_id",
            "split",
            "original_filename",
            "original_filepath",
            "processed_filepath",
            "true_label",
            "true_label_id",
            "face_detected",
        ]
    ]

    total_processed = 0
    total_faces = 0
    total_fallbacks = 0

    with create_face_detector() as detector:
        for class_name in CLASSES:
            paths = valid_by_class[class_name]
            label_id = CLASS_TO_ID[class_name]

            # Deterministic 80/20 split per class using seed=42
            indices = list(range(len(paths)))
            rng.shuffle(indices)
            split_idx = int(len(indices) * TRAIN_RATIO)
            train_set = set(indices[:split_idx])

            for seq_num, orig_idx in enumerate(range(len(paths)), start=1):
                src_path = paths[orig_idx]
                split = "train" if orig_idx in train_set else "val"
                image_id = f"{class_name}_{seq_num:04d}"
                out_filename = f"{image_id}.jpg"
                out_path = OUT_DATASET_DIR / split / class_name / out_filename

                img_bgr = cv2.imread(str(src_path))
                if img_bgr is None:
                    continue

                processed, face_found = preprocess_image(img_bgr, detector)
                cv2.imwrite(str(out_path), processed, [cv2.IMWRITE_JPEG_QUALITY, 95])

                total_processed += 1
                if face_found:
                    total_faces += 1
                else:
                    total_fallbacks += 1

                manifest_rows.append(
                    [
                        image_id,
                        split,
                        src_path.name,
                        src_path.relative_to(ROOT_DIR).as_posix(),
                        out_path.relative_to(ROOT_DIR).as_posix(),
                        class_name,
                        label_id,
                        face_found,
                    ]
                )

                if total_processed % 1000 == 0:
                    print(
                        f"Processed {total_processed} images "
                        f"(face crops: {total_faces}, center-crop fallbacks: {total_fallbacks})"
                    )

    with open(MANIFEST_PATH, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(manifest_rows)

    print("\nDataset preparation complete:")
    print(f"  Total processed : {total_processed}")
    print(f"  Face detected   : {total_faces} ({100.0 * total_faces / max(1, total_processed):.2f}%)")
    print(f"  Center fallback : {total_fallbacks} ({100.0 * total_fallbacks / max(1, total_processed):.2f}%)")
    print(f"  Manifest saved  : {MANIFEST_PATH}")


if __name__ == "__main__":
    main()
