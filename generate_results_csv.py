"""Evaluate best.pt on train and val datasets and export judge-ready CSV reports.

Generates:
  1. results/dataset_predictions_report.csv (one row per image across train & val)
  2. results/class_summary_metrics.csv (per-class + macro/weighted average metrics)
"""

from __future__ import annotations

import csv
from pathlib import Path

import pandas as pd
import torch
from sklearn.metrics import precision_recall_fscore_support
from ultralytics import YOLO

ROOT_DIR = Path(__file__).resolve().parent
DATASET_DIR = ROOT_DIR / "dataset"
MANIFEST_PATH = DATASET_DIR / "dataset_manifest.csv"
RESULTS_DIR = ROOT_DIR / "results"

CANDIDATE_WEIGHTS = (
    ROOT_DIR / "runs" / "classify" / "neonatal_pain" / "weights" / "best.pt",
    ROOT_DIR / "models" / "neonatal_pain_best.pt",
)

CLINICAL_CLASSES = ("No_Pain", "Mild", "Moderate", "Severe")
CLINICAL_CLASS_TO_ID = {name: idx for idx, name in enumerate(CLINICAL_CLASSES)}


def resolve_best_weights() -> Path:
    """Return the first existing best.pt checkpoint path."""
    for path in CANDIDATE_WEIGHTS:
        if path.exists():
            return path
    raise FileNotFoundError(
        "Could not find best.pt in runs/classify/neonatal_pain/weights/best.pt "
        "or models/neonatal_pain_best.pt."
    )


def load_manifest_lookup() -> dict[str, dict[str, str]]:
    """Load dataset_manifest.csv keyed by processed_filepath."""
    if not MANIFEST_PATH.exists():
        return {}
    lookup: dict[str, dict[str, str]] = {}
    with open(MANIFEST_PATH, "r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            lookup[row["processed_filepath"]] = row
    return lookup


def collect_evaluation_items(
    manifest_lookup: dict[str, dict[str, str]],
) -> list[dict[str, str | int]]:
    """Gather all images across dataset/train and dataset/val in deterministic order."""
    items: list[dict[str, str | int]] = []
    for split in ("train", "val"):
        for class_name in CLINICAL_CLASSES:
            class_dir = DATASET_DIR / split / class_name
            if not class_dir.exists():
                continue
            for img_path in sorted(class_dir.glob("*.jpg")):
                rel_path = img_path.relative_to(ROOT_DIR).as_posix()
                meta = manifest_lookup.get(rel_path, {})
                items.append(
                    {
                        "image_id": meta.get("image_id", img_path.stem),
                        "split": split,
                        "original_filename": meta.get("original_filename", img_path.name),
                        "processed_filepath": rel_path,
                        "abs_path": str(img_path),
                        "true_label": class_name,
                        "true_label_id": CLINICAL_CLASS_TO_ID[class_name],
                    }
                )
    return items


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    weights_path = resolve_best_weights()
    device = 0 if torch.cuda.is_available() else "cpu"
    print(f"Evaluating checkpoint: {weights_path} on device={device}")

    model = YOLO(str(weights_path))
    model_names = {int(k): str(v) for k, v in model.names.items()}
    name_to_model_idx = {name: idx for idx, name in model_names.items()}

    for cls_name in CLINICAL_CLASSES:
        if cls_name not in name_to_model_idx:
            raise ValueError(f"Model classes {model_names} missing expected class '{cls_name}'")

    manifest_lookup = load_manifest_lookup()
    items = collect_evaluation_items(manifest_lookup)
    if not items:
        raise RuntimeError("No images found in dataset/train or dataset/val.")

    # Warm up CUDA kernels so first-image latency does not skew timings
    model.predict(source=str(items[0]["abs_path"]), imgsz=224, device=device, verbose=False)

    prediction_rows: list[dict[str, object]] = []
    total = len(items)

    for idx, item in enumerate(items, start=1):
        results = model.predict(
            source=str(item["abs_path"]),
            imgsz=224,
            device=device,
            verbose=False,
        )
        res = results[0]
        probs_tensor = res.probs.data.detach().cpu().tolist()
        prob_by_class = {
            cls_name: float(probs_tensor[name_to_model_idx[cls_name]])
            for cls_name in CLINICAL_CLASSES
        }

        pred_label = max(CLINICAL_CLASSES, key=lambda c: prob_by_class[c])
        pred_label_id = CLINICAL_CLASS_TO_ID[pred_label]
        max_prob = prob_by_class[pred_label]
        inference_ms = float(res.speed.get("inference", 0.0))

        prediction_rows.append(
            {
                "image_id": item["image_id"],
                "split": item["split"],
                "original_filename": item["original_filename"],
                "processed_filepath": item["processed_filepath"],
                "true_label": item["true_label"],
                "true_label_id": item["true_label_id"],
                "predicted_label": pred_label,
                "predicted_label_id": pred_label_id,
                "is_correct": bool(pred_label == item["true_label"]),
                "confidence_pct": round(max_prob * 100.0, 2),
                "prob_No_Pain": round(prob_by_class["No_Pain"], 4),
                "prob_Mild": round(prob_by_class["Mild"], 4),
                "prob_Moderate": round(prob_by_class["Moderate"], 4),
                "prob_Severe": round(prob_by_class["Severe"], 4),
                "inference_time_ms": round(inference_ms, 3),
            }
        )

        if idx % 1000 == 0 or idx == total:
            print(f"Evaluated {idx}/{total} images...")

    df = pd.DataFrame(prediction_rows)
    predictions_csv = RESULTS_DIR / "dataset_predictions_report.csv"
    df.to_csv(predictions_csv, index=False)

    val_df = df[df["split"] == "val"]
    train_df = df[df["split"] == "train"]

    y_true = val_df["true_label"].tolist()
    y_pred = val_df["predicted_label"].tolist()

    precisions, recalls, f1s, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=list(CLINICAL_CLASSES), zero_division=0
    )
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )

    summary_rows: list[dict[str, object]] = []
    for i, cls_name in enumerate(CLINICAL_CLASSES):
        cls_all = df[df["true_label"] == cls_name]
        cls_train = train_df[train_df["true_label"] == cls_name]
        cls_val = val_df[val_df["true_label"] == cls_name]
        val_count = int(len(cls_val))
        val_correct = int(cls_val["is_correct"].sum())
        val_acc = round(100.0 * val_correct / val_count, 2) if val_count else 0.0
        avg_conf = round(float(cls_val["confidence_pct"].mean()), 2) if val_count else 0.0

        summary_rows.append(
            {
                "class_name": cls_name,
                "total_images": int(len(cls_all)),
                "train_count": int(len(cls_train)),
                "val_count": val_count,
                "val_correct": val_correct,
                "val_accuracy_pct": val_acc,
                "precision": round(float(precisions[i]), 4),
                "recall": round(float(recalls[i]), 4),
                "f1_score": round(float(f1s[i]), 4),
                "avg_confidence_pct": avg_conf,
            }
        )

    total_val = int(len(val_df))
    total_val_correct = int(val_df["is_correct"].sum())
    overall_val_acc = round(100.0 * total_val_correct / total_val, 2) if total_val else 0.0
    overall_avg_conf = round(float(val_df["confidence_pct"].mean()), 2) if total_val else 0.0

    for avg_name, p_val, r_val, f1_val in (
        ("macro_avg", macro_p, macro_r, macro_f1),
        ("weighted_avg", weighted_p, weighted_r, weighted_f1),
    ):
        summary_rows.append(
            {
                "class_name": avg_name,
                "total_images": int(len(df)),
                "train_count": int(len(train_df)),
                "val_count": total_val,
                "val_correct": total_val_correct,
                "val_accuracy_pct": overall_val_acc,
                "precision": round(float(p_val), 4),
                "recall": round(float(r_val), 4),
                "f1_score": round(float(f1_val), 4),
                "avg_confidence_pct": overall_avg_conf,
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    summary_csv = RESULTS_DIR / "class_summary_metrics.csv"
    summary_df.to_csv(summary_csv, index=False)

    avg_inference_ms = float(df["inference_time_ms"].mean())
    val_avg_inference_ms = float(val_df["inference_time_ms"].mean())

    print("\n" + "=" * 92)
    print("NEONATAL FACIAL PAIN EVALUATION SUMMARY (Validation Split + Full Dataset)")
    print("=" * 92)
    print(summary_df.to_string(index=False))
    print("-" * 92)
    print(f"Overall Validation Accuracy : {overall_val_acc:.2f}% ({total_val_correct}/{total_val})")
    print(f"Macro F1-Score              : {macro_f1:.4f}")
    print(f"Weighted F1-Score           : {weighted_f1:.4f}")
    print(f"Average Inference Speed     : {avg_inference_ms:.3f} ms/frame (val: {val_avg_inference_ms:.3f} ms/frame)")
    print(f"Saved Predictions CSV       : {predictions_csv}")
    print(f"Saved Class Summary CSV     : {summary_csv}")
    print("=" * 92)


if __name__ == "__main__":
    main()
