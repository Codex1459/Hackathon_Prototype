"""Train YOLO11n-cls on the prepared neonatal facial pain dataset and export ONNX.

Trains yolo11n-cls.pt on RTX 5070 (device=0) with FP16 mixed precision (amp=True),
imgsz=224, batch=64, epochs=40, and patience=10, then exports best.pt to
models/neonatal_pain_best.onnx (opset=12, imgsz=224) and saves metadata.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import torch
from ultralytics import YOLO

ROOT_DIR = Path(__file__).resolve().parent
DATASET_DIR = ROOT_DIR / "dataset"
MODELS_DIR = ROOT_DIR / "models"
RUNS_PROJECT = ROOT_DIR / "runs" / "classify"
RUN_NAME = "neonatal_pain"

CLINICAL_CLASS_TO_ID = {
    "No_Pain": 0,
    "Mild": 1,
    "Moderate": 2,
    "Severe": 3,
}


def verify_gpu() -> str:
    """Ensure CUDA is available and return the primary GPU device name."""
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is not available. Refusing to train on CPU; verify RTX 5070 PyTorch CUDA setup."
        )
    device_name = torch.cuda.get_device_name(0)
    cap = torch.cuda.get_device_capability(0)
    print(f"Using GPU device 0: {device_name} (compute capability sm_{cap[0]}{cap[1]})")
    return device_name


def main() -> None:
    if not (DATASET_DIR / "train").exists() or not (DATASET_DIR / "val").exists():
        raise FileNotFoundError(
            f"Prepared dataset not found under {DATASET_DIR}. Run prepare_dataset.py first."
        )

    verify_gpu()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    model = YOLO("yolo11n-cls.pt")
    train_results = model.train(
        data=str(DATASET_DIR),
        imgsz=224,
        epochs=40,
        batch=64,
        device=0,
        amp=True,
        patience=10,
        workers=4,
        seed=42,
        project=str(RUNS_PROJECT),
        name=RUN_NAME,
        exist_ok=True,
        plots=True,
    )

    save_dir = Path(train_results.save_dir)
    best_pt = save_dir / "weights" / "best.pt"
    if not best_pt.exists():
        raise FileNotFoundError(f"Expected best checkpoint not found at {best_pt}")

    best_pt_copy = MODELS_DIR / "neonatal_pain_best.pt"
    shutil.copy2(best_pt, best_pt_copy)
    print(f"Best checkpoint saved: {best_pt} (copied to {best_pt_copy})")

    best_model = YOLO(str(best_pt))
    exported_path = Path(
        best_model.export(
            format="onnx",
            imgsz=224,
            opset=12,
            simplify=False,
        )
    )

    target_onnx = MODELS_DIR / "neonatal_pain_best.onnx"
    if exported_path.resolve() != target_onnx.resolve():
        shutil.copy2(exported_path, target_onnx)

    model_names = {int(k): str(v) for k, v in best_model.names.items()}
    meta = {
        "best_pt_path": best_pt.relative_to(ROOT_DIR).as_posix(),
        "best_pt_copy_path": best_pt_copy.relative_to(ROOT_DIR).as_posix(),
        "onnx_path": target_onnx.relative_to(ROOT_DIR).as_posix(),
        "imgsz": 224,
        "opset": 12,
        "model_idx_to_name": model_names,
        "clinical_class_to_id": CLINICAL_CLASS_TO_ID,
    }
    meta_path = MODELS_DIR / "model_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(f"ONNX model exported : {target_onnx}")
    print(f"Model index mapping : {model_names}")
    print(f"Metadata saved      : {meta_path}")


if __name__ == "__main__":
    main()
