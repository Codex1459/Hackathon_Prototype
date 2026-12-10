import csv
import os
from pathlib import Path

# Path to the directory containing Mild, Moderate, No_Pain, Severe folders
DATASET_DIR = Path(r"C:\hackthon_prototype_model")

# Valid image extensions to process
VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Target folders and numeric class IDs for model training
CLASSES = {"No_Pain": 0, "Mild": 1, "Moderate": 2, "Severe": 3}

csv_rows = [["filepath", "filename", "label_name", "label_id"]]

for folder_name, label_id in CLASSES.items():
    folder_path = DATASET_DIR / folder_name

    if not folder_path.exists():
        print(f"Skipping missing folder: {folder_name}")
        continue

    # Get all valid image files sorted consistently
    images = sorted([
        f
        for f in folder_path.iterdir()
        if f.is_file() and f.suffix.lower() in VALID_EXTENSIONS
    ])

    print(f"Processing '{folder_name}': found {len(images)} images...")

    # Step 1: Rename to temporary names first to avoid filename collisions
    temp_files = []
    for idx, img_path in enumerate(images, start=1):
        temp_name = folder_path / f"__temp_{idx:05d}{img_path.suffix.lower()}"
        img_path.rename(temp_name)
        temp_files.append(temp_name)

    # Step 2: Rename to clean, standardized format (e.g., Mild_0001.jpg)
    for idx, temp_path in enumerate(temp_files, start=1):
        new_filename = f"{folder_name}_{idx:04d}{temp_path.suffix}"
        new_path = folder_path / new_filename
        temp_path.rename(new_path)

        # Record for CSV
        csv_rows.append(
            [f"{folder_name}/{new_filename}", new_filename, folder_name, label_id]
        )

# Save master CSV file for training
csv_path = DATASET_DIR / "dataset_labels.csv"
with open(csv_path, mode="w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerows(csv_rows)

print(
    f"\nDone! Renamed {len(csv_rows) - 1} images and generated"
    " 'dataset_labels.csv'."
)