import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

# Paths

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "shards"

# Defining classes and depth perception distance
SELECTED_CLASSES = ["a", "b", "l", "v", "f", "y", "d"]
DEPTH_SLICE_MM = 100


def create_class_mapping(out_dir):
    """Generate a dictionary mapping gesture names to numeric labels."""
    mapping = {gesture: idx for idx, gesture in enumerate(SELECTED_CLASSES)}
    with open(out_dir / "class_mapping.json", "w") as f:
        json.dump(mapping, f)
    return mapping


def process_depth_image(img_path):
    """Reads depth 16-bit, applies median blur and cuts 10cm slice for hand recognition"""
    img = cv2.imread(str(img_path), -1)  # -1 flag reads real 16-bit data
    if img is None:
        return None

    # Mild blur to reduce noise at the edges
    img_filtered = cv2.medianBlur(img, 3)

    # Closest point recognition (ignoring invalid points - 0)
    valid_pixels = img_filtered[img_filtered > 0]
    if len(valid_pixels) == 0:
        return None
    min_depth = np.min(valid_pixels)

    # Cutoff definition
    max_depth = min_depth + DEPTH_SLICE_MM

    # Keep only pixels in the range [min_depth, max_depth]
    mask = (img_filtered >= min_depth) & (img_filtered <= max_depth)

    # Final image: background = 0, hand retains original values
    final_img = np.zeros_like(img_filtered)
    final_img[mask] = img_filtered[mask]

    # Resize without interpolating depth values
    final_resized = cv2.resize(
        final_img, (128, 128), interpolation=cv2.INTER_NEAREST
    )
    return final_resized


def build_shards(out_dir=PROCESSED_DIR):
    if not RAW_DIR.exists():
        raise FileNotFoundError(
            f"Raw data directory not found at {RAW_DIR}. Run split_dataset.py first."
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    class_mapping = create_class_mapping(out_dir)

    print(f"Selected training classes: {SELECTED_CLASSES}")
    print(f"Data mapping saved in {out_dir / 'class_mapping.json'}")

    # Process each split separately
    for split in ["train", "val", "test"]:
        split_dir = RAW_DIR / split
        if not split_dir.exists():
            continue
        print(f"\nProcessing split {split}...")

        data_arrays = []
        label_arrays = []

        for gesture in SELECTED_CLASSES:
            gesture_dir = split_dir / gesture
            if not gesture_dir.exists():
                continue

            label_idx = class_mapping[gesture]
            depth_files = list(gesture_dir.glob("*_depth_*.png"))

            for file_path in tqdm(depth_files, desc=f"Class '{gesture}'"):
                processed_img = process_depth_image(file_path)
                if processed_img is not None:
                    # Add channel dimension: [C, H, W] = [1, 128, 128]
                    img_tensor = np.expand_dims(processed_img, axis=0)
                    data_arrays.append(img_tensor)
                    label_arrays.append(label_idx)

        if data_arrays:
            np.save(
                out_dir / f"{split}_data.npy",
                np.array(data_arrays, dtype=np.uint16),
            )
            np.save(
                out_dir / f"{split}_labels.npy",
                np.array(label_arrays, dtype=np.uint16),
            )
            print(f"Saved {len(data_arrays)} samples to {split}_data.npy")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out-dir", type=Path, default=PROCESSED_DIR, help="where to write the .npy files"
    )
    build_shards(parser.parse_args().out_dir)