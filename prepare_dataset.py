import os
import random
import shutil
from pathlib import Path

# -----------------------------
# Config
# -----------------------------
SOURCE_DIR = "dataset_final/train"  # folders are inside dataset_final/train/
OUTPUT_DIR = "data"                 # output folder for train/val
SEED       = 123

# Lowercase to match your actual folder names (bus, truck, car, bike, none)
CLASS_CONFIG = {
    "bus":   {"total": 10000, "val": 1500},   # train = 8500
    "bike":  {"total": 10000, "val": 1500},   # train = 8500
    "truck": {"total": 12000, "val": 2000},   # train = 10000
    "car":   {"total": 11000, "val": 1500},   # train = 10000
    "none":  {"total": 12000, "val": 2000},   # train = 10000
}

CLASS_NAMES = list(CLASS_CONFIG.keys())

random.seed(SEED)

def prepare_dataset():
    for cls in CLASS_NAMES:
        src = Path(SOURCE_DIR) / cls
        if not src.exists():
            print(f"WARNING: {src} not found, skipping...")
            continue

        # Gather all images
        all_images = [
            f for f in src.iterdir()
            if f.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        ]

        print(f"{cls}: found {len(all_images)} images", end="")

        cfg   = CLASS_CONFIG[cls]
        total = cfg["total"]
        n_val = cfg["val"]

        # Sample total (or all if fewer available)
        n = min(total, len(all_images))
        sampled = random.sample(all_images, n)
        print(f" → sampling {n}")

        # Fixed val size (or proportional if we got fewer than expected)
        if n < total:
            n_val = int(n * (n_val / total))

        val_images   = sampled[:n_val]
        train_images = sampled[n_val:]

        for split, images in [("train", train_images), ("val", val_images)]:
            dest = Path(OUTPUT_DIR) / split / cls
            dest.mkdir(parents=True, exist_ok=True)
            for img_path in images:
                shutil.copy2(img_path, dest / img_path.name)

        print(f"  train: {len(train_images)}, val: {len(val_images)}")

    print("\nDataset prepared successfully!")
    print(f"Output at: {OUTPUT_DIR}/")

if __name__ == "__main__":
    prepare_dataset()
