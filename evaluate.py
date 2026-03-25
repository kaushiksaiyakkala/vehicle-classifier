import os
import sys
from pathlib import Path
from collections import defaultdict

sys.path.append(r"C:\Users\kaush\Downloads\SEM 4\Computer Vision\Memory_Constrained_Image_Classification_Assignment_2")

from vehicle_classifier import VehicleClassifier

# -----------------------------
# Config — update these
# -----------------------------
MODEL_PATH   = "student_model.pth"
TEST_DIR     = "test_unused"
WRONG_OUTPUT = "wrong_predictions.txt"

FOLDER_TO_IDX = {
    "bus":   0,
    "truck": 1,
    "car":   2,
    "bike":  3,
    "none":  4,
}

CLASS_IDX = {0: "Bus", 1: "Truck", 2: "Car", 3: "Bike", 4: "None"}
IMG_EXTS  = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# -----------------------------
# Evaluate
# -----------------------------
if __name__ == "__main__":
    classifier = VehicleClassifier(model_path=MODEL_PATH)

    correct_per_class = defaultdict(int)
    total_per_class   = defaultdict(int)
    wrong_examples    = []

    for folder_name, true_idx in FOLDER_TO_IDX.items():
        folder = Path(TEST_DIR) / folder_name
        if not folder.exists():
            print(f"WARNING: {folder} not found, skipping...")
            continue

        images = [f for f in folder.iterdir() if f.suffix.lower() in IMG_EXTS]
        print(f"Testing {folder_name}: {len(images)} images...", end=" ", flush=True)

        for img_path in images:
            try:
                pred_idx = classifier.predict(str(img_path))
                total_per_class[true_idx] += 1
                if pred_idx == true_idx:
                    correct_per_class[true_idx] += 1
                else:
                    wrong_examples.append((str(img_path), CLASS_IDX[true_idx], CLASS_IDX[pred_idx]))
            except Exception as e:
                print(f"\n  Skipping {img_path.name}: {e}")

        acc = 100 * correct_per_class[true_idx] / max(total_per_class[true_idx], 1)
        print(f"Acc: {acc:.2f}%")

    # -----------------------------
    # Summary
    # -----------------------------
    total_correct = sum(correct_per_class.values())
    total_images  = sum(total_per_class.values())
    overall_acc   = 100 * total_correct / max(total_images, 1)

    print("\n" + "="*50)
    print("PER-CLASS ACCURACY")
    print("="*50)
    for idx, name in CLASS_IDX.items():
        c = correct_per_class[idx]
        t = total_per_class[idx]
        if t > 0:
            print(f"  {name:<6}: {c:>4}/{t:>4} = {100*c/t:.2f}%")

    print("="*50)
    print(f"  OVERALL: {total_correct}/{total_images} = {overall_acc:.2f}%")
    print("="*50)

    # -----------------------------
    # Export wrong predictions sorted by true class
    # -----------------------------
    if wrong_examples:
        print(f"\nSample wrong predictions (first 10):")
        for path, true, pred in wrong_examples[:10]:
            print(f"  True: {true:<6} | Predicted: {pred:<6} | {Path(path).name}")

        # Sort by true class name
        wrong_examples.sort(key=lambda x: x[1])

        with open(WRONG_OUTPUT, "w") as f:
            f.write(f"WRONG PREDICTIONS — sorted by true class\n")
            f.write(f"Total wrong: {len(wrong_examples)}/{total_images} ({100*len(wrong_examples)/total_images:.2f}%)\n")
            f.write("="*70 + "\n")

            current_class = None
            for path, true, pred in wrong_examples:
                if true != current_class:
                    current_class = true
                    count = sum(1 for _, t, _ in wrong_examples if t == true)
                    f.write(f"\n[{true}] — {count} wrong\n")
                    f.write("-"*50 + "\n")
                f.write(f"  Predicted: {pred:<6} | {Path(path).name}\n")

        print(f"\nWrong predictions saved to: {WRONG_OUTPUT}")
    else:
        print("\nNo wrong predictions!")
