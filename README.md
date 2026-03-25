# Vehicle Image Classifier

A lightweight CNN-based vehicle classifier built with MobileNetV3-Small and transfer learning. Classifies street images into 5 categories under a strict 5 MB model size constraint.

## Classes

| Index | Class |
|-------|-------|
| 0 | Bus |
| 1 | Truck |
| 2 | Car |
| 3 | Bike |
| 4 | None |

## Model

- **Architecture**: MobileNetV3-Small (pretrained on ImageNet)
- **Training**: Gradual unfreezing — 5 epochs frozen backbone + 20 epochs full fine-tuning
- **Model size**: 4.24 MB (int8 quantized)
- **Validation accuracy**: 93.84%
- **Inference**: CPU only

## Project Structure

```
vehicle-classifier/
├── vehicle_classifier.py    # Inference class (used by grader)
├── train.py                 # Training script
├── prepare_dataset.py       # Dataset sampling and splitting
├── evaluate.py              # Evaluation on labeled dataset
├── quantize.py              # Model quantization
├── requirements.txt         # Dependencies
└── README.md
```

## Setup

```bash
# Clone the repo
git clone https://github.com/yourusername/vehicle-classifier.git
cd vehicle-classifier

# Create virtual environment
python -m venv venv
venv\Scripts\activate  # Windows
# source venv/bin/activate  # Linux/Mac

# Install dependencies
pip install -r requirements.txt
```

## Dataset Preparation

Organize your dataset in the following structure:
```
dataset_final/
└── train/
    ├── bus/
    ├── truck/
    ├── car/
    ├── bike/
    └── none/
```

Then run:
```bash
python prepare_dataset.py
```

This samples images per class and splits into `data/train/` and `data/val/`.

## Training

```bash
python train.py
```

Training uses a two-phase gradual unfreezing strategy:
- **Phase 1** (5 epochs): Backbone frozen, only classifier head trains
- **Phase 2** (20 epochs): All layers fine-tuned with small learning rate

Best model is saved as `student_model.pth`.

## Quantization

To compress the model under 5 MB:
```bash
python quantize.py
```

## Evaluation

```bash
python evaluate.py
```

Point `TEST_DIR` in `evaluate.py` to your labeled test dataset folder.

## Inference

```python
from vehicle_classifier import VehicleClassifier

classifier = VehicleClassifier(model_path="student_model.pth")
idx = classifier.predict("image.jpg")
print(idx)  # returns 0-4
```
