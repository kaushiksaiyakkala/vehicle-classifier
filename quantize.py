import torch
import torch.nn as nn
from torchvision.models import mobilenet_v3_small
import os

MODEL_PATH     = "student_model.pth"
QUANTIZED_PATH = "student_model_quantized.pth"

# Load trained model
model = mobilenet_v3_small(weights=None)
model.classifier[3] = nn.Linear(1024, 5)
model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu", weights_only=True))
model.eval()

print(f"Original size: {os.path.getsize(MODEL_PATH)/(1024*1024):.2f} MB")

# Dynamic quantization — compresses Linear and Conv2d layers to int8
quantized = torch.quantization.quantize_dynamic(
    model,
    {nn.Linear, nn.Conv2d},
    dtype=torch.qint8
)

torch.save(quantized.state_dict(), QUANTIZED_PATH)
size = os.path.getsize(QUANTIZED_PATH) / (1024*1024)
print(f"Quantized size: {size:.2f} MB {'✓ under 5MB' if size < 5 else '✗ still over 5MB'}")
