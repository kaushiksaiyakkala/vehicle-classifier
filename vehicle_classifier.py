import torch
import torch.nn as nn
from torchvision import transforms
from torchvision.models import mobilenet_v3_small
from PIL import Image

CLASS_IDX = {
    0: "Bus",
    1: "Truck",
    2: "Car",
    3: "Bike",
    4: "None"
}

class VehicleClassifier:
    def __init__(self, model_path=None):
        self.device=torch.device("cpu")

        #Build the base model
        base_model= mobilenet_v3_small(weights=None)
        base_model.classifier[3] =nn.Linear(1024,len(CLASS_IDX))

        #Apply the quantization process to match saved quantized weights
        self.model= torch.quantization.quantize_dynamic(
            base_model,
            {nn.Linear, nn.Conv2d},
            dtype=torch.qint8
        )

        if model_path:
            self.model.load_state_dict(
                torch.load(model_path,map_location=self.device,weights_only=False)
            )

        self.model.to(self.device)
        
        
        self.model.eval()

        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])
        ])

    def predict(self, image_path: str) -> int:
        image= Image.open(image_path).convert("RGB")
        tensor =self.transform(image).unsqueeze(0).to(self.device)
        with torch.no_grad():
            outputs = self.model(tensor)
            _,predicted= torch.max(outputs, 1)
        
        return predicted.item()

if __name__ == "__main__":
    classifier = VehicleClassifier(model_path="student_model.pth")
    idx = classifier.predict("test_image.jpg")
    print(f"Predicted Class Index: {idx}, Label: {CLASS_IDX[idx]}")