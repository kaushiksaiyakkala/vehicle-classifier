import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms, datasets
#from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights
import time

# -----------------------------
# Config
# -----------------------------
DATA_DIR  = "data"
SAVE_PATH = "student_model.pth"
NUM_CLASSES = 5
BATCH_SIZE  = 32 #64
EPOCHS      = 20 #25
LR          = 1e-4
IMG_SIZE    = 224

# -----------------------------
# Label Remapping
# ImageFolder assigns labels alphabetically:
#   bike=0, bus=1, car=2, none=3, truck=4
# Assignment requires:
#   Bus=0, Truck=1, Car=2, Bike=3, None=4
# -----------------------------
IMAGEFOLDER_TO_ASSIGNMENT = {
    0: 3,   # bike  -> Bike  (index 3)
    1: 0,   # bus   -> Bus   (index 0)
    2: 2,   # car   -> Car   (index 2)
    3: 4,   # none  -> None  (index 4)
    4: 1,   # truck -> Truck (index 1)
}
CLASS_IDX = {0: "Bus", 1: "Truck", 2: "Car", 3: "Bike", 4: "None"}

# -----------------------------
# Custom Dataset with Label Remapping
# -----------------------------
class RemappedDataset(Dataset):
    def __init__(self, root, transform=None):
        self.base  = datasets.ImageFolder(root, transform=transform)
        self.remap = IMAGEFOLDER_TO_ASSIGNMENT

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        image, label = self.base[idx]
        return image, self.remap[label]

# -----------------------------
# Transforms
# -----------------------------
train_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.3, hue=0.1),
    transforms.RandomGrayscale(p=0.05),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
    transforms.RandomErasing(p=0.3, scale=(0.02, 0.2)),
])

val_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

# -----------------------------
# REQUIRED on Windows - all execution inside this guard
# -----------------------------
if __name__ == '__main__':
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {DEVICE}")
    if DEVICE.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    train_dataset = RemappedDataset(os.path.join(DATA_DIR, "train"), transform=train_transform)
    val_dataset   = RemappedDataset(os.path.join(DATA_DIR, "val"),   transform=val_transform)
    # from torch.utils.data import Subset
    # train_dataset = Subset(RemappedDataset(os.path.join(DATA_DIR, "train"), transform=train_transform), range(500))
    # val_dataset   = Subset(RemappedDataset(os.path.join(DATA_DIR, "val"),   transform=val_transform), range(100))

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=0, pin_memory=True)
    val_loader   = DataLoader(val_dataset,   batch_size=BATCH_SIZE, shuffle=False,
                              num_workers=0, pin_memory=True)

    print(f"Train size: {len(train_dataset)} | Val size: {len(val_dataset)}")

    sample_imgs, sample_labels = next(iter(train_loader))
    print("Sample labels in first batch:", [CLASS_IDX[l.item()] for l in sample_labels[:8]])

    model = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1)
    model.classifier[3] = nn.Linear(1024, NUM_CLASSES)
    model = model.to(DEVICE)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-6)

    best_val_acc = 0.0

    for epoch in range(EPOCHS):
        start = time.time()

        model.train()
        train_loss, train_correct, train_total = 0.0, 0, 0

        for images, labels in train_loader:
            images = images.to(DEVICE, non_blocking=True)
            labels = labels.to(DEVICE, non_blocking=True)

            optimizer.zero_grad()
            outputs = model(images)
            loss    = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss    += loss.item()
            _, predicted   = torch.max(outputs, 1)
            train_correct += (predicted == labels).sum().item()
            train_total   += labels.size(0)

        scheduler.step()

        model.eval()
        val_correct, val_total = 0, 0

        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(DEVICE, non_blocking=True)
                labels = labels.to(DEVICE, non_blocking=True)
                outputs = model(images)
                _, predicted = torch.max(outputs, 1)
                val_correct += (predicted == labels).sum().item()
                val_total   += labels.size(0)

        train_acc = 100 * train_correct / train_total
        val_acc   = 100 * val_correct   / val_total
        avg_loss = train_loss / len(train_loader)
        elapsed = time.time() - start

        print(f"Epoch [{epoch+1:02d}/{EPOCHS}] | Loss: {avg_loss:.4f} | "
              f"Train: {train_acc:.2f}% | Val: {val_acc:.2f}% | {elapsed:.1f}s")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), SAVE_PATH)
            print(f"  --> Best model saved ({val_acc:.2f}%)")

    print(f"\nDone! Best val accuracy: {best_val_acc:.2f}%")

    size_mb = os.path.getsize(SAVE_PATH) / (1024 * 1024)
    print(f"Model file size: {size_mb:.2f} MB")
