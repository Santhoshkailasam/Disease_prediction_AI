import os
import torch
from torch import nn, optim
from torchvision import transforms, datasets, models
from torch.utils.data import DataLoader
from tqdm import tqdm
import json

# -------------------------
# BRINJAL TRAINING SETTINGS
# -------------------------

DATA_DIR = r"K:\agri-ai\dataset\brinjal"     # your brinjal dataset folder
MODEL_OUT = r"K:\agri-ai\backend\brinjal_model.pth"
MAPPING_OUT = r"K:\agri-ai\backend\brinjal_mapping.json"

BATCH = 16
EPOCHS = 6
LR = 0.0001

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Training on:", device)

# -------------------------
# TRANSFORMS (AUGMENTATION)
# -------------------------

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# -------------------------
# LOAD DATASET
# -------------------------

dataset = datasets.ImageFolder(DATA_DIR, transform=transform)
loader = DataLoader(dataset, batch_size=BATCH, shuffle=True)

num_classes = len(dataset.classes)
print("Brinjal Classes Detected:", num_classes)
print("Class Names:", dataset.classes)

# -------------------------
# LOAD MODEL (EfficientNet)
# -------------------------

model = models.efficientnet_b0(weights="IMAGENET1K_V1")
model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
model = model.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LR)

# -------------------------
# TRAINING LOOP
# -------------------------

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0

    print(f"Epoch {epoch+1}/{EPOCHS}")
    for imgs, labels in tqdm(loader):
        imgs, labels = imgs.to(device), labels.to(device)

        optimizer.zero_grad()
        preds = model(imgs)
        loss = criterion(preds, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(f"LOSS: {total_loss/len(loader):.4f}")

# -------------------------
# SAVE MODEL + MAPPING
# -------------------------

os.makedirs(os.path.dirname(MODEL_OUT), exist_ok=True)

torch.save(model.state_dict(), MODEL_OUT)
print("Brinjal Model saved →", MODEL_OUT)

mapping = {i: cls for i, cls in enumerate(dataset.classes)}

with open(MAPPING_OUT, "w") as f:
    json.dump(mapping, f, indent=4)

print("Brinjal Class mapping saved →", MAPPING_OUT)
