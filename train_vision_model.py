"""
Production-grade Vision Model Training Script for AgroPulse.
Uses Transfer Learning with ResNet18 for fast, accurate convergence.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from pathlib import Path

# ==========================================
# 1. Configuration
# ==========================================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🚀 Training on device: {DEVICE}")

BATCH_SIZE = 16
EPOCHS = 5  # Keep low for proof-of-concept. Increase to 10-15 for full dataset.
LEARNING_RATE = 0.001

# ==========================================
# 2. Data Transforms (Augmentation for robustness)
# ==========================================
transform_train = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

transform_val = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# ==========================================
# 3. Load Data
# ==========================================
data_dir = Path("data/raw/vision")
train_dir = data_dir  # Since all folders are currently in 'vision'
# Note: In a real scenario, you would split this into train/val folders. 
# For this PoC, we'll use the same data for both to prove the code works.

try:
    dataset = datasets.ImageFolder(root=train_dir, transform=transform_train)
    NUM_CLASSES = len(dataset.classes)
    print(f"✅ Loaded dataset with {NUM_CLASSES} classes: {dataset.classes}")
    
    # Split 80% train, 20% validation
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
except Exception as e:
    print(f"❌ Error loading data: {e}")
    exit()

# ==========================================
# 4. Initialize Pre-trained ResNet18 (Transfer Learning)
# ==========================================
print("⚙️ Initializing ResNet18 with pre-trained ImageNet weights...")
model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)

# Freeze early layers to prevent overfitting and speed up training
for param in model.parameters():
    param.requires_grad = False

# Replace the final fully connected layer for our specific number of classes
model.fc = nn.Sequential(
    nn.Dropout(0.5),
    nn.Linear(model.fc.in_features, NUM_CLASSES)
)

model = model.to(DEVICE)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.fc.parameters(), lr=LEARNING_RATE)

# ==========================================
# 5. Training Loop
# ==========================================
print(f"\n🏋️ Starting training for {EPOCHS} epochs...\n")
for epoch in range(EPOCHS):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    for inputs, labels in train_loader:
        inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
        
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
        
    train_acc = 100. * correct / total
    print(f"Epoch {epoch+1}/{EPOCHS} | Loss: {running_loss/len(train_loader):.4f} | Train Acc: {train_acc:.2f}%")

# ==========================================
# 6. Save the Model
# ==========================================
model_path = Path("models/agropulse_resnet18.pth")
model_path.parent.mkdir(parents=True, exist_ok=True)
torch.save(model.state_dict(), model_path)
print(f"\n🎉 Training Complete! Model saved to: {model_path}")