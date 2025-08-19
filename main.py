import torch
from torch.utils.data import DataLoader
from torch import nn, optim
from model import SimpleUNet
from utils.dataset import DerainDataset
import os

# Device config
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# Load datasets
train_dataset = DerainDataset(
    rainy_dir="rainy_image_dataset/training/rainy_image",
    clear_dir="rainy_image_dataset/training/ground_truth"
)
test_dataset = DerainDataset(
    rainy_dir="rainy_image_dataset/testing/rainy_image",
    clear_dir="rainy_image_dataset/testing/ground_truth"
)

if len(train_dataset) == 0:
    raise ValueError("No training data found. Check the paths and ensure PNG images are in place.")
if len(test_dataset) == 0:
    raise ValueError("No testing data found. Check the paths and ensure PNG images are in place.")

train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=4, shuffle=False)

# Model
model = SimpleUNet().to(device)
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=1e-4)

# Training loop
for epoch in range(1, 6):  # 5 epochs
    model.train()
    total_loss = 0.0
    for rainy, clear in train_loader:
        rainy, clear = rainy.to(device), clear.to(device)
        output = model(rainy)
        loss = criterion(output, clear)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    print(f"[Epoch {epoch}] Train Loss: {total_loss / len(train_loader):.4f}")

    # Evaluation
    model.eval()
    val_loss = 0.0
    with torch.no_grad():
        for rainy, clear in test_loader:
            rainy, clear = rainy.to(device), clear.to(device)
            output = model(rainy)
            loss = criterion(output, clear)
            val_loss += loss.item()
    print(f"          Val Loss: {val_loss / len(test_loader):.4f}")

# Save model
torch.save(model.state_dict(), "derain_model.pth")
print("✅ Model saved as derain_model.pth")