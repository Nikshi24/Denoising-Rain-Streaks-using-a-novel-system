# visualize.py
import torch
import matplotlib.pyplot as plt
from model import SimpleUNet
from utils.dataset import DerainDataset
from torchvision.utils import make_grid
import os

# Load model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = SimpleUNet().to(device)
model.load_state_dict(torch.load("derain_model.pth", map_location=device))
model.eval()

# Load test dataset
test_dataset = DerainDataset(
    rainy_dir="rainy_image_dataset/testing/rainy_image",
    clear_dir="rainy_image_dataset/testing/ground_truth"
)

# Pick one test sample
idx = 5  # change index to visualize different examples
rainy, clear = test_dataset[idx]

rainy_input = rainy.unsqueeze(0).to(device)  # add batch dimension

with torch.no_grad():
    predicted = model(rainy_input).squeeze(0).cpu()

# Plotting
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
axes[0].imshow(rainy.permute(1, 2, 0))
axes[0].set_title("Rainy Input")
axes[0].axis("off")

axes[1].imshow(predicted.permute(1, 2, 0).clamp(0, 1))
axes[1].set_title("Denoised Output")
axes[1].axis("off")

axes[2].imshow(clear.permute(1, 2, 0))
axes[2].set_title("Ground Truth")
axes[2].axis("off")

plt.tight_layout()
plt.show()
