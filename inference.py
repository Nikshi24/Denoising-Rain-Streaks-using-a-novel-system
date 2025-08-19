import os
import torch
from torchvision import transforms
from PIL import Image
import matplotlib.pyplot as plt

from model import SimpleUNet  # make sure model.py is in the same folder

# 1. Paths
INPUT_PATH  = "custom_inputs/my_rainy_image2.jpg"
OUTPUT_DIR  = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)
OUTPUT_PATH = os.path.join(OUTPUT_DIR, "my_rainy_image_denoised.png")

# 2. Device & Model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model  = SimpleUNet().to(device)
model.load_state_dict(torch.load("derain_model.pth", map_location=device))
model.eval()

# 3. Load & Preprocess
img = Image.open(INPUT_PATH).convert("RGB")
preproc = transforms.Compose([
    transforms.Resize((256, 256)),  # same size you trained on
    transforms.ToTensor()
])
inp = preproc(img).unsqueeze(0).to(device)

# 4. Inference
with torch.no_grad():
    out = model(inp)
out_img = out.squeeze(0).cpu().permute(1,2,0).clamp(0,1).numpy()

# 5. Save & Display
# Save as PNG
from PIL import Image as PILImage
PILImage.fromarray((out_img*255).astype('uint8')).save(OUTPUT_PATH)
print(f"Denoised image saved to {OUTPUT_PATH}")

# Show side-by-side
plt.figure(figsize=(8,4))
plt.subplot(1,2,1)
plt.title("Input Rainy")
plt.imshow(img.resize((256,256)))
plt.axis("off")
plt.subplot(1,2,2)
plt.title("Denoised")
plt.imshow(out_img)
plt.axis("off")
plt.tight_layout()
plt.show()
