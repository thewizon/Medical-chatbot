import sys
from pathlib import Path

import torch
import numpy as np
import matplotlib.pyplot as plt

project_root = Path(__file__).resolve().parent

sys.path.append(str(project_root))

from data.dataset import GliomaDataset
from models.unet_model import get_model
from config import DATA_PATH


device = (
    torch.device("mps")
    if torch.backends.mps.is_available()
    else torch.device("cpu")
)

print("Device:", device)

patient_path = DATA_PATH / "BT0001"

dataset = GliomaDataset(
    [patient_path],
    train=False,
)

sample = dataset[0]

image = sample["image"]
mask = sample["mask"]

image_tensor = image.unsqueeze(0).float().to(device)

model = get_model()

model.load_state_dict(
    torch.load(
        "weights/best_model.pth",
        map_location=device,
    )
)

model = model.to(device)
model.eval()

with torch.no_grad():

    output = model(image_tensor)

prediction = torch.argmax(
    output,
    dim=1,
).squeeze().cpu().numpy()

flair = image[3]

tumor_pixels = []

for i in range(mask.shape[-1]):
    tumor_pixels.append(
        np.sum(mask[0, :, :, i] > 0)
    )

slice_idx = np.argmax(tumor_pixels)

print("Best Slice:", slice_idx)

plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
plt.imshow(
    flair[:, :, slice_idx],
    cmap="gray",
)
plt.title("MRI")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(
    mask[0, :, :, slice_idx]
)
plt.title("Ground Truth")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.imshow(
    prediction[:, :, slice_idx]
)
plt.title("Prediction")
plt.axis("off")

plt.tight_layout()

Path("outputs").mkdir(exist_ok=True)

plt.savefig(
    "outputs/prediction.png",
    bbox_inches="tight",
)

plt.show()

print("Saved: outputs/prediction.png")
print("Prediction Labels:", np.unique(prediction))