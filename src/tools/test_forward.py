import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

project_root = Path(__file__).resolve().parent.parent

sys.path.append(str(project_root))

from data.dataset import GliomaDataset
from data.train_split import get_splits
from models.unet_model import get_model


device = (
    torch.device("mps")
    if torch.backends.mps.is_available()
    else torch.device("cpu")
)

print("Device:", device)

train_patients, _, _ = get_splits()

dataset = GliomaDataset(train_patients)

loader = DataLoader(
    dataset,
    batch_size=1,
    shuffle=False,
)

batch = next(iter(loader))

image = batch["image"].float()

print("Input Shape:", image.shape)

model = get_model()

model = model.to(device)

image = image.to(device)

with torch.no_grad():
    output = model(image)

print("Output Shape:", output.shape)