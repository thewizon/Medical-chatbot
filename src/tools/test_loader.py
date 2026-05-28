import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

project_root = Path(__file__).resolve().parent.parent

sys.path.append(str(project_root))

from data.dataset import GliomaDataset
from data.train_split import get_splits


train_patients, _, _ = get_splits()

dataset = GliomaDataset(train_patients)

loader = DataLoader(
    dataset,
    batch_size=1,
    shuffle=True,
)

batch = next(iter(loader))

print("Image shape:", batch["image"].shape)
print("Mask shape:", batch["mask"].shape)

print("Image dtype:", batch["image"].dtype)
print("Mask dtype:", batch["mask"].dtype)