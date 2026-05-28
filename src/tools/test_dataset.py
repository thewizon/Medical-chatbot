import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent

sys.path.append(str(project_root))

from data.dataset import GliomaDataset
from data.train_split import get_splits


train_patients, _, _ = get_splits()

dataset = GliomaDataset(train_patients)

sample = dataset[0]

print("Image shape:", sample["image"].shape)
print("Mask shape:", sample["mask"].shape)

import numpy as np

print("Mask labels:", np.unique(sample["mask"]))
print("Label count:", len(np.unique(sample["mask"])))
for i in range(5):

    sample = dataset[i]

    labels, counts = np.unique(
        sample["mask"],
        return_counts=True
    )

    print(f"\nPatient {i}")

    for l, c in zip(labels, counts):
        print(l, c)