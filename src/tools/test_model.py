import sys
from pathlib import Path

import torch

project_root = Path(__file__).resolve().parent.parent

sys.path.append(str(project_root))

from models.unet_model import get_model


model = get_model()

print(model)

total_params = sum(
    p.numel() for p in model.parameters()
)

print()
print(f"Parameters: {total_params:,}")