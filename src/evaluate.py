import torch
import numpy as np

from torch.utils.data import DataLoader

from monai.metrics import DiceMetric

from data.dataset import GliomaDataset
from data.train_split import get_splits

from models.unet_model import get_model


device = (
    torch.device("mps")
    if torch.backends.mps.is_available()
    else torch.device("cpu")
)

print("Device:", device)

_, _, test_patients = get_splits()

dataset = GliomaDataset(
    test_patients,
    train=False,
)

loader = DataLoader(
    dataset,
    batch_size=1,
    shuffle=False,
)

model = get_model()

model.load_state_dict(
    torch.load(
        "weights/best_model.pth",
        map_location=device,
    )
)

model = model.to(device)
model.eval()

dice_scores = []

with torch.no_grad():

    for batch in loader:

        image = batch["image"].float().to(device)

        mask = batch["mask"].long().to(device)

        output = model(image)

        prediction = torch.argmax(
            output,
            dim=1,
        )

        prediction = prediction.cpu().numpy()
        mask = mask.cpu().numpy()

        pred_binary = (prediction > 0)
        mask_binary = (mask > 0)

        intersection = np.sum(
            pred_binary * mask_binary
        )

        dice = (
            2.0 * intersection
        ) / (
            np.sum(pred_binary)
            + np.sum(mask_binary)
            + 1e-8
        )

        dice_scores.append(dice)

avg_dice = np.mean(dice_scores)

print()
print("Test Patients:", len(dice_scores))
print("Average Dice:", round(avg_dice, 4))