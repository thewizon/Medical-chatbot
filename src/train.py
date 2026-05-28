import torch

from pathlib import Path
from torch.utils.data import DataLoader

from monai.losses import DiceCELoss

from data.dataset import GliomaDataset
from data.train_split import get_splits

from models.unet_model import get_model

from config import BATCH_SIZE
from config import LEARNING_RATE
from config import EPOCHS


device = (
    torch.device("mps")
    if torch.backends.mps.is_available()
    else torch.device("cpu")
)

print("Device:", device)

train_patients, val_patients, _ = get_splits()

train_dataset = GliomaDataset(
    train_patients,
    train=True,
)

val_dataset = GliomaDataset(
    val_patients,
    train=False,
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
)

val_loader = DataLoader(
    val_dataset,
    batch_size=1,
    shuffle=False,
)

model = get_model().to(device)

model_path = Path("weights/best_model.pth")

if model_path.exists():
    model.load_state_dict(
        torch.load(
            model_path,
            map_location=device,
        )
    )
    print("Previous model loaded")

loss_fn = DiceCELoss(
    to_onehot_y=True,
    softmax=True,
)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=1e-5,
)

Path("weights").mkdir(exist_ok=True)

best_val_loss = float("inf")

for epoch in range(EPOCHS):

    model.train()

    train_loss = 0

    for batch in train_loader:

        image = batch["image"].float().to(device)
        mask = batch["mask"].long().to(device)

        optimizer.zero_grad()

        output = model(image)

        loss = loss_fn(
            output,
            mask,
        )

        loss.backward()

        optimizer.step()

        train_loss += loss.item()

    avg_train_loss = (
        train_loss / len(train_loader)
    )

    model.eval()

    val_loss = 0

    with torch.no_grad():

        for batch in val_loader:

            image = batch["image"].float().to(device)
            mask = batch["mask"].long().to(device)

            output = model(image)

            loss = loss_fn(
                output,
                mask,
            )

            val_loss += loss.item()

    avg_val_loss = (
        val_loss / len(val_loader)
    )

    if avg_val_loss < best_val_loss:

        best_val_loss = avg_val_loss

        torch.save(
            model.state_dict(),
            "weights/best_model.pth",
        )

        print(
            f"Model Saved "
            f"(Val Loss: {avg_val_loss:.4f})"
        )

    print(
        f"Epoch {epoch + 1}/{EPOCHS} | "
        f"Train Loss: {avg_train_loss:.4f} | "
        f"Val Loss: {avg_val_loss:.4f}"
    )

print()
print("Best Val Loss:", round(best_val_loss, 4))