import matplotlib.pyplot as plt
from matplotlib.widgets import Slider

from config import DATA_PATH
from config import PATIENT_ID
from data.data_loader import load_patient


patient_path = DATA_PATH / PATIENT_ID
data = load_patient(patient_path)

flair = data["flair"]
mask = data["mask"]

slice_index = flair.shape[2] // 2

fig, ax = plt.subplots(figsize=(7, 7))
plt.subplots_adjust(bottom=0.2)

img = ax.imshow(flair[:, :, slice_index], cmap="gray")
overlay = ax.imshow(mask[:, :, slice_index], cmap="jet", alpha=0.4)

ax.set_title(f"Slice {slice_index}")
ax.axis("off")

slider_ax = plt.axes([0.2, 0.05, 0.6, 0.03])

slider = Slider(
    slider_ax,
    "Slice",
    0,
    flair.shape[2] - 1,
    valinit=slice_index,
    valstep=1,
)

def update(val):
    idx = int(slider.val)

    img.set_data(flair[:, :, idx])
    overlay.set_data(mask[:, :, idx])

    ax.set_title(f"Slice {idx}")

    fig.canvas.draw_idle()

slider.on_changed(update)

plt.show()