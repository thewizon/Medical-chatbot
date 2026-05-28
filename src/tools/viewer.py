import matplotlib.pyplot as plt

from config import DATA_PATH
from config import PATIENT_ID
from data.data_loader import load_patient


def get_tumor_slice(mask):
    tumor_slices = []

    for i in range(mask.shape[2]):
        if mask[:, :, i].max() > 0:
            tumor_slices.append(i)

    if not tumor_slices:
        return mask.shape[2] // 2

    return tumor_slices[len(tumor_slices) // 2]


def main():
    patient_path = DATA_PATH / PATIENT_ID

    data = load_patient(patient_path)

    flair = data["flair"]
    mask = data["mask"]

    print(f"FLAIR shape: {flair.shape}")
    print(f"MASK shape: {mask.shape}")

    slice_index = get_tumor_slice(mask)

    print(f"Displaying slice: {slice_index}")

    slice_img = flair[:, :, slice_index]
    slice_mask = mask[:, :, slice_index]

    plt.figure(figsize=(15, 5))

    plt.subplot(1, 3, 1)
    plt.imshow(slice_img, cmap="gray")
    plt.title("MRI")
    plt.axis("off")

    plt.subplot(1, 3, 2)
    plt.imshow(slice_mask, cmap="jet")
    plt.title("Mask")
    plt.axis("off")

    plt.subplot(1, 3, 3)
    plt.imshow(slice_img, cmap="gray")
    plt.imshow(slice_mask, cmap="jet", alpha=0.4)
    plt.title("Overlay")
    plt.axis("off")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()