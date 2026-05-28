import torch
import numpy as np
import nibabel as nib
import matplotlib.pyplot as plt

from pathlib import Path

from src.models.unet_model import get_model

from src.data.preprocess import (
    get_inference_transforms,
)

device = (
    torch.device("mps")
    if torch.backends.mps.is_available()
    else torch.device("cpu")
)

print("Inference Device:", device)

model = get_model().to(device)

model.load_state_dict(
    torch.load(
        "weights/best_model.pth",
        map_location=device,
    )
)

model.eval()

transforms = get_inference_transforms()


def load_nifti(path):

    return nib.load(path).get_fdata(
        dtype=np.float32
    )


def run_inference(patient_path):

    patient_path = Path(patient_path)

    t1 = load_nifti(
        patient_path /
        "brain_t1_ants.nii.gz"
    )

    t1ce = load_nifti(
        patient_path /
        "brain_t1ce_ants.nii.gz"
    )

    t2 = load_nifti(
        patient_path /
        "brain_t2_ants.nii.gz"
    )

    flair = load_nifti(
        patient_path /
        "brain_fl_ants.nii.gz"
    )

    image = np.stack(
        [t1, t1ce, t2, flair],
        axis=0,
    )

    sample = {
        "image": image,
    }

    sample = transforms(sample)

    image_tensor = (
        sample["image"]
        .unsqueeze(0)
        .float()
        .to(device)
    )

    with torch.no_grad():

        output = model(image_tensor)

        probabilities = torch.softmax(
            output,
            dim=1,
        )

        probabilities = torch.softmax(
            output,
            dim=1,
        )

        prediction_mask = torch.argmax(
            output,
            dim=1,
        )

        tumor_region = (
            prediction_mask > 0
        )

        tumor_probs = torch.max(
            probabilities[:, 1:, :, :, :],
            dim=1,
        )[0]

        confidence = (
            tumor_probs[tumor_region]
            .mean()
            .item()
            * 100
        )

        prediction = prediction_mask
    
    prediction = (
        prediction
        .cpu()
        .numpy()[0]
    )

    tumor_voxels = np.sum(
        prediction > 0
    )

    voxel_volume = (
        1 * 1 * 1
    )

    tumor_volume = (
        tumor_voxels
        * voxel_volume
    ) / 1000

    slice_dir = Path(
        "outputs/slices"
    )

    slice_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    best_slice = np.argmax(
        np.sum(
            prediction > 0,
            axis=(0, 1)
        )
    )

    total_slices = prediction.shape[-1]

    for i in range(total_slices):

        flair_i = image[
            3, :, :, i
        ]

        pred_i = prediction[
            :, :, i
        ]

        fig, ax = plt.subplots(
            1,
            2,
            figsize=(16, 8),
        )

        ax[0].imshow(
            flair_i,
            cmap="gray",
        )

        ax[0].axis("off")

        ax[1].imshow(
            pred_i,
            cmap="viridis",
        )

        ax[1].axis("off")

        fig.patch.set_facecolor("black")

        slice_path = (
            slice_dir / f"{i}.png"
        )

        plt.subplots_adjust(
            wspace=0.01,
            hspace=0,
        )

        plt.savefig(
            slice_path,
            bbox_inches="tight",
            pad_inches=0,
            facecolor="black",
        )

        plt.close()

    flair_slice = (
        image[
            3, :, :, best_slice
        ]
    )

    pred_slice = (
        prediction[
            :, :, best_slice
        ]
    )

    Path("outputs").mkdir(
        exist_ok=True
    )

    slices_dir = Path("outputs/slices")

    slices_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    save_path = (
        "outputs/prediction.png"
    )

    mri_path = (
        "outputs/mri.png"
    )

    # --------------------------
    # MAIN RESULT IMAGE
    # --------------------------

    fig, ax = plt.subplots(
        1,
        2,
        figsize=(14, 7),
    )

    ax[0].imshow(
        flair_slice,
        cmap="gray",
    )

    ax[0].axis("off")

    ax[0].set_title(
        "MRI",
        fontsize=16,
        color="white",
    )

    ax[1].imshow(
        pred_slice,
        cmap="viridis",
    )

    ax[1].axis("off")

    ax[1].set_title(
        "Segmentation",
        fontsize=16,
        color="white",
    )

    fig.patch.set_facecolor("black")

    plt.subplots_adjust(
        wspace=0.02,
        hspace=0,
    )

    plt.savefig(
        save_path,
        bbox_inches="tight",
        pad_inches=0.05,
        facecolor="black",
    )

    plt.close()

    # --------------------------
    # MRI ONLY IMAGE
    # --------------------------

    plt.figure(
        figsize=(6, 6)
    )

    plt.imshow(
        flair_slice,
        cmap="gray",
    )

    plt.axis("off")

    plt.savefig(
        mri_path,
        bbox_inches="tight",
        pad_inches=0,
    )

    plt.close()


    labels = np.unique(prediction)

    tumor_labels = [
        int(x)
        for x in labels
        if x != 0
    ]

    tumor_detected = (
        len(tumor_labels) > 0
    )

    class_names = {

        1: "Necrotic Core",

        2: "Edema",

        3: "Enhancing Tumor",

        4: "Active Tumor",
    }

    tumor_names = [

        class_names[x]

        for x in tumor_labels
    ]

    return {

        "status": "Inference Complete",

        "tumor_detected":
            tumor_detected,

        "tumor_classes":
            tumor_labels,

        "tumor_names":
            tumor_names,

        "best_slice":
            int(best_slice),

        "total_slices":
            int(total_slices),

        "confidence": round(
            confidence,
            2,
        ),

        "tumor_volume": round(
            tumor_volume,
            2,
        ),

        "prediction_url":
            "/result/prediction.png",

        "slice_base_url":
            "/result/slices",

        "mri_url":
            "/result/mri.png",
    }