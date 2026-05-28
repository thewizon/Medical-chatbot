# src/check_labels.py

from pathlib import Path
import nibabel as nib
import numpy as np

folder = Path("data/raw/UTSW-Glioma/BT0001")

files = [
    "tumorseg_FeTS.nii.gz",
    "rtumorseg_manual_correction.nii.gz",
]

for name in files:
    img = nib.load(folder / name).get_fdata()

    print("\n", name)
    print("Unique values:", np.unique(img))