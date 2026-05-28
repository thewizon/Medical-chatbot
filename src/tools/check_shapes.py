from pathlib import Path
import nibabel as nib

folder = Path("data/raw/UTSW-Glioma/BT0001")

for file in sorted(folder.glob("*.nii.gz")):
    img = nib.load(file)

    print(f"{file.name}")
    print(f"Shape: {img.shape}")
    print("-" * 50)