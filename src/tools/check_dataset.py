# src/check_dataset.py
from pathlib import Path

data_path = Path("data/raw/UTSW-Glioma")

patients = sorted(data_path.glob("BT*"))

print("Patients:", len(patients))
print("First:", patients[0].name)
print("Last:", patients[-1].name)