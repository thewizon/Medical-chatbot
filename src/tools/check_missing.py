import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent

sys.path.append(str(project_root))

from config import DATA_PATH


patients = sorted(DATA_PATH.glob("BT*"))

required_files = [
    "brain_t1_ants.nii.gz",
    "brain_t1ce_ants.nii.gz",
    "brain_t2_ants.nii.gz",
    "brain_fl_ants.nii.gz",
    "rtumorseg_manual_correction.nii.gz",
]

valid_patients = []
missing_patients = []

for patient in patients:

    ok = True

    for file_name in required_files:

        if not (patient / file_name).exists():
            ok = False
            break

    if ok:
        valid_patients.append(patient.name)
    else:
        missing_patients.append(patient.name)

print("Total Patients:", len(patients))
print("Valid Patients:", len(valid_patients))
print("Missing Patients:", len(missing_patients))

print("\nFirst 20 Missing:")

for patient in missing_patients[:20]:
    print(patient)