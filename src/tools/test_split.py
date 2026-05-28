import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.append(str(project_root))

from data.train_split import get_splits


train_patients, val_patients, test_patients = get_splits()

print("Train:", len(train_patients))
print("Val:", len(val_patients))
print("Test:", len(test_patients))

print()
print("Example train patient:")
print(train_patients[0].name)