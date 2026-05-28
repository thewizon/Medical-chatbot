# src/tools/check_overlap.py

import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.append(str(project_root))

from data.train_split import get_splits

train, val, test = get_splits()

train = set(p.name for p in train)
val = set(p.name for p in val)
test = set(p.name for p in test)

print("Train:", len(train))
print("Val:", len(val))
print("Test:", len(test))

print()

print("Train ∩ Val =", len(train & val))
print("Train ∩ Test =", len(train & test))
print("Val ∩ Test =", len(val & test))