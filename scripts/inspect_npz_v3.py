import numpy as np
from pathlib import Path

files = list(Path("features_23ch_621").rglob("*.npz"))

print("NPZ files found:", len(files))

for file in files[:2]:
    print("\nFILE:", file)
    data = np.load(file, allow_pickle=True)

    for key in data.files:
        value = data[key]
        print(
            "Key:", key,
            "| Shape:", getattr(value, "shape", None),
            "| Dtype:", getattr(value, "dtype", None)
        )
