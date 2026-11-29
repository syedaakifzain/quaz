import numpy as np
from pathlib import Path

root = Path("features_23ch_621")
files = sorted(root.rglob("*.npz"))

print("TOTAL NPZ FILES:", len(files))

for file in files:
    print("\n" + "=" * 55)
    print("FILE:", file.name)

    try:
        with np.load(file, allow_pickle=True) as data:
            X = data["X"]
            y = data["y"]

            print("X shape:", X.shape)
            print("y shape:", y.shape)
            print("Labels:", dict(zip(*np.unique(y, return_counts=True))))
            print("Filename:", data["filename"].item())
            print("Subject:", data["subject"].item())
            print("Split:", data["split"].item())
            print("Temporary file:", ".tmp." in file.name)

    except Exception as e:
        print("ERROR:", str(e))

print("\n" + "=" * 55)
