import numpy as np

npz_path = "Data/atlantic_data_v2.npz"  # Replace with your file path

with np.load(npz_path, allow_pickle=False) as data:
    print("Arrays:", data.files)

    for name in data.files:
        array = data[name]
        print(f"\n{name}: shape={array.shape}, dtype={array.dtype}")
        print("First values:", array.ravel()[:8])