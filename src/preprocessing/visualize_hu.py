import nibabel as nib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("data/manifest.csv")
valid = df[(df["status"] == "ok") & (df["has_tumor"] == 1)]
if valid.empty:
    valid = df[df["status"] == "ok"]

row = valid.iloc[0]
vol = nib.load(row["vol_path"]).get_fdata(dtype=np.float32)
seg = nib.load(row["seg_path"]).get_fdata(dtype=np.float32)

# Find slice with largest tumor (or liver if no tumor in batch)
target_area = np.sum(seg == 2, axis=(0, 1))
if target_area.max() == 0:
    target_area = np.sum(seg >= 1, axis=(0, 1))
best_z = int(np.argmax(target_area))

raw_slice = vol[:, :, best_z]
clean_slice = np.clip(raw_slice, -100, 200)
clean_slice = (clean_slice + 100.0) / 300.0
mask_slice = seg[:, :, best_z]

fig, axes = plt.subplots(1, 3, figsize=(13, 4))
axes[0].imshow(np.rot90(raw_slice), cmap="gray")
axes[0].set_title(f"Patient {row['patient_id']} | Slice {best_z} (Raw)")

axes[1].imshow(np.rot90(clean_slice), cmap="gray")
axes[1].set_title("HU Window [-100, 200]")

axes[2].imshow(np.rot90(clean_slice), cmap="gray")
axes[2].imshow(np.rot90(mask_slice), cmap="jet", alpha=0.35)
axes[2].set_title("Liver (Blue/Green) + Tumor (Red)")

for ax in axes:
    ax.axis("off")

plt.tight_layout()
plt.savefig("data/preview_hu.png", dpi=150)
print("Saved preview to data/preview_hu.png")
plt.show()