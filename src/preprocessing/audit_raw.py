import re
from pathlib import Path
import nibabel as nib
import numpy as np
import pandas as pd

RAW_DIR = Path("data/raw")
OUT_CSV = Path("data/manifest.csv")

records = []
for vol_path in sorted(RAW_DIR.rglob("volume-*.nii*")):
    match = re.search(r"volume-(\d+)", vol_path.name)
    if not match:
        continue
    pid = int(match.group(1))
    seg_candidates = list(RAW_DIR.rglob(f"segmentation-{pid}.nii*"))
    if not seg_candidates:
        records.append({"patient_id": pid, "status": "missing_mask"})
        continue

    seg_path = seg_candidates[0]
    try:
        vol_img = nib.load(str(vol_path))
        seg_img = nib.load(str(seg_path))
        vol = vol_img.get_fdata(dtype=np.float32)
        seg = seg_img.get_fdata(dtype=np.float32)

        if vol.shape != seg.shape:
            records.append({"patient_id": pid, "status": "shape_mismatch"})
            continue

        tumor_slices = int(np.sum(np.any(seg == 2, axis=(0, 1))))
        liver_slices = int(np.sum(np.any(seg >= 1, axis=(0, 1))))

        records.append({
            "patient_id": pid,
            "status": "ok",
            "vol_path": str(vol_path),
            "seg_path": str(seg_path),
            "height": vol.shape[0],
            "width": vol.shape[1],
            "num_slices": vol.shape[2],
            "voxel_z_mm": round(float(vol_img.header.get_zooms()[2]), 2),
            "hu_min": round(float(vol.min()), 1),
            "hu_max": round(float(vol.max()), 1),
            "liver_slices": liver_slices,
            "tumor_slices": tumor_slices,
            "has_tumor": int(tumor_slices > 0),
        })
    except Exception as exc:
        records.append({"patient_id": pid, "status": f"corrupt: {exc}"})

df = pd.DataFrame(records).sort_values("patient_id")
df.to_csv(OUT_CSV, index=False)
print(df[["patient_id", "status", "num_slices", "hu_min", "hu_max", "tumor_slices"]])