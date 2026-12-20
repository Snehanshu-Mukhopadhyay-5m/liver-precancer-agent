from pathlib import Path
import cv2
import nibabel as nib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from tqdm import tqdm

MANIFEST_CSV = Path("data/manifest.csv")
OUT_DIR = Path("data/processed")
IMG_SIZE = 256
HU_MIN, HU_MAX = -100.0, 200.0
EMPTY_SLICE_KEEP_RATIO = 0.10  # Keep 10% non-liver slices as negative examples
SEED = 42


def safe_split_patients(df: pd.DataFrame, seed: int = 42) -> dict[int, str]:
    patients = df[["patient_id", "has_tumor"]].drop_duplicates().reset_index(drop=True)
    n = len(patients)
    if n < 3:
        raise ValueError(f"Need at least 3 valid patients for train/val/test split, found {n}.")

    n_test = max(1, round(n * 0.15))
    n_val = max(1, round(n * 0.25))

    def split_with_optional_stratify(sub_df: pd.DataFrame, test_count: int):
        counts = sub_df["has_tumor"].value_counts()
        can_stratify = (len(counts) > 1) and (counts.min() >= 2) and (test_count >= len(counts))
        return train_test_split(
            sub_df,
            test_size=test_count,
            random_state=seed,
            stratify=sub_df["has_tumor"] if can_stratify else None,
        )

    train_val_df, test_df = split_with_optional_stratify(patients, n_test)
    train_df, val_df = split_with_optional_stratify(train_val_df, n_val)

    split_map = {}
    for pid in train_df["patient_id"]:
        split_map[int(pid)] = "train"
    for pid in val_df["patient_id"]:
        split_map[int(pid)] = "val"
    for pid in test_df["patient_id"]:
        split_map[int(pid)] = "test"
    return split_map


def hu_to_uint8(slice_2d: np.ndarray) -> np.ndarray:
    clipped = np.clip(slice_2d, HU_MIN, HU_MAX)
    norm = (clipped - HU_MIN) / (HU_MAX - HU_MIN)
    return (norm * 255.0).astype(np.uint8)


def main():
    rng = np.random.default_rng(SEED)
    df = pd.read_csv(MANIFEST_CSV)
    valid = df[df["status"] == "ok"].copy()

    split_map = safe_split_patients(valid, seed=SEED)
    valid["split"] = valid["patient_id"].map(split_map)

    # Save updated patient manifest with locked splits
    df["split"] = df["patient_id"].map(split_map).fillna("excluded")
    df.to_csv(MANIFEST_CSV, index=False)

    # Create output directories
    for split in ("train", "val", "test"):
        (OUT_DIR / split / "images").mkdir(parents=True, exist_ok=True)
        (OUT_DIR / split / "masks").mkdir(parents=True, exist_ok=True)

    slice_records = []

    for _, row in tqdm(valid.iterrows(), total=len(valid), desc="Processing patients"):
        pid = int(row["patient_id"])
        split = row["split"]

        vol = nib.load(row["vol_path"]).get_fdata(dtype=np.float32)
        seg = np.rint(nib.load(row["seg_path"]).get_fdata(dtype=np.float32)).astype(np.uint8)
        num_slices = vol.shape[2]

        # Decide which slices to export: all liver slices + a small sample of empty slices
        liver_flags = np.any(seg >= 1, axis=(0, 1))
        keep_indices = set(np.where(liver_flags)[0].tolist())

        empty_indices = np.where(~liver_flags)[0]
        if len(empty_indices) > 0:
            n_keep_empty = max(1, int(len(empty_indices) * EMPTY_SLICE_KEEP_RATIO))
            sampled_empty = rng.choice(empty_indices, size=min(n_keep_empty, len(empty_indices)), replace=False)
            keep_indices.update(sampled_empty.tolist())

        for z in sorted(keep_indices):
            z_prev = max(0, z - 1)
            z_next = min(num_slices - 1, z + 1)

            # Build 2.5D 3-channel image (rotated upright to match visualization)
            ch0 = hu_to_uint8(np.rot90(vol[:, :, z_prev]))
            ch1 = hu_to_uint8(np.rot90(vol[:, :, z]))
            ch2 = hu_to_uint8(np.rot90(vol[:, :, z_next]))
            img_25d = np.stack([ch0, ch1, ch2], axis=-1)

            mask_2d = np.rot90(seg[:, :, z])

            img_resized = cv2.resize(img_25d, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
            mask_resized = cv2.resize(mask_2d, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST)

            stem = f"p{pid:03d}_z{z:04d}"
            img_path = OUT_DIR / split / "images" / f"{stem}.png"
            mask_path = OUT_DIR / split / "masks" / f"{stem}.png"

            cv2.imwrite(str(img_path), img_resized)
            cv2.imwrite(str(mask_path), mask_resized)

            liver_px = int(np.sum(mask_resized >= 1))
            tumor_px = int(np.sum(mask_resized == 2))

            slice_records.append({
                "patient_id": pid,
                "split": split,
                "slice_idx": z,
                "has_liver": int(liver_px > 0),
                "has_tumor": int(tumor_px > 0),
                "liver_pixels": liver_px,
                "tumor_pixels": tumor_px,
                "image_path": str(img_path),
                "mask_path": str(mask_path),
            })

    slices_df = pd.DataFrame(slice_records)
    slices_csv = OUT_DIR / "slices_manifest.csv"
    slices_df.to_csv(slices_csv, index=False)

    # Verification summary
    summary = slices_df.groupby("split").agg(
        patients=("patient_id", "nunique"),
        total_slices=("slice_idx", "count"),
        liver_slices=("has_liver", "sum"),
        tumor_slices=("has_tumor", "sum"),
    )
    print("\n--- Dataset Summary ---")
    print(summary)

    # Leakage check
    splits = {s: set(slices_df.loc[slices_df["split"] == s, "patient_id"]) for s in ("train", "val", "test")}
    overlap = (splits["train"] & splits["val"]) | (splits["train"] & splits["test"]) | (splits["val"] & splits["test"])
    print(f"\nPatient overlap across splits: {len(overlap)} (must be 0)")
    print(f"Saved slice index to: {slices_csv}")


if __name__ == "__main__":
    main()