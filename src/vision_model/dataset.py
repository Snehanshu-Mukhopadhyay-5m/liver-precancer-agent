from pathlib import Path
import albumentations as A
import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def get_transforms(split: str):
    if split == "train":
        return A.Compose([
            A.Affine(
                scale=(0.85, 1.15),
                translate_percent=(-0.08, 0.08),
                rotate=(-20, 20),
                border_mode=cv2.BORDER_CONSTANT,
                p=0.7,
            ),
            A.RandomBrightnessContrast(
                brightness_limit=0.15,
                contrast_limit=0.15,
                p=0.5,
            ),
            A.GaussianBlur(blur_limit=(3, 5), p=0.25),
            A.CoarseDropout(
                num_holes_range=(1, 4),
                hole_height_range=(12, 28),
                hole_width_range=(12, 28),
                p=0.25,
            ),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])
    return A.Compose([
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


class LiverCTDataset(Dataset):
    def __init__(self, manifest_csv: str | Path, split: str):
        df = pd.read_csv(manifest_csv)
        self.df = df[df["split"] == split].reset_index(drop=True)
        if self.df.empty:
            raise ValueError(f"No slices found for split='{split}' in {manifest_csv}")
        self.transforms = get_transforms(split)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        img = cv2.imread(row["image_path"], cv2.IMREAD_COLOR)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        mask = cv2.imread(row["mask_path"], cv2.IMREAD_GRAYSCALE)

        mask = np.clip(mask, 0, 2).astype(np.uint8)

        augmented = self.transforms(image=img, mask=mask)
        img_tensor = torch.from_numpy(augmented["image"]).permute(2, 0, 1).float()
        mask_tensor = torch.from_numpy(augmented["mask"]).long()

        return img_tensor, mask_tensor