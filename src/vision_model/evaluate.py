import argparse
import json
from collections import defaultdict
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import segmentation_models_pytorch as smp
import torch
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from torch.utils.data import DataLoader

from dataset import LiverCTDataset

MANIFEST_CSV = Path("data/processed/slices_manifest.csv")
MODEL_DIR = Path("models")


def resolve_model_and_config(run_dir_arg: str | None):
    if run_dir_arg:
        run_dir = Path(run_dir_arg)
        model_path = run_dir / "best_model.pth"
        cfg_path = run_dir / "config.json"
        out_plot = run_dir / "test_predictions.png"
        out_csv = run_dir / "test_per_patient.csv"
    else:
        model_path = MODEL_DIR / "champion_unet.pth"
        cfg_path = MODEL_DIR / "champion_config.json"
        out_plot = MODEL_DIR / "champion_test_predictions.png"
        out_csv = MODEL_DIR / "champion_test_per_patient.csv"

    if not model_path.exists():
        raise FileNotFoundError(f"Model weights not found: {model_path}")

    encoder_name = "resnet34"
    run_label = model_path.stem
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text())
        encoder_name = cfg.get("encoder", "resnet34")
        run_label = cfg.get("run_id", run_label)

    return model_path, encoder_name, run_label, out_plot, out_csv


def compute_dice(inter: float, pred_sum: float, true_sum: float) -> float:
    denom = pred_sum + true_sum
    if denom == 0:
        return 1.0  # LiTS17 convention: both GT and prediction are empty
    return float((2.0 * inter) / denom)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(
        description="Evaluate Champion or specific run on locked test split."
    )
    parser.add_argument(
        "--run-dir",
        type=str,
        default=None,
        help="Optional path to a specific models/runs/<run_id> folder",
    )
    args = parser.parse_args()

    model_path, encoder_name, run_label, out_plot, out_csv = resolve_model_and_config(
        args.run_dir
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    test_ds = LiverCTDataset(MANIFEST_CSV, split="test")
    test_loader = DataLoader(test_ds, batch_size=16, shuffle=False, num_workers=0)

    model = smp.Unet(
        encoder_name=encoder_name,
        encoder_weights=None,
        in_channels=3,
        classes=3,
    ).to(device)
    model.load_state_dict(
        torch.load(model_path, map_location=device, weights_only=True)
    )
    model.eval()

    patient_ids = test_ds.df["patient_id"].to_numpy()
    patient_stats = defaultdict(
        lambda: {
            "slices": 0,
            "liver_inter": 0.0,
            "liver_pred": 0.0,
            "liver_true": 0.0,
            "tumor_inter": 0.0,
            "tumor_pred": 0.0,
            "tumor_true": 0.0,
            "gt_tumor_slices": 0,
            "pred_tumor_slices": 0,
        }
    )

    y_true_slice, y_pred_slice, y_prob_slice = [], [], []
    all_preds = []
    offset = 0

    for imgs, masks in test_loader:
        bs = imgs.size(0)
        batch_pids = patient_ids[offset : offset + bs]
        offset += bs

        imgs = imgs.to(device)
        masks = masks.to(device)

        logits = model(imgs)
        probs = torch.softmax(logits, dim=1)
        preds = torch.argmax(probs, dim=1)

        pred_liver, true_liver = (preds >= 1), (masks >= 1)
        pred_tumor, true_tumor = (preds == 2), (masks == 2)

        # Per-slice pixel counts for fast patient-level accumulation
        l_inter = (pred_liver & true_liver).sum(dim=(1, 2)).cpu().numpy()
        l_pred = pred_liver.sum(dim=(1, 2)).cpu().numpy()
        l_true = true_liver.sum(dim=(1, 2)).cpu().numpy()

        t_inter = (pred_tumor & true_tumor).sum(dim=(1, 2)).cpu().numpy()
        t_pred = pred_tumor.sum(dim=(1, 2)).cpu().numpy()
        t_true = true_tumor.sum(dim=(1, 2)).cpu().numpy()

        gt_has_t = true_tumor.any(dim=(1, 2)).int().cpu().numpy()
        pr_has_t = pred_tumor.any(dim=(1, 2)).int().cpu().numpy()
        tumor_prob_max = probs[:, 2].amax(dim=(1, 2)).cpu().numpy()

        for i, pid in enumerate(batch_pids):
            st = patient_stats[int(pid)]
            st["slices"] += 1
            st["liver_inter"] += float(l_inter[i])
            st["liver_pred"] += float(l_pred[i])
            st["liver_true"] += float(l_true[i])
            st["tumor_inter"] += float(t_inter[i])
            st["tumor_pred"] += float(t_pred[i])
            st["tumor_true"] += float(t_true[i])
            st["gt_tumor_slices"] += int(gt_has_t[i])
            st["pred_tumor_slices"] += int(pr_has_t[i])

        y_prob_slice.extend(tumor_prob_max.tolist())
        y_true_slice.extend(gt_has_t.tolist())
        y_pred_slice.extend(pr_has_t.tolist())
        all_preds.append(preds.cpu().numpy())

    all_preds = np.concatenate(all_preds, axis=0)

    # Build per-patient metrics table
    per_patient_rows = []
    for pid in sorted(patient_stats.keys()):
        st = patient_stats[pid]
        p_liver_dice = compute_dice(st["liver_inter"], st["liver_pred"], st["liver_true"])
        p_tumor_dice = compute_dice(st["tumor_inter"], st["tumor_pred"], st["tumor_true"])
        per_patient_rows.append(
            {
                "patient_id": pid,
                "slices": st["slices"],
                "liver_dice": round(p_liver_dice, 4),
                "tumor_dice": round(p_tumor_dice, 4),
                "has_gt_tumor": int(st["tumor_true"] > 0),
                "gt_tumor_px": int(st["tumor_true"]),
                "pred_tumor_px": int(st["tumor_pred"]),
                "gt_tumor_slices": st["gt_tumor_slices"],
                "pred_tumor_slices": st["pred_tumor_slices"],
            }
        )

    per_patient_df = pd.DataFrame(per_patient_rows)
    per_patient_df.to_csv(out_csv, index=False)

    # Global (pooled across all test pixels) Dice
    global_liver_dice = compute_dice(
        sum(s["liver_inter"] for s in patient_stats.values()),
        sum(s["liver_pred"] for s in patient_stats.values()),
        sum(s["liver_true"] for s in patient_stats.values()),
    )
    global_tumor_dice = compute_dice(
        sum(s["tumor_inter"] for s in patient_stats.values()),
        sum(s["tumor_pred"] for s in patient_stats.values()),
        sum(s["tumor_true"] for s in patient_stats.values()),
    )

    # Per-case (mean across patients) Dice
    per_case_liver_dice = per_patient_df["liver_dice"].mean()
    per_case_tumor_all = per_patient_df["tumor_dice"].mean()
    pos_df = per_patient_df[per_patient_df["has_gt_tumor"] == 1]
    per_case_tumor_pos = pos_df["tumor_dice"].mean() if not pos_df.empty else float("nan")

    # Slice-level classification metrics
    recall = recall_score(y_true_slice, y_pred_slice, zero_division=0)
    precision = precision_score(y_true_slice, y_pred_slice, zero_division=0)
    f1 = f1_score(y_true_slice, y_pred_slice, zero_division=0)
    roc_auc = (
        roc_auc_score(y_true_slice, y_prob_slice)
        if len(set(y_true_slice)) > 1
        else float("nan")
    )

    print(f"\n--- Locked Test Split Results ({run_label} | {encoder_name}) ---")
    print(f"Weights                             : {model_path}")
    print(f"Test Patients / Slices              : {len(per_patient_df)} patients ({len(pos_df)} tumor+) / {len(test_ds)} slices")
    print("-" * 62)
    print(f"Global Liver Dice                   : {global_liver_dice:.4f}")
    print(f"Per-Case Mean Liver Dice            : {per_case_liver_dice:.4f}")
    print(f"Global Tumor Dice                   : {global_tumor_dice:.4f}")
    print(f"Per-Case Mean Tumor Dice (All)      : {per_case_tumor_all:.4f}")
    print(f"Per-Case Mean Tumor Dice (Tumor+)   : {per_case_tumor_pos:.4f}")
    print("-" * 62)
    print(f"Slice Recall                        : {recall:.4f}")
    print(f"Slice Precision                     : {precision:.4f}")
    print(f"Slice F1                            : {f1:.4f}")
    print(f"Slice ROC-AUC                       : {roc_auc:.4f}")

    print("\n--- Per-Patient Breakdown ---")
    print(per_patient_df.to_string(index=False))
    print(f"\nSaved per-patient metrics to {out_csv}")

    # Plot up to 4 slices containing tumors
    df = test_ds.df
    tumor_indices = df.index[df["has_tumor"] == 1].tolist()
    sample_idx = np.linspace(
        0, len(tumor_indices) - 1, min(4, len(tumor_indices)), dtype=int
    )
    chosen = (
        [tumor_indices[i] for i in sample_idx]
        if tumor_indices
        else list(range(min(4, len(df))))
    )

    fig, axes = plt.subplots(len(chosen), 3, figsize=(10, 3.2 * len(chosen)))
    if len(chosen) == 1:
        axes = np.expand_dims(axes, axis=0)

    for row_i, idx in enumerate(chosen):
        img = cv2.imread(df.iloc[idx]["image_path"])[:, :, 1]
        gt = cv2.imread(df.iloc[idx]["mask_path"], cv2.IMREAD_GRAYSCALE)
        pr = all_preds[idx]

        axes[row_i, 0].imshow(img, cmap="gray")
        axes[row_i, 0].set_title(
            f"CT | P{df.iloc[idx]['patient_id']} z={df.iloc[idx]['slice_idx']}"
        )

        axes[row_i, 1].imshow(img, cmap="gray")
        axes[row_i, 1].imshow(gt, cmap="jet", alpha=0.4, vmin=0, vmax=2)
        axes[row_i, 1].set_title("Ground Truth")

        axes[row_i, 2].imshow(img, cmap="gray")
        axes[row_i, 2].imshow(pr, cmap="jet", alpha=0.4, vmin=0, vmax=2)
        axes[row_i, 2].set_title("AI Prediction")

        for col_i in range(3):
            axes[row_i, col_i].axis("off")

    plt.tight_layout()
    plt.savefig(out_plot, dpi=150)
    print(f"Saved visual comparison to {out_plot}")
    plt.show()


if __name__ == "__main__":
    main()