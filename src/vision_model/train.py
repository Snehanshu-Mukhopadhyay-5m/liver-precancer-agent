import json
import shutil
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import segmentation_models_pytorch as smp
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler
from tqdm import tqdm

from dataset import LiverCTDataset

# ================= EXPERIMENT SETTINGS =================
ENCODER_NAME = "resnet34"      # Try: "resnet34", "efficientnet-b0", "resnet50"
LOSS_TAG = "focal_tversky"
EPOCHS = 15
BATCH_SIZE = 36                # Drop to 32 or 24 if 8 GB VRAM throws OOM
LR = 1.5e-4
MIN_LR = 2e-6                  # Cosine annealing floor rate
WEIGHT_DECAY = 1e-3
PATIENCE = 5                   # Early stopping patience
NUM_WORKERS = 5               # Drop to 0 if Windows DataLoader errors
SEED = 42
# =======================================================

MANIFEST_CSV = Path("data/processed/slices_manifest.csv")
MODEL_DIR = Path("models")
CHAMPION_PATH = MODEL_DIR / "champion_unet.pth"
CHAMPION_CONFIG_PATH = MODEL_DIR / "champion_config.json"
LEADERBOARD_CSV = MODEL_DIR / "experiments.csv"


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_tumor_balanced_sampler(train_ds: LiverCTDataset) -> WeightedRandomSampler:
    labels = train_ds.df["has_tumor"].to_numpy()
    n_pos = max(1, int((labels == 1).sum()))
    n_neg = max(1, int((labels == 0).sum()))

    weights = np.where(labels == 1, 1.0 / n_pos, 1.0 / n_neg)
    return WeightedRandomSampler(
        weights=torch.as_tensor(weights, dtype=torch.double),
        num_samples=len(weights),
        replacement=True,
    )


def compute_loss(logits, masks, focal_loss_fn, tversky_loss_fn):
    return 0.4 * focal_loss_fn(logits, masks) + 0.6 * tversky_loss_fn(logits, masks)


@torch.no_grad()
def evaluate(model, loader, focal_loss_fn, tversky_loss_fn, device):
    model.eval()
    total_loss = 0.0

    liver_inter, liver_union = 0.0, 0.0
    tumor_inter, tumor_union = 0.0, 0.0
    tp_slices, fp_slices, fn_slices = 0, 0, 0

    for imgs, masks in loader:
        imgs = imgs.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            logits = model(imgs)
            loss = compute_loss(logits, masks, focal_loss_fn, tversky_loss_fn)

        total_loss += loss.item() * imgs.size(0)
        preds = torch.argmax(logits, dim=1)

        pred_liver = preds >= 1
        true_liver = masks >= 1
        liver_inter += (pred_liver & true_liver).sum().item()
        liver_union += pred_liver.sum().item() + true_liver.sum().item()

        pred_tumor = preds == 2
        true_tumor = masks == 2
        tumor_inter += (pred_tumor & true_tumor).sum().item()
        tumor_union += pred_tumor.sum().item() + true_tumor.sum().item()

        pred_has_tumor = pred_tumor.any(dim=(1, 2))
        true_has_tumor = true_tumor.any(dim=(1, 2))
        tp_slices += (pred_has_tumor & true_has_tumor).sum().item()
        fp_slices += (pred_has_tumor & (~true_has_tumor)).sum().item()
        fn_slices += ((~pred_has_tumor) & true_has_tumor).sum().item()

    n = len(loader.dataset)
    liver_dice = (2.0 * liver_inter + 1e-6) / (liver_union + 1e-6)
    tumor_dice = (2.0 * tumor_inter + 1e-6) / (tumor_union + 1e-6)
    tumor_recall = tp_slices / max(1, tp_slices + fn_slices)
    tumor_precision = tp_slices / max(1, tp_slices + fp_slices)

    return {
        "val_loss": total_loss / n,
        "val_liver_dice": liver_dice,
        "val_tumor_dice": tumor_dice,
        "val_tumor_recall": tumor_recall,
        "val_tumor_precision": tumor_precision,
    }


def main():
    set_seed(SEED)
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Create a unique immutable directory for this run
    run_id = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{ENCODER_NAME}_bs{BATCH_SIZE}_{LOSS_TAG}"
    run_dir = MODEL_DIR / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    run_best_path = run_dir / "best_model.pth"
    run_history_path = run_dir / "history.csv"

    train_ds = LiverCTDataset(MANIFEST_CSV, split="train")
    val_ds = LiverCTDataset(MANIFEST_CSV, split="val")

    val_patient_ids = ",".join(str(p) for p in sorted(val_ds.df["patient_id"].unique()))
    config = {
        "run_id": run_id,
        "encoder": ENCODER_NAME,
        "loss": LOSS_TAG,
        "batch_size": BATCH_SIZE,
        "epochs": EPOCHS,
        "lr": LR,
        "min_lr": MIN_LR,
        "weight_decay": WEIGHT_DECAY,
        "patience": PATIENCE,
        "seed": SEED,
        "train_slices": len(train_ds),
        "val_slices": len(val_ds),
        "val_patients": val_patient_ids,
    }
    (run_dir / "config.json").write_text(json.dumps(config, indent=2))

    print(f"Run ID : {run_id}")
    print(f"Device : {device} | Encoder: {ENCODER_NAME} | Batch: {BATCH_SIZE} | Epochs: {EPOCHS}")
    print(
        f"Train  : {len(train_ds)} slices (tumor={int(train_ds.df['has_tumor'].sum())}) | "
        f"Val: {len(val_ds)} slices (tumor={int(val_ds.df['has_tumor'].sum())}, patients=[{val_patient_ids}])"
    )

    sampler = make_tumor_balanced_sampler(train_ds)

    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        sampler=sampler,
        num_workers=NUM_WORKERS,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(NUM_WORKERS > 0),
        prefetch_factor=2 if NUM_WORKERS > 0 else None,
        drop_last=len(train_ds) >= BATCH_SIZE,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(NUM_WORKERS > 0),
        prefetch_factor=2 if NUM_WORKERS > 0 else None,
    )

    model = smp.Unet(
        encoder_name=ENCODER_NAME,
        encoder_weights="imagenet",
        in_channels=3,
        classes=3,
    ).to(device)

    focal_loss_fn = smp.losses.FocalLoss(mode="multiclass", gamma=2.0)
    tversky_loss_fn = smp.losses.TverskyLoss(
        mode="multiclass",
        from_logits=True,
        alpha=0.3,
        beta=0.7,
        smooth=1.0,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=EPOCHS,
        eta_min=MIN_LR,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_score = -1.0
    best_epoch = 0
    best_metrics = {}
    epochs_without_improve = 0
    history = []

    for epoch in range(1, EPOCHS + 1):
        model.train()
        running_loss = 0.0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch:02d}/{EPOCHS}", leave=False)
        for imgs, masks in pbar:
            imgs = imgs.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = model(imgs)
                loss = compute_loss(logits, masks, focal_loss_fn, tversky_loss_fn)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item() * imgs.size(0)
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        current_lr = optimizer.param_groups[0]["lr"]
        scheduler.step()

        train_loss = running_loss / len(train_loader.dataset)
        metrics = evaluate(model, val_loader, focal_loss_fn, tversky_loss_fn, device)

        combined_score = 0.25 * metrics["val_liver_dice"] + 0.75 * metrics["val_tumor_dice"]
        history.append({"epoch": epoch, "lr": current_lr, "train_loss": train_loss, **metrics})

        marker = ""
        if combined_score > best_score:
            best_score = combined_score
            best_epoch = epoch
            best_metrics = metrics
            epochs_without_improve = 0
            torch.save(model.state_dict(), run_best_path)
            marker = "  <-- saved best"
        else:
            epochs_without_improve += 1

        print(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"lr={current_lr:.6f} | "
            f"train_loss={train_loss:.4f} | "
            f"val_loss={metrics['val_loss']:.4f} | "
            f"liver_dice={metrics['val_liver_dice']:.4f} | "
            f"tumor_dice={metrics['val_tumor_dice']:.4f} | "
            f"recall={metrics['val_tumor_recall']:.4f} | "
            f"prec={metrics['val_tumor_precision']:.4f}{marker}"
        )

        if epochs_without_improve >= PATIENCE:
            print(f"\nEarly stopping triggered at epoch {epoch} (no improvement for {PATIENCE} epochs).")
            break

    pd.DataFrame(history).to_csv(run_history_path, index=False)

    # Log to master leaderboard and promote champion if it beats previous runs on the same val split
    summary_row = {
        **config,
        "best_epoch": best_epoch,
        "best_combined_score": round(best_score, 4),
        "val_liver_dice": round(best_metrics["val_liver_dice"], 4),
        "val_tumor_dice": round(best_metrics["val_tumor_dice"], 4),
        "val_tumor_recall": round(best_metrics["val_tumor_recall"], 4),
        "val_tumor_precision": round(best_metrics["val_tumor_precision"], 4),
        "model_path": str(run_best_path),
    }

    if LEADERBOARD_CSV.exists():
        lb = pd.read_csv(LEADERBOARD_CSV, dtype={"val_patients": str})
        same_split_lb = lb[lb["val_patients"] == val_patient_ids]
        prev_best = same_split_lb["best_combined_score"].max() if not same_split_lb.empty else -1.0
        lb = pd.concat([lb, pd.DataFrame([summary_row])], ignore_index=True)
    else:
        prev_best = -1.0
        lb = pd.DataFrame([summary_row])

    lb = lb.sort_values("best_combined_score", ascending=False)
    lb.to_csv(LEADERBOARD_CSV, index=False)

    if best_score > prev_best:
        shutil.copy2(run_best_path, CHAMPION_PATH)
        CHAMPION_CONFIG_PATH.write_text(json.dumps(summary_row, indent=2))
        print(f"\nNEW CHAMPION! Promoted {run_id} (score={best_score:.4f}) -> {CHAMPION_PATH}")
    else:
        print(f"\nSaved run to {run_dir}. Existing champion on this split stays ahead ({prev_best:.4f}).")

    print("\n--- Top 5 Experiments Leaderboard ---")
    cols = ["run_id", "best_combined_score", "val_liver_dice", "val_tumor_dice", "val_tumor_recall", "val_patients"]
    print(lb[cols].head(5).to_string(index=False))


if __name__ == "__main__":
    main()