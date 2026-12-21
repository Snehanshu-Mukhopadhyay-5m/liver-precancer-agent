import argparse
import json
from pathlib import Path
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")  # Headless backend for Agent / Streamlit compatibility
import matplotlib.pyplot as plt
import numpy as np
import segmentation_models_pytorch as smp
import torch
try:
    from src.vision_model.weights import ensure_champion_weights
except ImportError:
    from weights import ensure_champion_weights


def load_nifti_volume(nifti_path: str | Path, orientation: str = "canonical") -> np.ndarray:
    """Load a 3D CT NIfTI in raw HU and align axial slices to the U-Net training view."""
    import nibabel as nib

    img = nib.load(str(nifti_path))
    if orientation == "canonical":
        # Standard hospital / dcm2niix NIfTI -> RAS -> radiological upright (spine bottom, liver top-left)
        vol = nib.as_closest_canonical(img).get_fdata(dtype=np.float32)
        vol = np.flip(np.rot90(vol, k=1, axes=(0, 1)), axis=1)
    elif orientation == "lits_raw":
        vol = np.rot90(img.get_fdata(dtype=np.float32), k=1, axes=(0, 1))
    elif orientation == "transpose":
        # For mislabelled-header NIfTIs (e.g., raw CHAOS exports)
        vol = np.swapaxes(img.get_fdata(dtype=np.float32), 0, 1)
    elif orientation == "none":
        vol = img.get_fdata(dtype=np.float32)
    else:
        raise ValueError(f"Unsupported NIfTI orientation mode: {orientation}")

    if vol.ndim != 3:
        raise ValueError(f"Expected 3D CT volume, got shape {vol.shape}")
    return np.ascontiguousarray(vol)

MODEL_DIR = Path("models")
DEFAULT_WEIGHTS = MODEL_DIR / "champion_unet.pth"
DEFAULT_CONFIG = MODEL_DIR / "champion_config.json"
DEFAULT_OUT_DIR = Path("outputs/vision_predictions")

IMG_SIZE = 256
HU_MIN = -100.0
HU_MAX = 200.0
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def window_hu_to_uint8(slice_2d: np.ndarray) -> np.ndarray:
    """Apply liver CT Hounsfield Unit window [-100, 200] and scale to [0, 255]."""
    clipped = np.clip(slice_2d.astype(np.float32), HU_MIN, HU_MAX)
    norm = (clipped - HU_MIN) / (HU_MAX - HU_MIN)
    return (norm * 255.0).astype(np.uint8)


def preprocess_rgb_slice(img_rgb: np.ndarray) -> torch.Tensor:
    """Resize an RGB 2.5D slice to IMG_SIZE and apply ImageNet normalization."""
    if img_rgb.shape[0] != IMG_SIZE or img_rgb.shape[1] != IMG_SIZE:
        img_rgb = cv2.resize(img_rgb, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)
    arr = img_rgb.astype(np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(arr).permute(2, 0, 1).float()


def remove_small_components(binary_mask: np.ndarray, min_pixels: int) -> tuple[np.ndarray, int]:
    """Filter connected components smaller than min_pixels and return (clean_mask, count)."""
    mask_u8 = binary_mask.astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
    cleaned = np.zeros_like(mask_u8, dtype=bool)
    kept_count = 0

    for label_idx in range(1, num_labels):
        area = int(stats[label_idx, cv2.CC_STAT_AREA])
        if area >= min_pixels:
            cleaned[labels == label_idx] = True
            kept_count += 1

    return cleaned, kept_count


def _fill_mask_holes(binary_mask: np.ndarray) -> np.ndarray:
    """Fill enclosed interior holes in a 2D boolean mask using OpenCV floodFill."""
    if not binary_mask.any():
        return binary_mask
    mask_u8 = binary_mask.astype(np.uint8) * 255
    h, w = mask_u8.shape
    padded = np.pad(mask_u8, 1, mode="constant", constant_values=0)
    ff_mask = np.zeros((h + 4, w + 4), dtype=np.uint8)
    cv2.floodFill(padded, ff_mask, (0, 0), 255)
    holes = padded[1:-1, 1:-1] == 0
    return binary_mask | holes


def _refine_liver_mask(
    raw_liver: np.ndarray,
    min_liver_pixels: int = 100,
    secondary_lobe_ratio: float = 0.15,
) -> np.ndarray:
    """Morphologically clean liver mask, fill interior holes, and retain dominant hepatic lobe(s)."""
    if not raw_liver.any():
        return np.zeros_like(raw_liver, dtype=bool)

    mask_u8 = raw_liver.astype(np.uint8)
    open_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    cleaned_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_OPEN, open_k)
    cleaned_u8 = cv2.morphologyEx(cleaned_u8, cv2.MORPH_CLOSE, close_k)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(cleaned_u8, connectivity=8)
    if num_labels <= 1:
        return np.zeros_like(raw_liver, dtype=bool)

    areas = [int(stats[i, cv2.CC_STAT_AREA]) for i in range(1, num_labels)]
    max_area = max(areas)
    if max_area < min_liver_pixels:
        return np.zeros_like(raw_liver, dtype=bool)

    keep_thresh = max(min_liver_pixels, int(max_area * secondary_lobe_ratio))
    kept = np.zeros_like(raw_liver, dtype=bool)
    for label_idx, area in enumerate(areas, start=1):
        if area >= keep_thresh:
            kept[labels == label_idx] = True

    return _fill_mask_holes(kept)


def postprocess_probabilities(
    probs: np.ndarray,
    liver_thresh: float = 0.50,
    tumor_thresh: float = 0.40,
    min_liver_pixels: int = 100,
    min_tumor_pixels: int = 15,
    liver_dilation_px: int = 2,
) -> dict[str, Any]:
    """
    Apply anatomically constrained post-processing to (3, H, W) softmax probabilities:
    1. Clean whole-liver mask (opening, closing, hole-fill, dominant hepatic lobe retention).
    2. Dilate liver mask minimally (2 px) to preserve subcapsular lesion margins without wall bleed.
    3. Restrict tumor clusters to allowed zone AND require direct contact with core liver parenchyma.
    4. Remove isolated tumor noise clusters below min_tumor_pixels.
    """
    liver_prob = probs[1] + probs[2]
    tumor_prob = probs[2]

    raw_liver = liver_prob >= liver_thresh
    liver_mask = _refine_liver_mask(raw_liver, min_liver_pixels=min_liver_pixels)

    if liver_mask.any():
        k_size = 2 * liver_dilation_px + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_size, k_size))
        allowed_zone = cv2.dilate(liver_mask.astype(np.uint8), kernel, iterations=1) > 0
    else:
        allowed_zone = np.zeros_like(liver_mask, dtype=bool)

    masked_tumor_prob = np.where(allowed_zone, tumor_prob, 0.0).astype(np.float32)
    raw_tumor = masked_tumor_prob >= tumor_thresh

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(raw_tumor.astype(np.uint8), connectivity=8)
    tumor_mask = np.zeros_like(liver_mask, dtype=bool)
    lesion_count = 0
    for label_idx in range(1, num_labels):
        area = int(stats[label_idx, cv2.CC_STAT_AREA])
        if area < min_tumor_pixels:
            continue
        comp = labels == label_idx
        if (comp & liver_mask).any():
            tumor_mask |= comp
            lesion_count += 1

    final_mask = np.zeros(liver_mask.shape, dtype=np.uint8)
    final_mask[liver_mask] = 1
    final_mask[tumor_mask] = 2

    return {
        "final_mask": final_mask,
        "liver_mask": liver_mask,
        "tumor_mask": tumor_mask,
        "masked_tumor_prob": masked_tumor_prob,
        "lesion_count": lesion_count,
    }


def save_overlay_figure(
    ct_gray: np.ndarray,
    final_mask: np.ndarray,
    tumor_prob: np.ndarray,
    out_path: Path,
    title_suffix: str = "",
) -> Path:
    """Save a 3-panel visual diagnostic overlay (CT | Liver+Tumor Mask | Tumor Heatmap)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if ct_gray.shape != final_mask.shape:
        ct_gray = cv2.resize(ct_gray, (final_mask.shape[1], final_mask.shape[0]), interpolation=cv2.INTER_LINEAR)

    # Build crisp RGB mask overlay: Liver = green, Tumor = red
    base_rgb = cv2.cvtColor(ct_gray, cv2.COLOR_GRAY2RGB).astype(np.float32) / 255.0
    overlay = base_rgb.copy()
    liver_only = final_mask == 1
    tumor_only = final_mask == 2

    overlay[liver_only] = 0.70 * overlay[liver_only] + 0.30 * np.array([0.10, 0.85, 0.35])
    overlay[tumor_only] = 0.45 * overlay[tumor_only] + 0.55 * np.array([1.00, 0.12, 0.12])
    overlay = np.clip(overlay, 0.0, 1.0)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    axes[0].imshow(ct_gray, cmap="gray")
    axes[0].set_title(f"Input CT{title_suffix}")

    axes[1].imshow(overlay)
    axes[1].set_title("Liver (Green) & Lesion (Red)")

    axes[2].imshow(ct_gray, cmap="gray")
    hm = axes[2].imshow(tumor_prob, cmap="inferno", alpha=0.55, vmin=0.0, vmax=1.0)
    axes[2].set_title("Tumor Probability Map")
    fig.colorbar(hm, ax=axes[2], fraction=0.046, pad=0.04)

    for ax in axes:
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def assign_imaging_risk_tier(
    liver_detected: bool,
    tumor_detected: bool,
    max_tumor_prob: float,
    tumor_ratio_pct: float,
    lesion_count: int,
) -> tuple[str, str]:
    """Map segmentation outputs to a transparent imaging triage tier and summary."""
    if not liver_detected:
        return (
            "INDETERMINATE",
            "No substantial liver parenchyma detected in the provided scan/slice. Verify anatomical slice level.",
        )

    if not tumor_detected:
        if max_tumor_prob >= 0.25:
            return (
                "LOW_BORDERLINE",
                f"Liver segmented cleanly with no lesion crossing threshold (peak sub-threshold signal={max_tumor_prob:.2f}). Correlate with LFT blood markers.",
            )
        return (
            "LOW",
            f"Liver segmented cleanly with no focal lesion detected (max tumor probability={max_tumor_prob:.2f}).",
        )

    if tumor_ratio_pct >= 2.0 or lesion_count >= 3 or (tumor_ratio_pct >= 0.5 and max_tumor_prob >= 0.90):
        tier = "HIGH"
    else:
        tier = "MODERATE"

    summary = (
        f"Suspicious focal liver lesion(s) detected ({lesion_count} cluster(s) on peak slice; "
        f"lesion-to-liver burden={tumor_ratio_pct:.2f}%; peak confidence={max_tumor_prob:.2f}). "
        f"Combine with tabular blood-panel risk and clinical guidelines for triage."
    )
    return tier, summary


class LiverVisionTool:
    """Tool 1 wrapper around the Champion 2.5D U-Net for CT liver/tumor inference."""

    def __init__(
        self,
        weights_path: str | Path = DEFAULT_WEIGHTS,
        config_path: str | Path = DEFAULT_CONFIG,
        device: str | None = None,
        liver_thresh: float = 0.50,
        tumor_thresh: float = 0.40,
        min_tumor_pixels: int = 15,
        liver_dilation_px: int = 2,
    ):
        weights_path = ensure_champion_weights(weights_path)
        self.weights_path = Path(weights_path)
        self.config_path = Path(config_path)
        if not self.weights_path.exists():
            raise FileNotFoundError(f"Champion weights not found: {self.weights_path}")

        self.encoder_name = "resnet34"
        self.run_id = self.weights_path.stem
        if self.config_path.exists():
            cfg = json.loads(self.config_path.read_text())
            self.encoder_name = cfg.get("encoder", self.encoder_name)
            self.run_id = cfg.get("run_id", self.run_id)

        self.device = torch.device(
            device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.liver_thresh = liver_thresh
        self.tumor_thresh = tumor_thresh
        self.min_tumor_pixels = min_tumor_pixels
        self.liver_dilation_px = liver_dilation_px

        self.model = smp.Unet(
            encoder_name=self.encoder_name,
            encoder_weights=None,
            in_channels=3,
            classes=3,
        ).to(self.device)
        self.model.load_state_dict(
            torch.load(self.weights_path, map_location=self.device, weights_only=True)
        )
        self.model.eval()

    @torch.no_grad()
    def _infer_batch(self, batch_tensor: torch.Tensor) -> np.ndarray:
        logits = self.model(batch_tensor.to(self.device))
        probs = torch.softmax(logits, dim=1)
        return probs.cpu().numpy()

    def predict_slice(
        self,
        image_path: str | Path,
        output_dir: str | Path = DEFAULT_OUT_DIR,
    ) -> dict[str, Any]:
        """Run inference on a single 2.5D RGB PNG/JPG CT slice."""
        img_path = Path(image_path)
        img_bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise FileNotFoundError(f"Could not read image: {img_path}")

        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        center_gray = img_rgb[:, :, 1]  # Channel 1 is the center slice z in 2.5D RGB

        tensor = preprocess_rgb_slice(img_rgb).unsqueeze(0)
        probs = self._infer_batch(tensor)[0]

        post = postprocess_probabilities(
            probs,
            liver_thresh=self.liver_thresh,
            tumor_thresh=self.tumor_thresh,
            min_tumor_pixels=self.min_tumor_pixels,
            liver_dilation_px=self.liver_dilation_px,
        )

        liver_px = int((post["final_mask"] >= 1).sum())
        tumor_px = int(post["tumor_mask"].sum())
        liver_detected = liver_px > 0
        tumor_detected = tumor_px > 0

        max_tumor_prob = float(post["masked_tumor_prob"].max()) if liver_detected else 0.0
        mean_tumor_prob = (
            float(post["masked_tumor_prob"][post["tumor_mask"]].mean()) if tumor_detected else 0.0
        )
        tumor_ratio_pct = (100.0 * tumor_px / liver_px) if liver_detected else 0.0

        tier, summary = assign_imaging_risk_tier(
            liver_detected=liver_detected,
            tumor_detected=tumor_detected,
            max_tumor_prob=max_tumor_prob,
            tumor_ratio_pct=tumor_ratio_pct,
            lesion_count=post["lesion_count"],
        )

        out_dir = Path(output_dir)
        overlay_path = save_overlay_figure(
            ct_gray=center_gray,
            final_mask=post["final_mask"],
            tumor_prob=post["masked_tumor_prob"],
            out_path=out_dir / f"{img_path.stem}_overlay.png",
            title_suffix=f" ({img_path.name})",
        )

        return {
            "status": "success",
            "input_path": str(img_path),
            "input_type": "2.5d_slice",
            "model_info": {
                "run_id": self.run_id,
                "encoder": self.encoder_name,
                "weights_path": str(self.weights_path),
                "device": str(self.device),
            },
            "thresholds": {
                "liver_thresh": self.liver_thresh,
                "tumor_thresh": self.tumor_thresh,
                "min_tumor_pixels": self.min_tumor_pixels,
                "liver_dilation_px": self.liver_dilation_px,
            },
            "liver_detected": liver_detected,
            "tumor_detected": tumor_detected,
            "imaging_risk_tier": tier,
            "max_tumor_probability": round(max_tumor_prob, 4),
            "mean_lesion_probability": round(mean_tumor_prob, 4),
            "liver_area_pixels": liver_px,
            "tumor_area_pixels": tumor_px,
            "tumor_to_liver_ratio_pct": round(tumor_ratio_pct, 3),
            "lesion_count": int(post["lesion_count"]),
            "overlay_path": str(overlay_path),
            "clinical_summary": summary,
        }

    def predict_nifti(
        self,
        nifti_path: str | Path,
        output_dir: str | Path = DEFAULT_OUT_DIR,
        batch_size: int = 16,
        orientation: str = "canonical",
    ) -> dict[str, Any]:
        """Run 2.5D slice-by-slice inference across an entire 3D NIfTI (.nii/.nii.gz) CT volume."""
        vol_path = Path(nifti_path)
        if not vol_path.exists():
            raise FileNotFoundError(f"NIfTI volume not found: {vol_path}")

        vol = load_nifti_volume(vol_path, orientation=orientation)

        num_slices = vol.shape[2]
        windowed = np.stack([window_hu_to_uint8(vol[:, :, z]) for z in range(num_slices)], axis=0)

        # Build 2.5D [z-1, z, z+1] RGB stacks
        tensors = []
        for z in range(num_slices):
            z_prev = max(0, z - 1)
            z_next = min(num_slices - 1, z + 1)
            rgb = np.stack([windowed[z_prev], windowed[z], windowed[z_next]], axis=-1)
            tensors.append(preprocess_rgb_slice(rgb))

        total_liver_px = 0
        total_tumor_px = 0
        liver_slices = 0
        tumor_slices = 0
        global_max_prob = 0.0
        weighted_prob_sum = 0.0

        peak_slice_idx = num_slices // 2
        peak_score = -1.0
        peak_payload = None

        for start in range(0, num_slices, batch_size):
            batch = torch.stack(tensors[start : start + batch_size], dim=0)
            probs_batch = self._infer_batch(batch)

            for offset, probs in enumerate(probs_batch):
                z = start + offset
                post = postprocess_probabilities(
                    probs,
                    liver_thresh=self.liver_thresh,
                    tumor_thresh=self.tumor_thresh,
                    min_tumor_pixels=self.min_tumor_pixels,
                    liver_dilation_px=self.liver_dilation_px,
                )

                l_px = int((post["final_mask"] >= 1).sum())
                t_px = int(post["tumor_mask"].sum())
                s_max_prob = float(post["masked_tumor_prob"].max()) if l_px > 0 else 0.0

                if l_px > 0:
                    liver_slices += 1
                    total_liver_px += l_px
                if t_px > 0:
                    tumor_slices += 1
                    total_tumor_px += t_px
                    weighted_prob_sum += float(post["masked_tumor_prob"][post["tumor_mask"]].sum())

                global_max_prob = max(global_max_prob, s_max_prob)

                # Rank peak slice: prioritize largest tumor area, else largest liver cross-section
                slice_rank = (t_px * 100.0 + s_max_prob) if t_px > 0 else (l_px * 1e-4)
                if slice_rank > peak_score:
                    peak_score = slice_rank
                    peak_slice_idx = z
                    peak_payload = post

        liver_detected = total_liver_px > 0
        tumor_detected = total_tumor_px > 0
        mean_lesion_prob = (weighted_prob_sum / total_tumor_px) if tumor_detected else 0.0
        tumor_ratio_pct = (100.0 * total_tumor_px / total_liver_px) if liver_detected else 0.0
        peak_lesion_count = int(peak_payload["lesion_count"]) if peak_payload else 0

        tier, summary = assign_imaging_risk_tier(
            liver_detected=liver_detected,
            tumor_detected=tumor_detected,
            max_tumor_prob=global_max_prob,
            tumor_ratio_pct=tumor_ratio_pct,
            lesion_count=peak_lesion_count,
        )

        clean_stem = vol_path.name.replace(".nii.gz", "").replace(".nii", "")
        out_dir = Path(output_dir)
        overlay_path = save_overlay_figure(
            ct_gray=windowed[peak_slice_idx],
            final_mask=peak_payload["final_mask"],
            tumor_prob=peak_payload["masked_tumor_prob"],
            out_path=out_dir / f"{clean_stem}_z{peak_slice_idx:03d}_overlay.png",
            title_suffix=f" ({clean_stem} | z={peak_slice_idx})",
        )

        return {
            "status": "success",
            "input_path": str(vol_path),
            "input_type": "nifti_3d_volume",
            "model_info": {
                "run_id": self.run_id,
                "encoder": self.encoder_name,
                "weights_path": str(self.weights_path),
                "device": str(self.device),
            },
            "thresholds": {
                "liver_thresh": self.liver_thresh,
                "tumor_thresh": self.tumor_thresh,
                "min_tumor_pixels": self.min_tumor_pixels,
                "liver_dilation_px": self.liver_dilation_px,
            },
            "total_slices": int(num_slices),
            "liver_slice_count": int(liver_slices),
            "tumor_slice_count": int(tumor_slices),
            "most_suspicious_slice": int(peak_slice_idx),
            "liver_detected": liver_detected,
            "tumor_detected": tumor_detected,
            "imaging_risk_tier": tier,
            "max_tumor_probability": round(global_max_prob, 4),
            "mean_lesion_probability": round(mean_lesion_prob, 4),
            "liver_area_pixels": int(total_liver_px),
            "tumor_area_pixels": int(total_tumor_px),
            "tumor_to_liver_ratio_pct": round(tumor_ratio_pct, 3),
            "lesion_count": peak_lesion_count,
            "overlay_path": str(overlay_path),
            "clinical_summary": summary,
        }

    def predict(
        self,
        input_path: str | Path,
        output_dir: str | Path = DEFAULT_OUT_DIR,
        orientation: str = "canonical",
    ) -> dict[str, Any]:
        """Auto-route PNG/JPG slices vs. 3D NIfTI volumes."""
        path = Path(input_path)
        name_lower = path.name.lower()
        if name_lower.endswith(".nii") or name_lower.endswith(".nii.gz"):
            return self.predict_nifti(path, output_dir=output_dir, orientation=orientation)
        return self.predict_slice(path, output_dir=output_dir)


def main():
    parser = argparse.ArgumentParser(
        description="Tool 1: Run Champion Liver/Tumor U-Net inference with post-processing."
    )
    parser.add_argument("--input", required=True, help="Path to a 2.5D CT slice (.png) or 3D volume (.nii/.nii.gz)")
    parser.add_argument("--weights", default=str(DEFAULT_WEIGHTS), help="Path to model .pth weights")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG), help="Path to model config .json")
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR), help="Directory for overlay and JSON report")
    parser.add_argument("--tumor-thresh", type=float, default=0.40, help="Tumor probability cutoff (default: 0.40)")
    parser.add_argument("--min-pixels", type=int, default=15, help="Drop tumor specks smaller than this pixel area")
    args = parser.parse_args()

    tool = LiverVisionTool(
        weights_path=args.weights,
        config_path=args.config,
        tumor_thresh=args.tumor_thresh,
        min_tumor_pixels=args.min_pixels,
    )
    result = tool.predict(args.input, output_dir=args.out_dir)

    in_path = Path(args.input)
    clean_stem = in_path.name.replace(".nii.gz", "").replace(".nii", "")
    clean_stem = Path(clean_stem).stem
    report_path = Path(args.out_dir) / f"{clean_stem}_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(result, indent=2))

    print(json.dumps(result, indent=2))
    print(f"\nSaved JSON report to: {report_path}")


if __name__ == "__main__":
    main()
