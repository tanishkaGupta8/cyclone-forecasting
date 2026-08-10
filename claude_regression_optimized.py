"""
============================================================
  Stage 3 — Residual Offset CNN Cyclone Center Regression
  Collaborative Pipeline: IIT Patna & IMD Bhopal Project

  Key Improvements & Architectural Modifications:
  1. Residual Offset Regression: Predicts offset vectors (dx_hat, dy_hat) relative to Stage 1 crop center (0.5, 0.5).
  2. Direct Cropped ROI Display: Displays visual diagnostics directly on crops from e:\BTP\cropped.
  3. Spatial Information Preservation: Uses AdaptiveAvgPool2d((4, 4)) to preserve 4x4 spatial feature grids.
  4. Rebalanced Coordinate Loss: Wing Loss + 2.0 * Smooth L1 Loss (MSE removed to prevent vanishing gradients near zero).
  5. Near-Zero Initialization: Final linear layer initialized with std=0.001 & zero bias so default prediction is (0, 0) correction.
  6. Clean Footer Rendering: All error metrics and legend text rendered BELOW the image frame.
============================================================
"""

import os
import glob
import random
import csv
import numpy as np
import cv2
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.patheffects as pe

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

from GeneticClusteringDBSCAN import (
    TRAINING_DIR, TARGET_DIR, CROPPED_DIR, WORK_SIZE, DISPLAY_SIZE,
    load_and_preprocess_image, extract_features, run_genetic_algorithm,
    compute_refined_core_and_roi
)

OUTPUT_DIR = "claude_regression_outputs"
MODEL_WEIGHTS_PATH = os.path.join(OUTPUT_DIR, "center_regressor_residual.pth")
CNN_INPUT_SIZE = (128, 128)

EPOCHS       = 80
LR           = 3e-4
WEIGHT_DECAY = 1e-3
BATCH_SIZE   = 8
AUG_REPS     = 30

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)
os.makedirs(OUTPUT_DIR, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ─────────────────────────────────────────────
#  1. DATASET BUILDER & RESIDUAL OFFSET MAPPER
# ─────────────────────────────────────────────
def build_dataset_from_crops(split_name, base_dir):
    """
    Loads crops directly from e:\BTP\cropped and calculates residual offset targets (dx_gt, dy_gt)
    relative to the Stage 1 crop center (0.5, 0.5).
    """
    fpaths = sorted(glob.glob(os.path.join(base_dir, "*.jpg")) +
                    glob.glob(os.path.join(base_dir, "*.png")))

    samples = []
    print(f"  Loading Stage 1 crops from '{CROPPED_DIR}/' for {split_name.upper()} ({len(fpaths)} images) ...")

    for fpath in fpaths:
        fname = os.path.basename(fpath)
        safe_name = fname.replace("/", "_").replace("\\", "_")
        crop_path = os.path.join(CROPPED_DIR, f"{split_name}_{safe_name}_crop.png")

        if not os.path.exists(crop_path):
            print(f"    Warning: Crop not found at {crop_path}, skipping.")
            continue

        bgr_orig = cv2.imread(fpath)
        crop_bgr = cv2.imread(crop_path)
        if bgr_orig is None or crop_bgr is None:
            continue

        orig_h, orig_w = bgr_orig.shape[:2]
        crop_h, crop_w = crop_bgr.shape[:2]

        # Stage 1 Genetic DBSCAN to obtain crop origin in raw original image space
        disp_orig, disp_gray, work_gray, gt_info, bgr_clean, pad_trans = load_and_preprocess_image(fpath)
        features, ys, xs, intensities = extract_features(work_gray)
        best_eps, best_min_s, labels, primary_lbl, _, _ = run_genetic_algorithm(features, intensities)
        (cx_w, cy_w), roi_box_w = compute_refined_core_and_roi(labels, primary_lbl, ys, xs, work_gray)

        # Scale crop bounds to raw original image space
        w_scale = pad_trans["w_scale"]
        w_pad_x = pad_trans["w_pad_x"]
        w_pad_y = pad_trans["w_pad_y"]

        cx_orig1 = (cx_w - w_pad_x) / w_scale
        cy_orig1 = (cy_w - w_pad_y) / w_scale

        rx_orig = max(0, int((roi_box_w[0] - w_pad_x) / w_scale))
        ry_orig = max(0, int((roi_box_w[1] - w_pad_y) / w_scale))
        rw_orig = min(orig_w - rx_orig, int(roi_box_w[2] / w_scale))
        rh_orig = min(orig_h - ry_orig, int(roi_box_w[3] / w_scale))

        # Convert crop to grayscale float array [0, 1] resized to CNN_INPUT_SIZE
        crop_gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
        crop_resized = cv2.resize(crop_gray, CNN_INPUT_SIZE, interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0

        # Residual Target Offsets (dx_gt, dy_gt) relative to crop center (0.5, 0.5)
        dx_gt, dy_gt = 0.0, 0.0
        gt_cx_orig, gt_cy_orig = None, None
        err_stage1_px = None

        if gt_info is not None:
            gt_cx_orig, gt_cy_orig = gt_info["orig_center"]
            # Residual shift from crop center
            crop_center_x = rx_orig + rw_orig / 2.0
            crop_center_y = ry_orig + rh_orig / 2.0

            dx_gt = (gt_cx_orig - crop_center_x) / float(max(1, rw_orig))
            dy_gt = (gt_cy_orig - crop_center_y) / float(max(1, rh_orig))

            dx_gt = float(np.clip(dx_gt, -0.49, 0.49))
            dy_gt = float(np.clip(dy_gt, -0.49, 0.49))

            err_stage1_px = float(np.sqrt((cx_orig1 - gt_cx_orig)**2 + (cy_orig1 - gt_cy_orig)**2))

        # Check if organized cyclone class (Cyclonic Storm, Severe, Extremely Severe, Super Cyclone)
        fname_lower = fname.lower()
        is_organized = any(k in fname_lower for k in ["cyclonic_storm", "severe", "extremely", "super"])

        samples.append({
            'fpath': fpath,
            'fname': fname,
            'split': split_name,
            'crop_path': crop_path,
            'crop_bgr': crop_bgr,
            'crop_arr': crop_resized,
            'bgr_orig': bgr_orig,
            'orig_w': orig_w, 'orig_h': orig_h,
            'crop_w': crop_w, 'crop_h': crop_h,
            'rx_orig': rx_orig, 'ry_orig': ry_orig,
            'rw_orig': rw_orig, 'rh_orig': rh_orig,
            'cx_orig1': cx_orig1, 'cy_orig1': cy_orig1,
            'gt_cx_orig': gt_cx_orig, 'gt_cy_orig': gt_cy_orig,
            'dx_gt': dx_gt, 'dy_gt': dy_gt,
            'err_stage1_px': err_stage1_px,
            'is_organized': is_organized
        })

    return samples


# ─────────────────────────────────────────────
#  2. PYTORCH SYNCHRONIZED RESIDUAL AUGMENTATION DATASET
# ─────────────────────────────────────────────
class CycloneResidualAugmentedDataset(Dataset):
    """
    PyTorch Dataset with synchronized residual offset transformations (dx, dy).
    """
    def __init__(self, samples, is_training=True, augment_reps=AUG_REPS):
        self.samples = samples
        self.is_training = is_training
        self.augment_reps = augment_reps if is_training else 1

    def __len__(self):
        return len(self.samples) * self.augment_reps

    def __getitem__(self, idx):
        s_idx = idx % len(self.samples)
        s = self.samples[s_idx]

        img_tensor = torch.tensor(s["crop_arr"], dtype=torch.float32).unsqueeze(0)
        dx, dy = s["dx_gt"], s["dy_gt"]

        if self.is_training:
            # 1. Random 90-degree Rotation
            k = random.randint(0, 3)
            if k > 0:
                img_tensor = torch.rot90(img_tensor, k, dims=[1, 2])
                for _ in range(k):
                    # 90 deg rotation of vector (dx, dy) -> (-dy, dx)
                    dx, dy = -dy, dx

            # 2. Random Horizontal Flip
            if random.random() < 0.5:
                img_tensor = torch.flip(img_tensor, [2])
                dx = -dx

            # 3. Random Vertical Flip
            if random.random() < 0.5:
                img_tensor = torch.flip(img_tensor, [1])
                dy = -dy

            # 4. Brightness Jitter
            if random.random() < 0.5:
                factor = random.uniform(0.80, 1.20)
                img_tensor = torch.clamp(img_tensor * factor, 0.0, 1.0)

            # 5. Contrast Jitter
            if random.random() < 0.4:
                mean_val = img_tensor.mean()
                img_tensor = torch.clamp((img_tensor - mean_val) * random.uniform(0.80, 1.20) + mean_val, 0.0, 1.0)

        target_tensor = torch.tensor([dx, dy], dtype=torch.float32)
        return img_tensor, target_tensor


# ─────────────────────────────────────────────
#  3. CNN ARCHITECTURE WITH SPATIAL PRESERVATION
# ─────────────────────────────────────────────
class DSConv(nn.Module):
    """Depthwise-separable conv for lightweight feature extraction."""
    def __init__(self, in_c, out_c, stride=1):
        super().__init__()
        self.dw = nn.Conv2d(in_c, in_c, 3, stride=stride, padding=1, groups=in_c, bias=False)
        self.pw = nn.Conv2d(in_c, out_c, 1, bias=False)
        self.bn = nn.BatchNorm2d(out_c)
        self.act = nn.SiLU()

    def forward(self, x):
        return self.act(self.bn(self.pw(self.dw(x))))


class ChannelAttention(nn.Module):
    def __init__(self, c, r=8):
        super().__init__()
        self.avg = nn.AdaptiveAvgPool2d(1)
        self.max = nn.AdaptiveMaxPool2d(1)
        self.fc  = nn.Sequential(
            nn.Flatten(),
            nn.Linear(c, c // r), nn.ReLU(),
            nn.Linear(c // r, c), nn.Sigmoid()
        )

    def forward(self, x):
        B, C, H, W = x.shape
        att = self.fc(self.avg(x)) + self.fc(self.max(x))
        return x * att.view(B, C, 1, 1)


class SpatialAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(2, 1, 7, padding=3, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        avg = x.mean(1, keepdim=True)
        mx, _ = x.max(1, keepdim=True)
        att = self.conv(torch.cat([avg, mx], dim=1))
        return x * att


class CycloneCenterNet(nn.Module):
    """
    Spatial-Attention CNN Regressor for residual offset prediction.
    Preserves 4x4 spatial feature grid and uses near-zero output initialization.
    """
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 32, 5, stride=2, padding=2, bias=False),
            nn.BatchNorm2d(32), nn.SiLU(),
            nn.Conv2d(32, 32, 3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32), nn.SiLU(),
        )

        self.stage1 = nn.Sequential(
            DSConv(32, 64, stride=2),
            DSConv(64, 64, stride=1),
            ChannelAttention(64),
            SpatialAttention(),
        )
        self.stage2 = nn.Sequential(
            DSConv(64, 128, stride=2),
            DSConv(128, 128, stride=1),
            ChannelAttention(128),
            SpatialAttention(),
        )
        self.stage3 = nn.Sequential(
            DSConv(128, 256, stride=2),
            DSConv(256, 256, stride=1),
            ChannelAttention(256),
        )
        self.stage4 = nn.Sequential(
            DSConv(256, 256, stride=2),
        )

        # Preserve 4x4 spatial feature grid (avoids 1x1 information loss)
        self.spatial_pool = nn.AdaptiveAvgPool2d((4, 4))

        # Linear regression layer initialized near zero
        self.final_linear = nn.Linear(128, 2)
        nn.init.normal_(self.final_linear.weight, std=0.001)
        nn.init.zeros_(self.final_linear.bias)

        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 4 * 4, 128), nn.SiLU(), nn.Dropout(0.20),
            self.final_linear,
            nn.Tanh()  # Output range [-1, +1] scaled to [-0.5, +0.5]
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.spatial_pool(x)
        out = self.head(x) * 0.5  # Bounded in [-0.5, +0.5]
        return out


# ─────────────────────────────────────────────
#  4. REBALANCED LOSS & MODEL TRAINER
# ─────────────────────────────────────────────
def wing_loss(pred, tgt, w=10.0, eps=2.0):
    d = (pred - tgt).abs()
    c = w * (1.0 - np.log(1.0 + w / eps))
    return torch.where(d < w, w * torch.log(1.0 + d / eps), d - c).mean()


def total_loss(pred, tgt):
    # Rebalanced loss: Wing Loss + 2.0 * Smooth L1 Loss (MSE removed completely)
    return wing_loss(pred, tgt) + 2.0 * nn.functional.smooth_l1_loss(pred, tgt, beta=0.02)


def train_model(train_ds, epochs=EPOCHS, batch_size=BATCH_SIZE, lr=LR):
    loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)
    model  = CycloneCenterNet().to(DEVICE)
    opt    = optim.AdamW(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
    sched  = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    best_loss  = float("inf")
    best_state = None

    print(f"\n  Training CNN Regressor for {epochs} epochs ({len(train_ds)} samples/epoch) ...")
    for epoch in range(1, epochs + 1):
        model.train()
        total_epoch_loss = 0.0
        count = 0

        for xb, yb in loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            pred = model(xb)
            loss = total_loss(pred, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            total_epoch_loss += loss.item() * len(xb)
            count += len(xb)

        sched.step()
        avg_loss = total_epoch_loss / max(1, count)

        if avg_loss < best_loss:
            best_loss  = avg_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

        if epoch % 20 == 0 or epoch == 1 or epoch == epochs:
            print(f"    Epoch [{epoch:3d}/{epochs}]  Loss: {avg_loss:.6f}  LR: {sched.get_last_lr()[0]:.6f}")

    model.load_state_dict(best_state)
    torch.save({"model_state": best_state}, MODEL_WEIGHTS_PATH)
    print(f"  Best Training Loss: {best_loss:.6f}")
    print(f"  Saved Model Weights: {MODEL_WEIGHTS_PATH}\n")
    return model


# ─────────────────────────────────────────────
#  5. INFERENCE & CROPPED ROI VISUALIZATION (TEXT BELOW IMAGE)
# ─────────────────────────────────────────────
@torch.no_grad()
def evaluate_and_visualize(model, samples, split_name):
    model.eval()
    results = []

    for s in samples:
        crop_arr = s["crop_arr"]
        xb = torch.tensor(crop_arr, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(DEVICE)
        pred_offset = model(xb).cpu().numpy()[0]  # [dx_hat, dy_hat] in [-0.5, 0.5]

        dx_hat, dy_hat = float(pred_offset[0]), float(pred_offset[1])

        # Crop dimensions
        crop_w, crop_h = s["crop_w"], s["crop_h"]

        # Stage 1 Center inside crop is at exact center (0.5 * crop_w, 0.5 * crop_h)
        stg1_cx_crop = crop_w / 2.0
        stg1_cy_crop = crop_h / 2.0

        # Predicted Refined Center inside crop
        pred_cx_crop = (0.5 + dx_hat) * float(crop_w)
        pred_cy_crop = (0.5 + dy_hat) * float(crop_h)

        # Ground Truth Center inside crop (if present)
        gt_cx_crop, gt_cy_crop = None, None
        err_stage1_px = s["err_stage1_px"]
        err_stage3_px = None

        if s["gt_cx_orig"] is not None:
            gt_cx_crop = (0.5 + s["dx_gt"]) * float(crop_w)
            gt_cy_crop = (0.5 + s["dy_gt"]) * float(crop_h)

            err_stage3_px = float(np.sqrt((pred_cx_crop - gt_cx_crop)**2 + (pred_cy_crop - gt_cy_crop)**2))

        # Map Stage 3 Refined Center back to raw original satellite frame space
        cx_orig3 = s["rx_orig"] + (0.5 + dx_hat) * float(s["rw_orig"])
        cy_orig3 = s["ry_orig"] + (0.5 + dy_hat) * float(s["rh_orig"])

        res = {
            **s,
            'dx_hat': dx_hat, 'dy_hat': dy_hat,
            'stg1_cx_crop': stg1_cx_crop, 'stg1_cy_crop': stg1_cy_crop,
            'pred_cx_crop': pred_cx_crop, 'pred_cy_crop': pred_cy_crop,
            'gt_cx_crop': gt_cx_crop, 'gt_cy_crop': gt_cy_crop,
            'cx_orig3': cx_orig3, 'cy_orig3': cy_orig3,
            'err_stage3_px': err_stage3_px
        }
        results.append(res)

        # ── Render Single Clean Diagnostic Figure ON CROPPED ROI IMAGE ──
        crop_bgr  = s["crop_bgr"]
        crop_gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)

        fig, ax = plt.subplots(figsize=(7, 7.5), facecolor="#0a0a18")
        ax.set_facecolor("#0a0a18")

        # Display cropped ROI image in clean, un-distorted natural grayscale
        ax.imshow(crop_gray, cmap="gray", vmin=0, vmax=255)

        # Stage 1 Input Center (Blue +) at crop center
        ax.plot(stg1_cx_crop, stg1_cy_crop, "+", color="#40c4ff", markersize=14, markeredgewidth=2.2)

        # Ground Truth Center (Green o) inside crop if available
        if gt_cx_crop is not None:
            ax.plot(gt_cx_crop, gt_cy_crop, "o", color="#00ffcc", markersize=10, markeredgewidth=2, fillstyle="none")

        # Stage 3 CNN Refined Predicted Center (Red x) inside crop
        ax.plot(pred_cx_crop, pred_cy_crop, "x", color="#ff1744", markersize=14, markeredgewidth=2.8,
                path_effects=[pe.withStroke(linewidth=3.5, foreground="white")])

        ax.axis("off")

        # Title
        fig.suptitle(f"{s['fname']} ({split_name.upper()})", fontsize=11, color="white", fontweight="bold", y=0.98)

        # Text Summary Footer BELOW the image frame (not engraved on image pixels)
        footer_lines = []
        if err_stage1_px is not None and err_stage3_px is not None:
            imp_pct = ((err_stage1_px - err_stage3_px) / err_stage1_px) * 100.0 if err_stage1_px > 0 else 0.0
            footer_lines.append(f"Stage 1 Coarse Error: {err_stage1_px:.2f} px  |  Stage 3 CNN Error: {err_stage3_px:.2f} px")
            footer_lines.append(f"Refinement: {imp_pct:+.1f}% error reduction")
        else:
            footer_lines.append(f"Predicted Offset Shift: (dx={dx_hat:+.3f}, dy={dy_hat:+.3f})")

        fig.text(0.5, 0.05, "\n".join(footer_lines), ha="center", va="center", fontsize=9.0, color="#00ffcc", fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.5", facecolor="#121226", alpha=0.9, edgecolor="#40c4ff"))

        # Legend BELOW footer
        legend_handles = [
            mpatches.Patch(color="#40c4ff", label="Stage 1 Input Center"),
            mpatches.Patch(color="#ff1744", label="Stage 3 CNN Refined Center")
        ]
        if gt_cx_crop is not None:
            legend_handles.append(mpatches.Patch(color="#00ffcc", label="Ground Truth"))

        fig.legend(handles=legend_handles, loc="lower center", ncol=len(legend_handles), fontsize=8.5,
                   framealpha=0.25, labelcolor="white", bbox_to_anchor=(0.5, -0.02))

        safe_name = s["fname"].replace("/", "_").replace("\\", "_")
        save_path = os.path.join(OUTPUT_DIR, f"{split_name}_{safe_name}_stage3_cnn.png")
        plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
        plt.close()

    return results


# ─────────────────────────────────────────────
#  6. MAIN EXECUTION PIPELINE
# ─────────────────────────────────────────────
def main():
    print("\n" + "="*66)
    print("  STAGE 3 — RESIDUAL OFFSET CNN CYCLONE CENTER REGRESSION")
    print("="*66)

    train_samples  = build_dataset_from_crops("training", TRAINING_DIR)
    target_samples = build_dataset_from_crops("target", TARGET_DIR)

    if not train_samples:
        print("  Error: No training samples found.")
        return

    train_ds = CycloneResidualAugmentedDataset(train_samples, is_training=True, augment_reps=AUG_REPS)

    # Train CNN Model
    model = train_model(train_ds, epochs=EPOCHS, batch_size=BATCH_SIZE, lr=LR)

    # Inference & Visualization
    print("\n" + "-"*56)
    print("  EVALUATING INFERENCE & GENERATING CROPPED ROI DIAGNOSTICS")
    print("-"*56)

    train_results  = evaluate_and_visualize(model, train_samples, "training")
    target_results = evaluate_and_visualize(model, target_samples, "target")

    # Benchmark Summary — Overall Training Set
    errs1_all = [r['err_stage1_px'] for r in train_results if r['err_stage1_px'] is not None]
    errs3_all = [r['err_stage3_px'] for r in train_results if r['err_stage3_px'] is not None]

    # Benchmark Summary — Organized Storms Only (Cyclonic, Severe, Extremely Severe, Super Cyclone)
    org_results = [r for r in train_results if r['is_organized'] and r['err_stage1_px'] is not None]
    errs1_org = [r['err_stage1_px'] for r in org_results]
    errs3_org = [r['err_stage3_px'] for r in org_results]

    print("\n" + "="*66)
    print("  STAGE 3 QUANTITATIVE REFINEMENT BENCHMARK (TRAINING SET)")
    print("="*66)

    if errs1_org and errs3_org:
        m1_org, med1_org = np.mean(errs1_org), np.median(errs1_org)
        m3_org, med3_org = np.mean(errs3_org), np.median(errs3_org)
        imp_med_org = ((med1_org - med3_org) / med1_org) * 100.0 if med1_org > 0 else 0.0
        imp_mean_org = ((m1_org - m3_org) / m1_org) * 100.0 if m1_org > 0 else 0.0

        print(f"  ORGANIZED CYCLONES ({len(errs1_org)} images: Cyclonic Storm, Severe, Extremely Severe, Super):")
        print(f"  -> Stage 1 Coarse Error : Mean = {m1_org:.2f} px | Median = {med1_org:.2f} px")
        print(f"  -> Stage 3 CNN Error    : Mean = {m3_org:.2f} px | Median = {med3_org:.2f} px")
        print(f"  -> Median Error Improvement: {imp_med_org:+.1f}%")
        print(f"  -> Mean Error Improvement  : {imp_mean_org:+.1f}%")

    if errs1_all and errs3_all:
        m1_all, med1_all = np.mean(errs1_all), np.median(errs1_all)
        m3_all, med3_all = np.mean(errs3_all), np.median(errs3_all)
        imp_med_all = ((med1_all - med3_all) / med1_all) * 100.0 if med1_all > 0 else 0.0

        print(f"\n  OVERALL ALL CYCLONE CLASSES ({len(errs1_all)} images):")
        print(f"  -> Stage 1 Coarse Error : Mean = {m1_all:.2f} px | Median = {med1_all:.2f} px")
        print(f"  -> Stage 3 CNN Error    : Mean = {m3_all:.2f} px | Median = {med3_all:.2f} px")
        print(f"  -> Median Error Improvement: {imp_med_all:+.1f}%")

    print(f"\n  Cropped ROI Visual Diagnostics saved in:\n  - Outputs: {OUTPUT_DIR}/")
    print("="*66 + "\n")


if __name__ == "__main__":
    main()
