"""
============================================================
  Stage 2 & Stage 3 Pipeline — End-to-End Execution
  Collaborative Pipeline: IIT Patna & IMD Bhopal Project

  Pipeline Workflow:
  1. Stage 1 Integration: Loads coarse centers (x_stage1, y_stage1) from Genetic DBSCAN.
  2. Stage 2 ROI Extraction: Prepares standardized 128x128 ROI patches and target offsets.
  3. Stage 3 Model Training: Trains Spatial-Attention CNN Regressor with online data augmentation.
  4. Refined Center Localization: Predicts sub-pixel offsets (dx_hat, dy_hat) to compute (x_refined, y_refined).
  5. Export for Stage 4: Saves refined 128x128 crops in cropped_stage3/ ready for ViT Intensity Classifier.
============================================================
"""

import os
import glob
import numpy as np
import cv2
import torch
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.patheffects as pe

from GeneticClusteringDBSCAN import (
    TRAINING_DIR, TARGET_DIR, WORK_SIZE, DISPLAY_SIZE,
    load_and_preprocess_image, extract_features, run_genetic_algorithm,
    compute_refined_core_and_roi
)
from stage2_roi_dataset import extract_roi_patch, compute_target_offset, CycloneROIDataset, PATCH_SIZE
from stage3_cnn_regressor import train_stage3_cnn, load_trained_stage3_model, CycloneCenterCNN, MODEL_WEIGHTS_PATH

STAGE3_OUTPUT_DIR = "stage3_refined_outputs"
CROPPED_STAGE3_DIR = "cropped_stage3"

os.makedirs(STAGE3_OUTPUT_DIR, exist_ok=True)
os.makedirs(CROPPED_STAGE3_DIR, exist_ok=True)


# ─────────────────────────────────────────────
#  1. COLLECT STAGE 1 COARSE LOCATIONS & STAGE 2 SAMPLES
# ─────────────────────────────────────────────
def collect_stage1_and_stage2_data(base_dir, split_name):
    """
    Runs Stage 1 Genetic DBSCAN to obtain coarse centers (cx_w, cy_w) and extracts Stage 2 ROI patches.
    """
    fpaths = sorted(glob.glob(os.path.join(base_dir, "*.jpg")) +
                    glob.glob(os.path.join(base_dir, "*.png")))

    dataset_samples = []
    metadata_list   = []

    print(f"  Collecting Stage 1 coarse centers & Stage 2 ROIs for {split_name.upper()} ({len(fpaths)} images) ...")

    for idx, fpath in enumerate(fpaths):
        fname = os.path.basename(fpath)
        disp_orig, disp_gray, work_gray, gt_info, bgr_orig, pad_trans = load_and_preprocess_image(fpath)

        # Stage 1 Genetic DBSCAN
        features, ys, xs, intensities = extract_features(work_gray)
        best_eps, best_min_s, labels, primary_lbl, best_score, _ = run_genetic_algorithm(features, intensities)

        # Stage 1 Coarse Centroid (Work scale: 128x128)
        (cx_w1, cy_w1), _ = compute_refined_core_and_roi(labels, primary_lbl, ys, xs, work_gray)

        # Stage 2 ROI Patch Extraction (128x128 centered at cx_w1, cy_w1)
        roi_patch = extract_roi_patch(work_gray, cx_w1, cy_w1, patch_size=PATCH_SIZE)

        offset = np.zeros(2, dtype=np.float32)
        if gt_info is not None:
            gt_cx_w, gt_cy_w = gt_info["work_center"]
            offset = compute_target_offset(cx_w1, cy_w1, gt_cx_w, gt_cy_w, patch_size=PATCH_SIZE)

        dataset_samples.append({
            'patch': roi_patch,
            'offset': offset,
            'img_name': fname
        })

        metadata_list.append({
            'fpath': fpath,
            'fname': fname,
            'disp_orig': disp_orig,
            'work_gray': work_gray,
            'bgr_orig': bgr_orig,
            'gt_info': gt_info,
            'pad_trans': pad_trans,
            'cx_w1': cx_w1,
            'cy_w1': cy_w1,
            'roi_patch': roi_patch
        })

    return dataset_samples, metadata_list


# ─────────────────────────────────────────────
#  2. STAGE 3 CNN INFERENCE & REFINED CENTROID
# ─────────────────────────────────────────────
def predict_refined_centers(model, device, metadata_list):
    """
    Runs Stage 3 CNN inference on Stage 2 ROI patches to predict refined centers.
    """
    model.eval()
    refined_results = []

    with torch.no_grad():
        for meta in metadata_list:
            patch = meta['roi_patch']
            patch_tensor = torch.from_numpy(patch).unsqueeze(0).unsqueeze(0).float().to(device)

            pred_offset = model(patch_tensor).cpu().numpy()[0]  # [dx_hat, dy_hat]
            dx_hat, dy_hat = float(pred_offset[0]), float(pred_offset[1])

            # Convert normalized offset back to Work scale (128x128)
            cx_w1, cy_w1 = meta['cx_w1'], meta['cy_w1']
            cx_w3 = cx_w1 + dx_hat * float(PATCH_SIZE)
            cy_w3 = cy_w1 + dy_hat * float(PATCH_SIZE)

            # Clamp work coordinates to canvas bounds
            cx_w3 = max(0.0, min(float(WORK_SIZE[0]), cx_w3))
            cy_w3 = max(0.0, min(float(WORK_SIZE[1]), cy_w3))

            # Scale to Display scale (256x256)
            scale_x, scale_y = DISPLAY_SIZE[0] / float(WORK_SIZE[0]), DISPLAY_SIZE[1] / float(WORK_SIZE[1])
            cx_d1, cy_d1 = cx_w1 * scale_x, cy_w1 * scale_y
            cx_d3, cy_d3 = cx_w3 * scale_x, cy_w3 * scale_y

            # Scale back to unpadded Native Original Image coordinates
            pad_trans = meta['pad_trans']
            w_scale = pad_trans["w_scale"]
            w_pad_x = pad_trans["w_pad_x"]
            w_pad_y = pad_trans["w_pad_y"]

            cx_orig1 = (cx_w1 - w_pad_x) / w_scale
            cy_orig1 = (cy_w1 - w_pad_y) / w_scale
            cx_orig3 = (cx_w3 - w_pad_x) / w_scale
            cy_orig3 = (cy_w3 - w_pad_y) / w_scale

            # Distance Errors if GT is present
            gt_info = meta['gt_info']
            err_px1, err_px3 = None, None
            norm_pct1, norm_pct3 = None, None

            if gt_info is not None:
                gt_cx_d, gt_cy_d = gt_info["disp_center"]
                err_px1 = float(np.sqrt((cx_d1 - gt_cx_d)**2 + (cy_d1 - gt_cy_d)**2))
                err_px3 = float(np.sqrt((cx_d3 - gt_cx_d)**2 + (cy_d3 - gt_cy_d)**2))
                norm_pct1 = (err_px1 / float(DISPLAY_SIZE[0])) * 100.0
                norm_pct3 = (err_px3 / float(DISPLAY_SIZE[0])) * 100.0

            refined_results.append({
                'meta': meta,
                'dx_hat': dx_hat, 'dy_hat': dy_hat,
                'cx_w3': cx_w3, 'cy_w3': cy_w3,
                'cx_d1': cx_d1, 'cy_d1': cy_d1,
                'cx_d3': cx_d3, 'cy_d3': cy_d3,
                'cx_orig3': cx_orig3, 'cy_orig3': cy_orig3,
                'err_px1': err_px1, 'err_px3': err_px3,
                'norm_pct1': norm_pct1, 'norm_pct3': norm_pct3
            })

    return refined_results


# ─────────────────────────────────────────────
#  3. VISUAL DIAGNOSTICS & STAGE 4 CROP EXPORT
# ─────────────────────────────────────────────
def visualize_and_export_stage3(refined_results, split_name):
    """
    Renders 3-panel visualization diagnostic plots and exports Stage 3 refined crops for Stage 4 ViT.
    """
    for res in refined_results:
        meta  = res['meta']
        fname = meta['fname']
        split = split_name

        bgr_orig  = meta['bgr_orig']
        disp_orig = meta['disp_orig']
        gt_info   = meta['gt_info']

        cx_d1, cy_d1 = res['cx_d1'], res['cy_d1']
        cx_d3, cy_d3 = res['cx_d3'], res['cy_d3']
        cx_orig3, cy_orig3 = res['cx_orig3'], res['cy_orig3']

        # Extract Refined 128x128 ROI Crop for Stage 4 ViT input
        work_gray = meta['work_gray']
        cx_w3, cy_w3 = res['cx_w3'], res['cy_w3']
        refined_roi_patch = extract_roi_patch(work_gray, cx_w3, cy_w3, patch_size=PATCH_SIZE)

        # Export Stage 3 Refined Crop to cropped_stage3/
        pad_trans = meta['pad_trans']
        w_scale = pad_trans["w_scale"]
        w_pad_x = pad_trans["w_pad_x"]
        w_pad_y = pad_trans["w_pad_y"]

        orig_h, orig_w = bgr_orig.shape[:2]
        crop_size_orig = int(round(PATCH_SIZE / w_scale))

        rx1_orig = max(0, int(round((cx_w3 - w_pad_x) / w_scale - crop_size_orig / 2.0)))
        ry1_orig = max(0, int(round((cy_w3 - w_pad_y) / w_scale - crop_size_orig / 2.0)))
        rx2_orig = min(orig_w, rx1_orig + crop_size_orig)
        ry2_orig = min(orig_h, ry1_orig + crop_size_orig)

        stage3_crop_bgr = bgr_orig[ry1_orig:ry2_orig, rx1_orig:rx2_orig]
        safe_name = fname.replace("/", "_").replace("\\", "_")
        crop_save_path = os.path.join(CROPPED_STAGE3_DIR, f"{split}_{safe_name}_stage3_crop.png")

        if stage3_crop_bgr.size > 0:
            cv2.imwrite(crop_save_path, stage3_crop_bgr)

        # ── Render 3-Panel Figure ──────────────────────────────────
        fig = plt.figure(figsize=(18, 5.5), facecolor="#0a0a18")
        gs  = fig.add_gridspec(1, 3, wspace=0.12)
        axes = [fig.add_subplot(gs[i]) for i in range(3)]

        fig.suptitle(f"Stage 3 Refined Localization: {fname} ({split.upper()})", fontsize=11, color="#bbbbdd", fontweight="bold", y=1.01)

        # Panel 1 — Original IR Image & Center Comparison
        axes[0].imshow(disp_orig, cmap="gray", vmin=0, vmax=1)
        axes[0].set_title("Original Satellite IR Image", fontsize=11, fontweight="bold", color="white", pad=8)

        # Stage 1 Center (Blue)
        axes[0].plot(cx_d1, cy_d1, "+", color="#40c4ff", markersize=12, markeredgewidth=2)

        # Stage 3 Refined Center (Red)
        axes[0].plot(cx_d3, cy_d3, "x", color="#ff1744", markersize=14, markeredgewidth=2.5,
                     path_effects=[pe.withStroke(linewidth=3, foreground="white")])

        if gt_info is not None:
            gcx, gcy = gt_info["disp_center"]
            gx, gy, gw, gh = gt_info["disp_box"]
            axes[0].add_patch(mpatches.Rectangle((gx, gy), gw, gh, fill=False, edgecolor="#00ffcc", linewidth=1.5, linestyle="--"))
            axes[0].plot(gcx, gcy, "o", color="#00ffcc", markersize=6, fillstyle="none", markeredgewidth=1.8)
            axes[0].text(10, 246, f"Stg1 Err: {res['err_px1']:.1f}px | Stg3 Err: {res['err_px3']:.1f}px",
                         color="#00ffcc", fontsize=8.5, fontweight="bold",
                         bbox=dict(boxstyle="round,pad=0.3", facecolor="#0a1a1a", alpha=0.85, edgecolor="#00ffcc"))

        axes[0].axis("off")

        # Panel 2 — Stage 2 ROI Input Patch (128x128)
        axes[1].imshow(meta['roi_patch'], cmap="gray", vmin=0, vmax=1)
        axes[1].set_title("Stage 2 ROI Patch Input (128x128)", fontsize=11, fontweight="bold", color="white", pad=8)

        # Center of ROI patch is at (64, 64)
        axes[1].plot(64, 64, "+", color="#40c4ff", markersize=10, markeredgewidth=1.8)
        pred_cx_roi = 64 + res['dx_hat'] * 128
        pred_cy_roi = 64 + res['dy_hat'] * 128
        axes[1].plot(pred_cx_roi, pred_cy_roi, "x", color="#ff1744", markersize=12, markeredgewidth=2)
        axes[1].text(64, 120, f"Predicted Offset: (dx={res['dx_hat']:.3f}, dy={res['dy_hat']:.3f})",
                     color="white", fontsize=8, ha="center",
                     bbox=dict(boxstyle="round,pad=0.2", facecolor="#121226", alpha=0.8, edgecolor="#40c4ff"))
        axes[1].axis("off")

        # Panel 3 — Stage 3 Refined Crop (Ready for Stage 4 ViT)
        axes[2].imshow(refined_roi_patch, cmap="magma", vmin=0, vmax=1)
        axes[2].set_title("Stage 3 Refined Crop (For ViT)", fontsize=11, fontweight="bold", color="white", pad=8)
        axes[2].plot(64, 64, "+", color="#ff1744", markersize=14, markeredgewidth=2.5,
                     path_effects=[pe.withStroke(linewidth=3, foreground="white")])
        axes[2].text(64, 14, f"Refined Center: ({int(cx_orig3)}, {int(cy_orig3)})", color="white", fontsize=8.5,
                     fontweight="bold", ha="center", path_effects=[pe.withStroke(linewidth=2, foreground="black")])
        axes[2].axis("off")

        # Legend
        handles = [
            mpatches.Patch(color="#40c4ff", label="Stage 1 Coarse Center"),
            mpatches.Patch(color="#ff1744", label="Stage 3 Refined Center")
        ]
        if gt_info is not None:
            handles.append(mpatches.Patch(color="#00ffcc", label="Ground Truth"))

        fig.legend(handles=handles, loc="lower center", ncol=len(handles), fontsize=8.5,
                   framealpha=0.2, labelcolor="white", bbox_to_anchor=(0.5, -0.05))

        out_visual_path = os.path.join(STAGE3_OUTPUT_DIR, f"{split}_{safe_name}_stage3_refined.png")
        plt.savefig(out_visual_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
        plt.close()

    print(f"  Saved Stage 3 Visual Diagnostics to: {STAGE3_OUTPUT_DIR}/")
    print(f"  Saved Stage 3 Refined Crops to      : {CROPPED_STAGE3_DIR}/")


# ─────────────────────────────────────────────
#  4. MAIN PIPELINE EXECUTION
# ─────────────────────────────────────────────
def main():
    print("\n" + "="*66)
    print("  STAGE 2 & STAGE 3 PIPELINE — CNN CENTER REGRESSION & REFINEMENT")
    print("="*66)

    # 1. Collect Stage 1 coarse centers & Stage 2 ROIs
    train_samples, train_meta = collect_stage1_and_stage2_data(TRAINING_DIR, "training")
    target_samples, target_meta = collect_stage1_and_stage2_data(TARGET_DIR, "target")

    # 2. Build Stage 2 Augmented PyTorch Dataset
    train_dataset = CycloneROIDataset(train_samples, is_training=True, augment_factor=30)
    print(f"\n  Built Stage 2 Augmented Dataset: {len(train_dataset)} training samples created.")

    # 3. Train Stage 3 Spatial-Attention CNN Regressor
    print("\n" + "-"*56)
    print("  TRAINING STAGE 3 SPATIAL-ATTENTION CNN REGRESSOR")
    print("-"*56)
    model = train_stage3_cnn(train_dataset, epochs=60, batch_size=16, lr=1e-3, save_path=MODEL_WEIGHTS_PATH)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 4. Predict Refined Centers on Training & Target Subsets
    print("\n" + "-"*56)
    print("  RUNNING STAGE 3 REFINED INFERENCE")
    print("-"*56)
    train_refined = predict_refined_centers(model, device, train_meta)
    target_refined = predict_refined_centers(model, device, target_meta)

    # 5. Render Visual Diagnostics & Save Crops
    print(f"\n  Exporting Visual Diagnostics & Refined Crops ...")
    visualize_and_export_stage3(train_refined, "training")
    visualize_and_export_stage3(target_refined, "target")

    # 6. Quantitative Metric Summary
    errs1 = [r['err_px1'] for r in train_refined if r['err_px1'] is not None]
    errs3 = [r['err_px3'] for r in train_refined if r['err_px3'] is not None]

    print("\n" + "="*66)
    print("  STAGE 3 QUANTITATIVE REFINEMENT BENCHMARK (TRAINING SET)")
    print("="*66)
    if errs1 and errs3:
        mean1, median1 = np.mean(errs1), np.median(errs1)
        mean3, median3 = np.mean(errs3), np.median(errs3)
        imp_mean = ((mean1 - mean3) / mean1) * 100.0
        imp_median = ((median1 - median3) / median1) * 100.0

        print(f"  Stage 1 (Genetic DBSCAN) Coarse Error : Mean = {mean1:.2f} px | Median = {median1:.2f} px")
        print(f"  Stage 3 (CNN Refined) Error           : Mean = {mean3:.2f} px | Median = {median3:.2f} px")
        print(f"  -> Median Error Improvement            : {imp_median:+.1f}%")
        print(f"  -> Mean Error Improvement              : {imp_mean:+.1f}%")
    print("="*66 + "\n")


if __name__ == "__main__":
    main()
