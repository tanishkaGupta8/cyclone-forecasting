import os, glob, numpy as np, torch
from claude_regression_optimized import (
    build_dataset_from_crops, CycloneCenterNet, MODEL_WEIGHTS_PATH,
    TRAINING_DIR, TARGET_DIR, DEVICE
)

def evaluate_summary():
    train_samples = build_dataset_from_crops("training", TRAINING_DIR)
    model = CycloneCenterNet().to(DEVICE)
    weights_path = os.path.join("claude_regression_outputs", "center_regressor_optimized.pth")
    checkpoint = torch.load(weights_path, map_location=DEVICE)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    org_results = []
    all_results = []

    with torch.no_grad():
        for s in train_samples:
            crop_arr = s["crop_arr"]
            xb = torch.tensor(crop_arr, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(DEVICE)
            pred_offset = model(xb).cpu().numpy()[0]
            dx_hat, dy_hat = float(pred_offset[0]), float(pred_offset[1])

            crop_w, crop_h = s["crop_w"], s["crop_h"]
            pred_cx_crop = (0.5 + dx_hat) * float(crop_w)
            pred_cy_crop = (0.5 + dy_hat) * float(crop_h)

            err_stage1 = s["err_stage1_px"]
            err_stage3 = None

            if s["gt_cx_orig"] is not None:
                gt_cx_crop = (0.5 + s["dx_gt"]) * float(crop_w)
                gt_cy_crop = (0.5 + s["dy_gt"]) * float(crop_h)
                err_stage3 = float(np.sqrt((pred_cx_crop - gt_cx_crop)**2 + (pred_cy_crop - gt_cy_crop)**2))

            item = {**s, 'err_stage3_px': err_stage3}
            all_results.append(item)
            if s['is_organized']:
                org_results.append(item)

    print("\n" + "="*66)
    print("  STAGE 3 RESIDUAL OFFSET REGRESSION BENCHMARK")
    print("="*66)

    errs1_org = [r['err_stage1_px'] for r in org_results if r['err_stage1_px'] is not None]
    errs3_org = [r['err_stage3_px'] for r in org_results if r['err_stage3_px'] is not None]

    if errs1_org and errs3_org:
        m1_org, med1_org = np.mean(errs1_org), np.median(errs1_org)
        m3_org, med3_org = np.mean(errs3_org), np.median(errs3_org)
        imp_med = ((med1_org - med3_org) / med1_org) * 100.0
        imp_mean = ((m1_org - m3_org) / m1_org) * 100.0

        print(f"  ORGANIZED CYCLONE CLASSES (Cyclonic Storm, Severe, Extremely Severe, Super Cyclone):")
        print(f"  -> Stage 1 (Genetic DBSCAN) Coarse Error : Mean = {m1_org:.2f} px | Median = {med1_org:.2f} px")
        print(f"  -> Stage 3 (Residual CNN) Refined Error  : Mean = {m3_org:.2f} px | Median = {med3_org:.2f} px")
        print(f"  -> Median Error Improvement              : {imp_med:+.1f}%")
        print(f"  -> Mean Error Improvement                : {imp_mean:+.1f}%")

    print("="*66 + "\n")

if __name__ == "__main__":
    evaluate_summary()
