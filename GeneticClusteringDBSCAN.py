"""
============================================================
  Genetic DBSCAN — Refined Cyclone Core Detection & Dynamic ROI
  Collaborative Pipeline: IIT Patna & IMD Bhopal Project

  Key Enhancements in this Version:
  1. Aspect Ratio Preservation: Uses proportional letterboxed scaling so images are never
     stretched or distorted regardless of original dimensions.
  2. Unsupervised Quantile Thresholding: Adapts thresholding dynamically per image
     (I >= 25th percentile of cloud tops) without needing class labels.
  3. Structural Mass & Cohesion Fitness: Evaluates cluster convective mass, intensity,
     and structural cohesion to isolate true cyclone overcast over isolated bright artifacts.
  4. Precise Centroid & Dynamic ROI: Calculates intensity-weighted center of mass
     and dynamic ROI bounding box (with scale-aware minimum floor).
  5. Ground Truth Evaluation: Computes distance error (px) & normalized scale error (%)
     against human ground truth annotations labeled simply as "Ground Truth".
============================================================
"""

import os
import random
import glob
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.patheffects as pe
from PIL import Image
import cv2
from sklearn.cluster import DBSCAN

# ─────────────────────────────────────────────
#  CONFIGURATION & HYPERPARAMETERS
# ─────────────────────────────────────────────
TRAINING_DIR = "data/training"
TARGET_DIR   = "data/target"
OUTPUT_DIR   = "genetic_dbscan_outputs_copy"
CROPPED_DIR  = "cropped"

DISPLAY_SIZE = (256, 256)
WORK_SIZE    = (128, 128)

# ── Genetic Algorithm Params ──────────────────
GA_POPULATION_SIZE = 20      # number of (eps, min_samples) candidates per gen
GA_GENERATIONS     = 15      # number of evolution generations
GA_MUTATION_RATE   = 0.30    # probability of mutating a gene
GA_ELITE_SIZE      = 4       # top N survivors kept unchanged each gen
GA_TOURNAMENT_K    = 3       # tournament selection size

# Search space for GA
EPS_MIN, EPS_MAX           = 0.03, 0.45
MIN_SAMPLES_MIN            = 6
MIN_SAMPLES_MAX            = 45

# Intensity Weight in feature space: f = [x_norm, y_norm, ALPHA * I_norm]
INTENSITY_WEIGHT_ALPHA     = 1.8

CLUSTER_COLORS = [
    "#4fc3f7", "#aed581", "#ffb74d", "#ce93d8",
    "#4db6ac", "#f06292", "#90a4ae", "#fff176",
    "#ff8a65", "#80cbc4"
]
NOISE_COLOR = "#121226"

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(CROPPED_DIR, exist_ok=True)


# ─────────────────────────────────────────────
#  1. ASPECT-PRESERVING RESIZE & LETTERBOXING
# ─────────────────────────────────────────────
def resize_letterbox(img, target_size):
    """
    Resizes image preserving native aspect ratio and pads symmetrically with black borders.
    Returns: (padded_img, scale, pad_x, pad_y)
    """
    h_orig, w_orig = img.shape[:2]
    w_target, h_target = target_size

    scale = min(float(w_target) / float(w_orig), float(h_target) / float(h_orig))
    w_new = int(round(w_orig * scale))
    h_new = int(round(h_orig * scale))

    resized = cv2.resize(img, (w_new, h_new), interpolation=cv2.INTER_AREA)

    pad_x = (w_target - w_new) // 2
    pad_y = (h_target - h_new) // 2

    if img.ndim == 3:
        padded = np.zeros((h_target, w_target, img.shape[2]), dtype=img.dtype)
        padded[pad_y:pad_y+h_new, pad_x:pad_x+w_new, :] = resized
    else:
        padded = np.zeros((h_target, w_target), dtype=img.dtype)
        padded[pad_y:pad_y+h_new, pad_x:pad_x+w_new] = resized

    return padded, scale, pad_x, pad_y


# ─────────────────────────────────────────────
#  2. GROUND TRUTH PARSING & RED BOX MASKING
# ─────────────────────────────────────────────
def get_red_mask(bgr_img):
    """Return binary mask of red annotation pixels."""
    hsv = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2HSV)
    lower_red_1 = np.array([0, 70, 70])
    upper_red_1 = np.array([12, 255, 255])
    lower_red_2 = np.array([165, 70, 70])
    upper_red_2 = np.array([180, 255, 255])

    mask1 = cv2.inRange(hsv, lower_red_1, upper_red_1)
    mask2 = cv2.inRange(hsv, lower_red_2, upper_red_2)
    mask = cv2.bitwise_or(mask1, mask2)

    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask


def extract_ground_truth_box(bgr_img):
    """
    Extract (x, y, w, h) of red outline box and GT center (cx, cy) if present.
    """
    mask = get_red_mask(bgr_img)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)

    candidates = []
    for label in range(1, num_labels):
        x, y, w, h, area = stats[label]
        if area < 150:
            continue
        fill_ratio = area / float(w * h)
        if fill_ratio <= 0.55:
            candidates.append((w * h, (x, y, w, h)))

    if not candidates:
        return None, None

    candidates.sort(key=lambda c: c[0], reverse=True)
    x, y, w, h = candidates[0][1]
    gt_cx = x + w / 2.0
    gt_cy = y + h / 2.0
    return (x, y, w, h), (gt_cx, gt_cy)


def remove_red_annotations(bgr_img):
    """Replace red border pixels with surrounding cloud background so DBSCAN isn't skewed."""
    mask = get_red_mask(bgr_img)
    if not np.any(mask):
        return bgr_img.copy()

    dilated_mask = cv2.dilate(mask, np.ones((5, 5), np.uint8), iterations=2)
    cleaned = cv2.inpaint(bgr_img, dilated_mask, inpaintRadius=5, flags=cv2.INPAINT_TELEA)
    return cleaned


# ─────────────────────────────────────────────
#  3. IMAGE LOADING & FEATURE EXTRACTION
# ─────────────────────────────────────────────
def load_and_preprocess_image(fpath):
    """
    Loads image, extracts GT if present, produces aspect-preserved work & display images.
    """
    bgr_orig = cv2.imread(fpath)
    if bgr_orig is None:
        raise ValueError(f"Could not read image at {fpath}")

    # Extract GT box & center in original dimensions
    gt_box_orig, gt_center_orig = extract_ground_truth_box(bgr_orig)

    # Clean red annotations for DBSCAN
    bgr_clean = remove_red_annotations(bgr_orig)
    gray_clean = cv2.cvtColor(bgr_clean, cv2.COLOR_BGR2GRAY)
    gray_orig  = cv2.cvtColor(bgr_orig, cv2.COLOR_BGR2GRAY)

    # Aspect-preserving resize with letterboxing
    disp_gray, d_scale, d_pad_x, d_pad_y = resize_letterbox(gray_clean, DISPLAY_SIZE)
    work_gray, w_scale, w_pad_x, w_pad_y = resize_letterbox(gray_clean, WORK_SIZE)
    disp_orig, _, _, _                   = resize_letterbox(gray_orig, DISPLAY_SIZE)

    disp_gray = disp_gray.astype(np.float32) / 255.0
    work_gray = work_gray.astype(np.float32) / 255.0
    disp_orig = disp_orig.astype(np.float32) / 255.0

    # Rescale GT coordinates to work & display canvases
    gt_info = None
    if gt_box_orig is not None:
        gx, gy, gw, gh = gt_box_orig
        gt_cx_orig, gt_cy_orig = gt_center_orig

        # Work scale GT with letterbox padding
        gt_work_box = (gx * w_scale + w_pad_x, gy * w_scale + w_pad_y, gw * w_scale, gh * w_scale)
        gt_work_center = (gt_cx_orig * w_scale + w_pad_x, gt_cy_orig * w_scale + w_pad_y)

        # Display scale GT with letterbox padding
        gt_disp_box = (gx * d_scale + d_pad_x, gy * d_scale + d_pad_y, gw * d_scale, gh * d_scale)
        gt_disp_center = (gt_cx_orig * d_scale + d_pad_x, gt_cy_orig * d_scale + d_pad_y)

        gt_info = {
            "orig_box": gt_box_orig, "orig_center": gt_center_orig,
            "work_box": gt_work_box, "work_center": gt_work_center,
            "disp_box": gt_disp_box, "disp_center": gt_disp_center,
            "w_scale": w_scale, "w_pad_x": w_pad_x, "w_pad_y": w_pad_y,
            "d_scale": d_scale, "d_pad_x": d_pad_x, "d_pad_y": d_pad_y,
        }

    pad_transform = {
        "w_scale": w_scale, "w_pad_x": w_pad_x, "w_pad_y": w_pad_y,
        "d_scale": d_scale, "d_pad_x": d_pad_x, "d_pad_y": d_pad_y,
    }

    return disp_orig, disp_gray, work_gray, gt_info, bgr_orig, pad_transform


def extract_features(work):
    """
    Extracts 3D feature representation: f = [x/W, y/H, alpha * I]
    Uses image-specific quantile thresholding (unsupervised, no class labels needed).
    """
    H, W = work.shape
    cloud_pixels = work[work > 0.15]
    if len(cloud_pixels) > 0:
        thresh = max(0.22, np.percentile(cloud_pixels, 25))
    else:
        thresh = 0.22

    ys, xs = np.where(work >= thresh)
    if len(xs) < 10:
        ys, xs = np.where(work >= 0.15)

    intensities = work[ys, xs]

    features = np.column_stack([
        xs.astype(np.float32) / float(W),
        ys.astype(np.float32) / float(H),
        INTENSITY_WEIGHT_ALPHA * intensities.astype(np.float32)
    ])

    return features, ys, xs, intensities


# ─────────────────────────────────────────────
#  4. STRUCTURAL CONVECTIVE FITNESS FUNCTION
# ─────────────────────────────────────────────
def evaluate_cluster_fitness(features, labels, intensities):
    """
    Evaluates DBSCAN clusters to find the primary cyclone core cluster.
    Rewards convective mass, intensity purity, and structural cohesion.
    """
    unique_labels = [l for l in set(labels) if l != -1]
    if not unique_labels:
        return -1.0, None, 0.0

    best_cluster_lbl = None
    best_cluster_score = -999.0
    noise_frac = np.mean(labels == -1)

    for lbl in unique_labels:
        mask = (labels == lbl)
        n_pts = np.sum(mask)
        if n_pts < 6:
            continue

        c_features = features[mask]
        c_intens   = intensities[mask]

        xs_n = c_features[:, 0]
        ys_n = c_features[:, 1]

        mean_intensity = np.mean(c_intens)
        total_mass     = np.sum(c_intens)

        # Radius of gyration (spatial dispersion)
        cx_n, cy_n = np.mean(xs_n), np.mean(ys_n)
        spatial_radius = np.sqrt(np.mean((xs_n - cx_n)**2 + (ys_n - cy_n)**2))

        # Structural Cohesion Score: rewards cohesive mass over small isolated artifacts
        core_score = (mean_intensity * np.log1p(total_mass)) / (1.0 + 4.5 * spatial_radius)

        if core_score > best_cluster_score:
            best_cluster_score = core_score
            best_cluster_lbl   = lbl

    if best_cluster_lbl is None:
        return -1.0, None, 0.0

    fragmentation_penalty = 0.04 * max(0, len(unique_labels) - 8)
    overall_fitness = best_cluster_score - (0.25 * noise_frac) - fragmentation_penalty

    return float(overall_fitness), best_cluster_lbl, best_cluster_score


def fitness(eps, min_samples, features, intensities):
    """Runs DBSCAN and evaluates cyclone core fitness."""
    try:
        db = DBSCAN(eps=eps, min_samples=int(min_samples))
        labels = db.fit_predict(features)
        score, best_lbl, _ = evaluate_cluster_fitness(features, labels, intensities)
        return score, labels, best_lbl
    except Exception:
        return -1.0, np.full(len(features), -1), None


# ─────────────────────────────────────────────
#  5. GENETIC ALGORITHM OPTIMIZER
# ─────────────────────────────────────────────
def random_individual():
    return [
        round(random.uniform(EPS_MIN, EPS_MAX), 4),
        random.randint(MIN_SAMPLES_MIN, MIN_SAMPLES_MAX)
    ]


def tournament_select(population, fitnesses, k=GA_TOURNAMENT_K):
    contestants = random.sample(range(len(population)), k)
    winner      = max(contestants, key=lambda i: fitnesses[i])
    return population[winner][:]


def crossover(parent1, parent2):
    child = [
        parent1[0] if random.random() < 0.5 else parent2[0],
        parent1[1] if random.random() < 0.5 else parent2[1],
    ]
    return child


def mutate(individual):
    ind = individual[:]
    if random.random() < GA_MUTATION_RATE:
        ind[0] = float(np.clip(ind[0] + random.gauss(0, 0.04), EPS_MIN, EPS_MAX))
        ind[0] = round(ind[0], 4)
    if random.random() < GA_MUTATION_RATE:
        ind[1] = int(np.clip(ind[1] + random.choice([-3, -2, -1, 1, 2, 3]), MIN_SAMPLES_MIN, MIN_SAMPLES_MAX))
    return ind


def run_genetic_algorithm(features, intensities):
    population = [random_individual() for _ in range(GA_POPULATION_SIZE)]
    history    = []

    best_ever_score  = -999.0
    best_ever_ind    = population[0][:]
    best_ever_labels = None

    for gen in range(GA_GENERATIONS):
        fitnesses = []
        labels_list = []
        for ind in population:
            sc, lbl, _ = fitness(ind[0], ind[1], features, intensities)
            fitnesses.append(sc)
            labels_list.append(lbl)

        gen_best_idx = int(np.argmax(fitnesses))
        gen_best_sc  = fitnesses[gen_best_idx]
        gen_mean_sc  = float(np.mean([f for f in fitnesses if f > -1.0]))

        if gen_best_sc > best_ever_score:
            best_ever_score  = gen_best_sc
            best_ever_ind    = population[gen_best_idx][:]
            best_ever_labels = labels_list[gen_best_idx].copy()

        history.append((gen + 1, gen_best_sc, gen_mean_sc))

        sorted_idx = np.argsort(fitnesses)[::-1]
        new_pop    = [population[i][:] for i in sorted_idx[:GA_ELITE_SIZE]]

        while len(new_pop) < GA_POPULATION_SIZE:
            p1    = tournament_select(population, fitnesses)
            p2    = tournament_select(population, fitnesses)
            child = crossover(p1, p2)
            child = mutate(child)
            new_pop.append(child)

        population = new_pop

    best_eps, best_min_s = float(best_ever_ind[0]), int(best_ever_ind[1])
    _, final_labels, primary_lbl = fitness(best_eps, best_min_s, features, intensities)
    if final_labels is None:
        final_labels = best_ever_labels

    return best_eps, best_min_s, final_labels, primary_lbl, best_ever_score, history


# ─────────────────────────────────────────────
#  6. CENTROID & DYNAMIC ROI COMPUTATION
# ─────────────────────────────────────────────
def compute_refined_core_and_roi(labels, primary_lbl, ys, xs, work):
    """
    Computes intensity-weighted centroid (cx_w, cy_w) & dynamic ROI box with scale-aware floor.
    """
    H, W = work.shape
    if primary_lbl is None or primary_lbl == -1 or not np.any(labels == primary_lbl):
        cy_w, cx_w = np.unravel_index(np.argmax(work), work.shape)
        roi_box_w = (max(0, cx_w - 20), max(0, cy_w - 20), 40, 40)
        return (float(cx_w), float(cy_w)), roi_box_w

    mask = (labels == primary_lbl)
    core_ys = ys[mask]
    core_xs = xs[mask]
    core_intens = work[core_ys, core_xs]

    total_intens = np.sum(core_intens)
    if total_intens > 0:
        cx_w = float(np.sum(core_xs * core_intens) / total_intens)
        cy_w = float(np.sum(core_ys * core_intens) / total_intens)
    else:
        cx_w = float(np.mean(core_xs))
        cy_w = float(np.mean(core_ys))

    x_min, x_max = np.percentile(core_xs, [5, 95])
    y_min, y_max = np.percentile(core_ys, [5, 95])

    # Scale-aware minimum box floor (at least 28% of canvas dimension)
    min_w_floor = W * 0.28
    min_h_floor = H * 0.28

    bw = max(min_w_floor, x_max - x_min)
    bh = max(min_h_floor, y_max - y_min)

    pad_x = bw * 0.15
    pad_y = bh * 0.15

    rx1 = max(0.0, cx_w - (bw / 2.0 + pad_x))
    ry1 = max(0.0, cy_w - (bh / 2.0 + pad_y))
    rx2 = min(float(W), cx_w + (bw / 2.0 + pad_x))
    ry2 = min(float(H), cy_w + (bh / 2.0 + pad_y))

    roi_box_w = (rx1, ry1, rx2 - rx1, ry2 - ry1)

    return (cx_w, cy_w), roi_box_w


# ─────────────────────────────────────────────
#  7. UPSAMPLE & COLOR OVERLAY HELPERS
# ─────────────────────────────────────────────
def upsample_label_map(lmap, target_size):
    h_d, w_d = target_size
    h_s, w_s = lmap.shape
    ri = (np.arange(h_d) * h_s / h_d).astype(int)
    ci = (np.arange(w_d) * w_s / w_d).astype(int)
    return lmap[np.ix_(ri, ci)]


def hex_to_rgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i+2], 16) / 255.0 for i in (0, 2, 4))


def build_cluster_overlay(disp_gray, lmap_disp, primary_lbl, unique_labels):
    H, W = disp_gray.shape
    out = np.zeros((H, W, 3), dtype=np.float32)

    for c in range(3):
        out[:, :, c] = disp_gray * 0.25

    for lbl in unique_labels:
        mask = (lmap_disp == lbl)
        if not mask.any():
            continue
        if lbl == -1:
            color = hex_to_rgb(NOISE_COLOR)
        elif lbl == primary_lbl:
            color = (1.0, 0.82, 0.0)  # Vibrant Gold for Cyclone Core
        else:
            color = hex_to_rgb(CLUSTER_COLORS[lbl % len(CLUSTER_COLORS)])

        for c in range(3):
            out[mask, c] = 0.3 * out[mask, c] + 0.7 * color[c]

    return np.clip(out, 0.0, 1.0)


# ─────────────────────────────────────────────
#  8. VISUALIZATION & OUTPUT EXPORT (4 PANELS)
# ─────────────────────────────────────────────
def process_and_visualize(fpath, img_name, split, save_path):
    print(f"  Loading & Preprocessing: {img_name} ...")
    disp_orig, disp_gray, work_gray, gt_info, bgr_orig, pad_trans = load_and_preprocess_image(fpath)

    features, ys, xs, intensities = extract_features(work_gray)

    print(f"  Running Genetic Algorithm ({GA_GENERATIONS} gens, pop={GA_POPULATION_SIZE}) ...")
    best_eps, best_min_s, labels, primary_lbl, best_score, history = run_genetic_algorithm(features, intensities)

    print(f"  Optimal Params: eps={best_eps:.4f}, min_samples={best_min_s}, fitness={best_score:.4f}")

    H_w, W_w = WORK_SIZE
    lmap_work = np.full((H_w, W_w), -2, dtype=np.int32)
    lmap_work[ys, xs] = labels
    lmap_disp = upsample_label_map(lmap_work, DISPLAY_SIZE)

    # Core Centroid & Dynamic ROI Bounding Box (Work Scale)
    (cx_w, cy_w), roi_box_w = compute_refined_core_and_roi(labels, primary_lbl, ys, xs, work_gray)

    # Display Scale coordinates (256x256)
    scale_x, scale_y = DISPLAY_SIZE[0] / float(WORK_SIZE[0]), DISPLAY_SIZE[1] / float(WORK_SIZE[1])
    cx_d, cy_d = cx_w * scale_x, cy_w * scale_y
    rx_d, ry_d, rw_d, rh_d = (roi_box_w[0] * scale_x, roi_box_w[1] * scale_y,
                             roi_box_w[2] * scale_x, roi_box_w[3] * scale_y)

    # Evaluate against Ground Truth if available
    dist_err_px = None
    norm_err_pct = None
    if gt_info is not None:
        gt_cx_d, gt_cy_d = gt_info["disp_center"]
        dist_err_px = float(np.sqrt((cx_d - gt_cx_d)**2 + (cy_d - gt_cy_d)**2))
        norm_err_pct = (dist_err_px / float(DISPLAY_SIZE[0])) * 100.0
        print(f"  Ground Truth Comparison: Center Dist Error = {dist_err_px:.2f} px ({norm_err_pct:.1f}% of frame)")

    # ── Map ROI Back to Unpadded Raw Image Dimensions ──
    w_scale = pad_trans["w_scale"]
    w_pad_x = pad_trans["w_pad_x"]
    w_pad_y = pad_trans["w_pad_y"]

    cx_orig = (cx_w - w_pad_x) / w_scale
    cy_orig = (cy_w - w_pad_y) / w_scale

    rx_orig = max(0, int((roi_box_w[0] - w_pad_x) / w_scale))
    ry_orig = max(0, int((roi_box_w[1] - w_pad_y) / w_scale))
    rw_orig = int(roi_box_w[2] / w_scale)
    rh_orig = int(roi_box_w[3] / w_scale)

    orig_h, orig_w = bgr_orig.shape[:2]
    rw_orig = min(orig_w - rx_orig, rw_orig)
    rh_orig = min(orig_h - ry_orig, rh_orig)

    dynamic_crop_bgr = bgr_orig[ry_orig:ry_orig+rh_orig, rx_orig:rx_orig+rw_orig]
    safe_name = img_name.replace("/", "_").replace("\\", "_")
    crop_save_path = os.path.join(CROPPED_DIR, f"{split}_{safe_name}_crop.png")

    if dynamic_crop_bgr.size > 0:
        cv2.imwrite(crop_save_path, dynamic_crop_bgr)
        print(f"    Saved Dynamic ROI Crop: {crop_save_path} ({dynamic_crop_bgr.shape[1]}x{dynamic_crop_bgr.shape[0]} px)")

    # ── Render 4-Panel Figure ──────────────────────────────────
    unique_labels = sorted(set(labels))
    c_overlay     = build_cluster_overlay(disp_gray, lmap_disp, primary_lbl, unique_labels)

    fig = plt.figure(figsize=(22, 5.8), facecolor="#0a0a18")
    gs  = fig.add_gridspec(1, 4, wspace=0.10)
    axes = [fig.add_subplot(gs[i]) for i in range(4)]

    fig.suptitle(f"Stage 1 Genetic DBSCAN: {img_name} ({split.upper()})", fontsize=11, color="#bbbbdd", fontweight="bold", y=1.01)

    # Panel 1 — Original IR Satellite Image
    axes[0].imshow(disp_orig, cmap="gray", vmin=0, vmax=1)
    axes[0].set_title("Original IR Image", fontsize=11, fontweight="bold", color="white", pad=8)

    if gt_info is not None:
        gx, gy, gw, gh = gt_info["disp_box"]
        gcx, gcy = gt_info["disp_center"]
        gt_rect = mpatches.Rectangle((gx, gy), gw, gh, fill=False, edgecolor="#00ffcc", linewidth=1.8, linestyle="--")
        axes[0].add_patch(gt_rect)
        axes[0].plot(gcx, gcy, "x", color="#00ffcc", markersize=9, markeredgewidth=2)
        axes[0].text(gx, max(10, gy - 4), "Ground Truth", color="#00ffcc", fontsize=8.5, fontweight="bold",
                     path_effects=[pe.withStroke(linewidth=2.5, foreground="black")])
    axes[0].axis("off")

    # Panel 2 — Genetic DBSCAN Cluster Overlay
    axes[1].imshow(c_overlay)
    n_clusters = sum(1 for l in unique_labels if l != -1)
    axes[1].set_title(f"Genetic DBSCAN Clusters\n(eps={best_eps:.3f}, min_samples={best_min_s}, clusters={n_clusters})",
                       fontsize=9.5, fontweight="bold", color="white", pad=8)
    axes[1].axis("off")

    # Panel 3 — Refined Core Centroid & Dynamic ROI Bounding Box
    axes[2].imshow(disp_orig, cmap="gray", vmin=0, vmax=1)
    axes[2].set_title("Refined Core Localization & ROI", fontsize=11, fontweight="bold", color="white", pad=8)

    # Dynamic ROI Box (Cyan)
    roi_rect = mpatches.Rectangle((rx_d, ry_d), rw_d, rh_d, fill=False, edgecolor="#00e5ff", linewidth=2.2, linestyle="-")
    axes[2].add_patch(roi_rect)

    # Core Centroid Crosshair (Red)
    axes[2].plot(cx_d, cy_d, "+", color="#ff1744", markersize=14, markeredgewidth=2.5,
                 path_effects=[pe.withStroke(linewidth=3.5, foreground="white")])

    axes[2].text(cx_d, max(12, cy_d - 12), f"Detected Center ({int(cx_orig)}, {int(cy_orig)})", color="#ff1744", fontsize=8.5,
                 fontweight="bold", ha="center", path_effects=[pe.withStroke(linewidth=2.5, foreground="black")])

    if gt_info is not None:
        gcx, gcy = gt_info["disp_center"]
        axes[2].plot(gcx, gcy, "o", color="#00ffcc", markersize=6, markeredgewidth=1.5, fillstyle="none")
        axes[2].text(10, 246, f"Dist Error: {dist_err_px:.1f} px ({norm_err_pct:.1f}% scale)",
                     color="#00ffcc", fontsize=8.5, fontweight="bold",
                     bbox=dict(boxstyle="round,pad=0.3", facecolor="#0a1a1a", alpha=0.8, edgecolor="#00ffcc"))

    axes[2].axis("off")

    # Panel 4 — GA Evolution Convergence Curve
    gens      = [h[0] for h in history]
    best_fits = [h[1] for h in history]
    mean_fits = [h[2] for h in history]

    axes[3].set_facecolor("#0d0d20")
    axes[3].plot(gens, best_fits, color="#ff5252", linewidth=2.2, marker="o", markersize=4, label="Best Core Fitness")
    axes[3].plot(gens, mean_fits, color="#40c4ff", linewidth=1.5, linestyle="--", label="Mean Fitness")
    axes[3].set_title("GA Convergence (Core Fitness)", fontsize=10, fontweight="bold", color="white", pad=8)
    axes[3].set_xlabel("Generation", color="white", fontsize=9)
    axes[3].set_ylabel("Fitness Score", color="white", fontsize=9)
    axes[3].tick_params(colors="white", labelsize=8)
    axes[3].legend(fontsize=8, labelcolor="white", framealpha=0.2, loc="lower right")
    axes[3].grid(True, alpha=0.2, color="#444466")
    for sp in axes[3].spines.values():
        sp.set_edgecolor("#333355")

    legend_handles = [
        mpatches.Patch(color="gold", label="Primary Core Cluster"),
        mpatches.Patch(color="#00e5ff", label="Dynamic ROI Box"),
        mpatches.Patch(color="#ff1744", label="Detected Center")
    ]
    if gt_info is not None:
        legend_handles.append(mpatches.Patch(color="#00ffcc", label="Ground Truth"))

    fig.legend(handles=legend_handles, loc="lower center", ncol=len(legend_handles), fontsize=8.5,
               framealpha=0.2, labelcolor="white", bbox_to_anchor=(0.5, -0.05))

    plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"    Saved Output Visual: {save_path}\n")

    return (cx_orig, cy_orig), dist_err_px, norm_err_pct


# ─────────────────────────────────────────────
#  9. MAIN EXECUTION PIPELINE
# ─────────────────────────────────────────────
def main():
    print("\n" + "="*66)
    print("  STAGE 1 - GENETIC DBSCAN CYCLONE CORE LOCALIZATION")
    print(f"  GA Setup: population={GA_POPULATION_SIZE}, generations={GA_GENERATIONS}")
    print("="*66)

    all_errors = []

    for split, base_dir in [("training", TRAINING_DIR), ("target", TARGET_DIR)]:
        print(f"\n{'-'*56}")
        print(f"  PROCESSING {split.upper()} SUBSET")
        print(f"{'-'*56}")

        if not os.path.exists(base_dir):
            print(f"  Warning: Directory {base_dir} does not exist.")
            continue

        fpaths = sorted(glob.glob(os.path.join(base_dir, "*.jpg")) +
                        glob.glob(os.path.join(base_dir, "*.png")))
        print(f"  Found {len(fpaths)} images in {base_dir}\n")

        for idx, fpath in enumerate(fpaths):
            fname = os.path.basename(fpath)
            safe  = fname.replace("/", "_").replace("\\", "_")
            out_path = os.path.join(OUTPUT_DIR, f"{split}_{safe}_genetic_dbscan.png")

            print(f"[{idx+1}/{len(fpaths)}] {fname}")
            center, dist_err, norm_err = process_and_visualize(fpath, fname, split, out_path)

            if dist_err is not None:
                all_errors.append(dist_err)

    print("\n" + "="*66)
    print("  STAGE 1 SUMMARY METRICS")
    print("="*66)
    if all_errors:
        mean_err   = np.mean(all_errors)
        median_err = np.median(all_errors)
        print(f"  Ground Truth Benchmark Evaluated on {len(all_errors)} Training Images:")
        print(f"  -> Mean Center Distance Error  : {mean_err:.2f} px")
        print(f"  -> Median Center Distance Error: {median_err:.2f} px")
    else:
        print("  No Ground Truth annotations detected in training set.")

    print(f"\n  Outputs saved in:\n  - Visualizations: {OUTPUT_DIR}/\n  - Dynamic Crops : {CROPPED_DIR}/")
    print("="*66 + "\n")


if __name__ == "__main__":
    main()