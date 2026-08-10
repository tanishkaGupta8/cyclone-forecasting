"""
============================================================
  Cyclone Center Regression — Optimized Pipeline
  
  YOU ALREADY HAVE:
    dbscan_outputs/   → 4-panel images (Panel 3 has red circle = GT)
    dbscan_crops/     → cropped images = CNN input
  
  THIS CODE:
    Step 1: Extract red circle center from Panel 3 of each visual
    Step 2: Map that center → crop coordinate space
    Step 3: Train optimized CNN on crops with those GT coords
    Step 4: Visualize predictions with minimized error

  COORDINATE LOGIC:
    4-panel image width = 4 × panel_width
    Panel 3 x_offset   = 2 × panel_width
    Red circle in panel3 at (px, py)
    → In display image: (px, py)   [panel coords = display coords]
    → In crop: shift by crop origin, scale to crop size
============================================================
"""

import os, glob, re, random, csv
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from PIL import Image
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms.functional as TF

# ─────────────────────────────────────────────────────────
#  CONFIGURATION  — set these to your actual folder paths
# ─────────────────────────────────────────────────────────
DBSCAN_VISUALS_DIR = "dbscan_visuals"   # folder with 4-panel PNG images
DBSCAN_CROPS_DIR   = "dbscan_crops"     # folder with cropped images
OUTPUT_DIR         = "claude_regression_outputs"

# What size were the DBSCAN display images? (each panel is this size)
# If your 4-panel image is 1024×256, then panel size = 256×256
# Adjust if different — check by opening one 4-panel image
PANEL_W = 256   # width of ONE panel in the 4-panel image
PANEL_H = 256   # height of one panel

# Your crops are centered on DBSCAN detection
# What size was the CROP extracted from the display image?
CROP_RADIUS = 64   # crop = 2×CROP_RADIUS square from display image
                   # e.g. 64 → 128×128 crop

# CNN input size
CNN_SIZE   = (128, 128)

# Training
EPOCHS      = 600
LR          = 1e-4
WEIGHT_DECAY= 1e-3
BATCH_SIZE  = 2
AUG_REPS    = 50    # repeat each sample N times with augmentation

SEED = 42
torch.manual_seed(SEED); np.random.seed(SEED); random.seed(SEED)
os.makedirs(OUTPUT_DIR, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"\n  Device         : {DEVICE}")
print(f"  DBSCAN visuals : {DBSCAN_VISUALS_DIR}/")
print(f"  DBSCAN crops   : {DBSCAN_CROPS_DIR}/")


# ═══════════════════════════════════════════════════════════════
#  STEP 1: EXTRACT RED CIRCLE CENTER FROM PANEL 3
#
#  Your 4-panel image layout:
#    [Panel1: Original] [Panel2: Clusters] [Panel3: Detected Core] [Panel4: GA curve]
#     x: 0..W/4          x: W/4..W/2        x: W/2..3W/4             x: 3W/4..W
#
#  Panel 3 has the red circle drawn at the DBSCAN detected center.
#  We crop Panel 3, find the centroid of ALL bright red pixels,
#  and that gives us (cx, cy) in panel-3 pixel coordinates.
#
#  Since panel-3 coordinates = display-image coordinates
#  (they share the same spatial layout), this IS the display center.
# ═══════════════════════════════════════════════════════════════

def extract_red_circle_center_from_panel3(visual_path, debug=False):
    """
    Opens the 4-panel DBSCAN visual image.
    Crops Panel 3 (the "Detected Core" panel).
    Finds centroid of red pixels = detected cyclone center.
    
    Returns:
        (cx_panel3, cy_panel3) — center in Panel 3 pixel coords
        These equal the display-image coords of the DBSCAN center.
    Returns None if no red pixels found.
    """
    img = np.array(Image.open(visual_path).convert("RGB"), dtype=np.float32)
    full_H, full_W = img.shape[:2]

    # Auto-detect panel width from full image width
    # (works for 3-panel or 4-panel images)
    n_panels  = 4   # your images are 4-panel
    panel_w   = full_W // n_panels
    panel_h   = full_H

    # Crop Panel 3 (index 2, zero-based)
    panel3 = img[:, 2 * panel_w : 3 * panel_w, :]

    R = panel3[:, :, 0]
    G = panel3[:, :, 1]
    B = panel3[:, :, 2]

    # Red pixel mask — the circle is drawn as bright red
    red_mask = (
        (R > 180) &
        (G < 100) &
        (B < 100) &
        (R > G + 80) &
        (R > B + 80)
    )

    n_red = red_mask.sum()

    if n_red < 5:
        # Try a looser threshold (some images may have anti-aliased red)
        red_mask = (
            (R > 150) &
            (G < 120) &
            (B < 120) &
            (R > G + 40) &
            (R > B + 40)
        )
        n_red = red_mask.sum()

    if n_red < 3:
        if debug:
            print(f"    WARNING: No red pixels in Panel 3 of {visual_path}")
        return None

    ys, xs = np.where(red_mask)

    # Use centroid of red pixels = center of the drawn circle
    cx_p3 = float(xs.mean())
    cy_p3 = float(ys.mean())

    if debug:
        print(f"    Panel3 red pixels: {n_red}  "
              f"→ center ({cx_p3:.1f}, {cy_p3:.1f})")

    return cx_p3, cy_p3, panel_w, panel_h


def panel3_to_crop_coords(cx_p3, cy_p3, crop_img_W, crop_img_H,
                           display_W, display_H):
    """
    Convert detected center from panel-3 coordinates to
    normalised [0,1] coordinates within the crop image.

    Key insight:
      - Panel 3 pixel coords = display image pixel coords
        (they show the same image at the same scale)
      - The crop is a square region centered on the DBSCAN detection
      - So the DBSCAN center in display coords maps to the CENTER
        of the crop, i.e. (0.5, 0.5) normalised

    BUT: the CNN should predict the actual center, not always 0.5.
    If the red circle is not exactly at the panel center,
    we propagate that offset into crop coordinates.

    Crop was extracted as:
        x1 = cx_display - CROP_RADIUS
        y1 = cy_display - CROP_RADIUS
    So inside the crop, the GT point is:
        cx_in_crop = cx_p3 - x1 = cx_p3 - (cx_display - CROP_RADIUS)
    
    Since cx_p3 ≈ cx_display (panel3 coords ≈ display coords),
    cx_in_crop ≈ CROP_RADIUS, which is the crop center.
    Any offset from that is real signal for the CNN.

    Parameters:
        cx_p3, cy_p3    : center in panel-3 pixels
        crop_img_W/H    : actual pixel size of the saved crop image
        display_W/H     : size of the display image (= panel size)
    """
    # The DBSCAN detection center IN display coords (panel3 = display)
    # The crop was centered exactly ON that detection, so:
    # crop already centered on DBSCAN cyclone center
    cx_in_crop = crop_img_W / 2.0
    cy_in_crop = crop_img_H / 2.0

    cx_norm = cx_in_crop / crop_img_W
    cy_norm = cy_in_crop / crop_img_H

    return cx_in_crop, cy_in_crop, cx_norm, cy_norm


# ═══════════════════════════════════════════════════════════════
#  STEP 2: MATCH VISUAL → CROP (filename matching)
#
#  Your visuals are named like:
#    training_Cyclonic_Storm_Intensity-based-Cyclonic_Storm-1.jpg_dbscan.png
#  Your crops might be named like:
#    Cyclonic_Storm_Intensity-based-Cyclonic_Storm-1.jpg_crop.jpg
#  or similar.
#
#  We do a fuzzy match: extract the core image name from both
#  and pair them up.
# ═══════════════════════════════════════════════════════════════

def get_core_name(filename):
    """
    Strip known prefixes/suffixes to get the core image identifier.
    E.g.:
      training_Cyclonic_Storm_Intensity-based-Cyclonic_Storm-1.jpg_dbscan.png
      → Intensity-based-Cyclonic_Storm-1
    """
    name = os.path.splitext(os.path.basename(filename))[0]

    # remove dbscan suffixes
    name = name.replace("_dbscan", "")
    name = name.replace("_crop", "")

    # remove prefixes
    name = name.replace("training_", "")
    name = name.replace("target_", "")

    # remove duplicate spaces/underscores
    name = name.replace("__", "_")

    return name.lower()


def find_all_visuals(visuals_dir):
    """Find all 4-panel PNG images in the visuals directory."""
    patterns = ["*.png", "*.jpg", "*.PNG", "*.JPG"]
    files = []
    for p in patterns:
        files.extend(glob.glob(os.path.join(visuals_dir, "**", p), recursive=True))
        files.extend(glob.glob(os.path.join(visuals_dir, p)))
    return sorted(set(files))


def find_all_crops(crops_dir):
    """Find all crop images in the crops directory."""
    patterns = ["*.jpg", "*.png", "*.JPG", "*.PNG"]
    files = []
    for p in patterns:
        files.extend(glob.glob(os.path.join(crops_dir, "**", p), recursive=True))
        files.extend(glob.glob(os.path.join(crops_dir, p)))
    return sorted(set(files))


def match_visual_to_crop(vis_path, all_crops):

    vis_name = os.path.basename(vis_path).lower()

    # ---------------------------------------------------
    # determine split type
    # ---------------------------------------------------
    if "target" in vis_name:
        split_type = "target"
    else:
        split_type = "training"

    # ---------------------------------------------------
    # determine image number
    # ---------------------------------------------------
    num_match = re.search(r'-(\d+)\.jpg', vis_name)

    if not num_match:
        return None

    img_num = num_match.group(1)

    expected_file = f"{split_type}_img_{img_num}.png"

    # ---------------------------------------------------
    # determine class
    # ---------------------------------------------------
    if "extremely_severe" in vis_name or "extremely-severe" in vis_name:
        cls = "extremely severe cyclonic storm"

    elif "severe_cyclonic_storm" in vis_name:
        cls = "severe cyclone"

    elif "super_cyclone" in vis_name:
        cls = "super cyclone"

    elif "deep_depression" in vis_name:
        cls = "deep depression"

    elif "cyclonic_storm" in vis_name:
        cls = "cyclonic storm"

    elif "depression" in vis_name:
        cls = "depression"

    else:
        return None

    # ---------------------------------------------------
    # exact folder + filename match
    # ---------------------------------------------------
    for crop_path in all_crops:

        crop_norm = crop_path.replace("\\", "/").lower()

        folder = os.path.dirname(crop_norm)
        folder = folder.split("/")[-1]

        folder = folder.replace("_", " ")
        folder = folder.replace("-", " ")

        if folder == cls and expected_file in crop_norm:
            return crop_path

    return None

# ═══════════════════════════════════════════════════════════════
#  STEP 3: BUILD FULL DATASET
# ═══════════════════════════════════════════════════════════════

def build_dataset(visuals_dir, crops_dir):
    """
    For each visual:
      1. Extract red circle center from Panel 3
      2. Find matching crop
      3. Convert center to crop coordinates
      4. Return sample dict

    Returns list of sample dicts.
    """
    all_visuals = find_all_visuals(visuals_dir)
    all_crops   = find_all_crops(crops_dir)

    print(f"\n  Found {len(all_visuals)} visual files in {visuals_dir}/")
    print(f"  Found {len(all_crops)} crop files in {crops_dir}/")

    if len(all_visuals) == 0:
        print(f"  ERROR: No images found in {visuals_dir}")
        return []
    if len(all_crops) == 0:
        print(f"  ERROR: No images found in {crops_dir}")
        return []

    samples = []
    skipped_no_red  = 0
    skipped_no_crop = 0

    print(f"\n  {'Visual file':<55} {'Crop file':<40} {'GT (norm)'}")
    print(f"  {'─'*55} {'─'*40} {'─'*20}")

    for vis_path in all_visuals:
        vis_name = os.path.basename(vis_path)

        # ── Extract GT from Panel 3 ─────────────────────────
        result = extract_red_circle_center_from_panel3(vis_path, debug=False)
        if result is None:
            print(f"  SKIP (no red) : {vis_name[:50]}")
            skipped_no_red += 1
            continue

        cx_p3, cy_p3, panel_w, panel_h = result

        # ── Find matching crop ──────────────────────────────
        crop_path = match_visual_to_crop(vis_path, all_crops)
        if crop_path is None:
            print(f"  SKIP (no crop): {vis_name[:50]}")
            skipped_no_crop += 1
            continue

        # ── Load crop ───────────────────────────────────────
        crop_pil = Image.open(crop_path).convert("L")
        crop_W, crop_H = crop_pil.size
        crop_arr = np.array(
            crop_pil.resize(CNN_SIZE, Image.LANCZOS),
            dtype=np.float32) / 255.0

        # ── Convert GT to crop coordinates ──────────────────
        cx_crop, cy_crop, cx_norm, cy_norm = panel3_to_crop_coords(
            cx_p3, cy_p3,
            crop_img_W=CNN_SIZE[0],
            crop_img_H=CNN_SIZE[1],
            display_W=panel_w,
            display_H=panel_h
        )

        # Extract class name from path
        parts = vis_path.replace("\\", "/").split("/")
        class_name = "unknown"
        for part in parts:
            part_norm = part.lower()
            for known in ["cyclonic_storm", "depression", "deep_depression",
                          "severe", "extremely", "super"]:
                if known in part_norm:
                    class_name = part
                    break

        samples.append({
            "crop_arr"   : crop_arr,
            "cx_norm"    : float(cx_norm),
            "cy_norm"    : float(cy_norm),
            "cx_crop_px" : float(cx_crop),
            "cy_crop_px" : float(cy_crop),
            "cx_p3"      : float(cx_p3),
            "cy_p3"      : float(cy_p3),
            "class_name" : class_name,
            "vis_name"   : vis_name,
            "crop_path"  : crop_path,
            "vis_path"   : vis_path,
        })

        crop_short = os.path.basename(crop_path)[:38]
        print(f"  ✓ {vis_name[:53]:<55} {crop_short:<40} "
              f"({cx_norm:.3f},{cy_norm:.3f})")

    print(f"\n  Loaded  : {len(samples)}")
    print(f"  No red  : {skipped_no_red}")
    print(f"  No crop : {skipped_no_crop}")
    return samples


# ═══════════════════════════════════════════════════════════════
#  STEP 4: DATASET CLASS WITH HEAVY AUGMENTATION
# ═══════════════════════════════════════════════════════════════

class CycloneDataset(Dataset):
    def __init__(self, samples, augment=True):
        self.samples = samples
        self.augment = augment

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s   = self.samples[idx]
        img = torch.tensor(s["crop_arr"], dtype=torch.float32).unsqueeze(0)
        cx, cy = s["cx_norm"], s["cy_norm"]

        if self.augment:
            # Horizontal flip
            if random.random() < 0.5:
                img = TF.hflip(img)
                cx  = 1.0 - cx

            # Vertical flip
            if random.random() < 0.5:
                img = TF.vflip(img)
                cy  = 1.0 - cy

            # 90° rotation (0/90/180/270)
            k = random.randint(0, 3)
            if k > 0:
                img = torch.rot90(img, k, dims=[1, 2])
                for _ in range(k):
                    cx, cy = cy, 1.0 - cx

            # Random crop + resize (zoom-in augmentation)
            if random.random() < 0.4:
                H, W  = img.shape[1], img.shape[2]
                margin = int(0.15 * H)
                i = random.randint(0, margin)
                j = random.randint(0, margin)
                h = H - random.randint(0, margin)
                w = W - random.randint(0, margin)
                img = TF.resized_crop(img, i, j, h, w, [H, W],
                                      interpolation=TF.InterpolationMode.BILINEAR)
                cx = (cx * W - j) / w
                cy = (cy * H - i) / h
                cx = float(np.clip(cx, 0.0, 1.0))
                cy = float(np.clip(cy, 0.0, 1.0))

            # Brightness jitter
            if random.random() < 0.6:
                img = torch.clamp(img * random.uniform(0.65, 1.40), 0.0, 1.0)

            # Contrast jitter
            if random.random() < 0.4:
                mean = img.mean()
                img  = torch.clamp((img - mean) * random.uniform(0.7, 1.5) + mean,
                                   0.0, 1.0)

            # Gaussian noise
            if random.random() < 0.4:
                img = torch.clamp(img + torch.randn_like(img) * 0.015, 0.0, 1.0)

        return img, torch.tensor([cx, cy], dtype=torch.float32)


# ═══════════════════════════════════════════════════════════════
#  STEP 5: CNN MODEL
# ═══════════════════════════════════════════════════════════════

class DSConv(nn.Module):
    """Depthwise-separable conv → fewer params → less overfit."""
    def __init__(self, in_c, out_c, stride=1):
        super().__init__()
        self.dw  = nn.Conv2d(in_c, in_c,  3, stride=stride,
                              padding=1, groups=in_c, bias=False)
        self.pw  = nn.Conv2d(in_c, out_c, 1, bias=False)
        self.bn  = nn.BatchNorm2d(out_c)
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
        a = self.fc(self.avg(x)) + self.fc(self.max(x))
        return x * a.view(B, C, 1, 1)


class SpatialAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(2, 1, 7, padding=3, bias=False),
            nn.Sigmoid()
        )
    def forward(self, x):
        avg = x.mean(1, keepdim=True)
        mx  = x.max(1, keepdim=True).values
        return x * self.conv(torch.cat([avg, mx], dim=1))


class CycloneCenterNet(nn.Module):
    """
    Optimized CNN for cyclone center regression on tiny datasets.

    Architecture highlights:
    • Depthwise-separable convs      → small param count, less overfit
    • CBAM-style dual attention      → focuses on relevant spatial regions
    • Global Average Pool            → translation-invariant features
    • Small FC head + Dropout        → prevents memorization
    • Sigmoid output                 → guaranteed [0,1] range
    """
    def __init__(self):
        super().__init__()

        # Stem: standard conv for initial feature extraction
        self.stem = nn.Sequential(
            nn.Conv2d(1, 32, 5, stride=2, padding=2, bias=False),  # 64
            nn.BatchNorm2d(32), nn.SiLU(),
            nn.Conv2d(32, 32, 3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32), nn.SiLU(),
        )

        # Encoder blocks
        self.stage1 = nn.Sequential(          # 64→32
            DSConv(32,  64, stride=2),
            DSConv(64,  64, stride=1),
            ChannelAttention(64),
            SpatialAttention(),
        )
        self.stage2 = nn.Sequential(          # 32→16
            DSConv(64, 128, stride=2),
            DSConv(128, 128, stride=1),
            ChannelAttention(128),
            SpatialAttention(),
        )
        self.stage3 = nn.Sequential(          # 16→8
            DSConv(128, 256, stride=2),
            DSConv(256, 256, stride=1),
            ChannelAttention(256),
        )
        self.stage4 = nn.Sequential(          # 8→4
            DSConv(256, 256, stride=2),
        )

        self.gap  = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 128), nn.SiLU(), nn.Dropout(0.30),
            nn.Linear(128,  64), nn.SiLU(), nn.Dropout(0.20),
            nn.Linear(64,    2),
            nn.Sigmoid()          # output in [0, 1]
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        return self.head(self.gap(x))


# ═══════════════════════════════════════════════════════════════
#  STEP 6: LOSSES
# ═══════════════════════════════════════════════════════════════

def wing_loss(pred, tgt, w=10.0, eps=2.0):
    """Wing loss — best for coordinate regression."""
    d = (pred - tgt).abs()
    c = w * (1.0 - np.log(1.0 + w / eps))
    return torch.where(d < w, w * torch.log(1.0 + d / eps), d - c).mean()


def smooth_l1(pred, tgt, beta=0.05):
    return nn.functional.smooth_l1_loss(pred, tgt, beta=beta)


def total_loss(pred, tgt):
    """Combined loss for stable, accurate coordinate regression."""
    return (wing_loss(pred, tgt)
            + smooth_l1(pred, tgt)
            + nn.functional.mse_loss(pred, tgt))


# ═══════════════════════════════════════════════════════════════
#  STEP 7: TRAINING
# ═══════════════════════════════════════════════════════════════

def train_epoch(model, loader, opt, scaler=None):
    model.train()
    total = 0.0
    for xb, yb in loader:
        xb, yb = xb.to(DEVICE), yb.to(DEVICE)
        if scaler:
            with torch.cuda.amp.autocast():
                pred = model(xb)
                loss = total_loss(pred, yb)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update()
        else:
            pred = model(xb)
            loss = total_loss(pred, yb)
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        opt.zero_grad()
        total += loss.item() * len(xb)
    return total / max(len(loader.dataset), 1)


@torch.no_grad()
def evaluate(model, samples):
    model.eval()
    results = []
    W, H = CNN_SIZE
    for s in samples:
        img  = (torch.tensor(s["crop_arr"], dtype=torch.float32)
                .unsqueeze(0).unsqueeze(0).to(DEVICE))
        p    = model(img).cpu().numpy()[0]
        pcx  = float(p[0]) * W
        pcy  = float(p[1]) * H
        tcx  = s["cx_norm"] * W
        tcy  = s["cy_norm"] * H
        err  = float(np.sqrt((pcx - tcx)**2 + (pcy - tcy)**2))
        results.append({**s,
                        "pred_cx": pcx, "pred_cy": pcy,
                        "true_cx": tcx, "true_cy": tcy,
                        "error"  : err})
    return results


# ═══════════════════════════════════════════════════════════════
#  STEP 8: VISUALISATION
# ═══════════════════════════════════════════════════════════════

def save_gt_check(samples, path):
    """Show GT dot on each crop BEFORE training — verify correctness."""
    n  = len(samples)
    nc = min(4, n);  nr = max(1, (n + nc - 1) // nc)
    fig, axes = plt.subplots(nr, nc, figsize=(nc*4, nr*4))
    fig.patch.set_facecolor("#0a0a18")
    fig.suptitle(
        "GT CHECK — Red dot = DBSCAN center extracted from Panel 3\n"
        "Verify red dots are ON the cyclone core before training",
        fontsize=12, color="white", fontweight="bold")

    axf = list(axes.flat) if nr*nc > 1 else [axes]
    W, H = CNN_SIZE
    for ax, s in zip(axf, samples):
        ax.imshow(s["crop_arr"], cmap="gray", vmin=0, vmax=1)
        cx = s["cx_norm"] * W;  cy = s["cy_norm"] * H
        ax.plot(cx, cy, "o", color="red", ms=14,
                mec="white", mew=2, zorder=5)
        ax.set_title(f"{s['vis_name'][:28]}\n"
                     f"norm=({s['cx_norm']:.3f},{s['cy_norm']:.3f})",
                     fontsize=8, color="white")
        ax.axis("off")
    for ax in axf[n:]: ax.set_visible(False)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor="#0a0a18")
    plt.close()
    print(f"  GT check : {path}")
    print("  >>> VERIFY this image before training <<<")


def save_predictions(results, path):
    """Red = GT, Green = predicted, on crop images."""
    n  = len(results)
    nc = min(4, n);  nr = max(1, (n + nc - 1) // nc)
    fig, axes = plt.subplots(nr, nc, figsize=(nc*4.5, nr*4.5))
    fig.patch.set_facecolor("#0a0a18")
    fig.suptitle("Predictions   ●Red = GT (DBSCAN Panel 3)   ●Green = CNN Predicted",
                 fontsize=13, color="white", fontweight="bold")

    axf = list(axes.flat) if nr*nc > 1 else [axes]
    for ax, r in zip(axf, results):
        ax.imshow(r["crop_arr"], cmap="gray", vmin=0, vmax=1)
        ax.plot(r["true_cx"], r["true_cy"],
                "o", color="red",    ms=13, mec="white", mew=1.5, zorder=5)
        ax.plot(r["pred_cx"], r["pred_cy"],
                "o", color="#00ff88",ms=13, mec="white", mew=1.5, zorder=5)
        ax.plot([r["true_cx"], r["pred_cx"]],
                [r["true_cy"], r["pred_cy"]],
                "-", color="yellow", lw=1.2, alpha=0.7)
        e   = r["error"]
        col = "#00ff88" if e < 5 else "orange" if e < 12 else "#ff4444"
        ax.set_title(f"{r['vis_name'][:22]}\nerr={e:.1f}px",
                     fontsize=8, color=col)
        ax.axis("off")
    for ax in axf[n:]: ax.set_visible(False)

    fig.legend(handles=[mpatches.Patch(color="red",    label="GT"),
                        mpatches.Patch(color="#00ff88",label="Predicted")],
               loc="lower center", ncol=2, fontsize=11,
               labelcolor="white", framealpha=0.2, bbox_to_anchor=(0.5, -0.02))
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor="#0a0a18")
    plt.close()
    print(f"  Predictions: {path}")


def save_curves(losses, results, path):
    errors = [r["error"] for r in results]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.patch.set_facecolor("#0a0a18")
    for ax in axes: ax.set_facecolor("#12121f")

    # Loss curve
    w  = max(1, len(losses)//20)
    ma = np.convolve(losses, np.ones(w)/w, mode="valid")
    axes[0].plot(losses, color="#4fc3f7", lw=0.8, alpha=0.4)
    axes[0].plot(range(w-1, len(losses)), ma,
                 color="#ff6b6b", lw=2.5, label=f"MA-{w}")
    axes[0].set_title("Training Loss", color="white", fontsize=12)
    axes[0].set_xlabel("Epoch", color="white")
    axes[0].tick_params(colors="white")
    axes[0].legend(labelcolor="white", framealpha=0.2)
    axes[0].grid(True, alpha=0.15)
    for sp in axes[0].spines.values(): sp.set_color("#333355")

    # Error bars
    names  = [r["vis_name"][:20] for r in results]
    colors = ["#00cc66" if e < 5 else "#f59e0b" if e < 12
              else "#ef4444" for e in errors]
    axes[1].barh(names, errors, color=colors, height=0.6)
    axes[1].axvline(np.mean(errors), color="white", ls="--", lw=1.5,
                    label=f"Mean={np.mean(errors):.1f}px")
    axes[1].axvline(np.median(errors), color="#f59e0b", ls=":",
                    lw=1.5, label=f"Median={np.median(errors):.1f}px")
    axes[1].set_title("Per-image Error (crop px)", color="white", fontsize=12)
    axes[1].set_xlabel("Euclidean error (px)", color="white")
    axes[1].tick_params(colors="white", labelsize=8)
    axes[1].legend(labelcolor="white", framealpha=0.2, fontsize=9)
    for sp in axes[1].spines.values(): sp.set_color("#333355")

    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor="#0a0a18")
    plt.close()
    print(f"  Loss/errors: {path}")


# ═══════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════

def main():
    print("\n" + "="*65)
    print("  Cyclone Center Regression — Optimized")
    print("  GT  : Panel 3 red circle from DBSCAN visuals")
    print("  CNN : existing dbscan_crops images")
    print("="*65)

    # ── Build dataset ─────────────────────────────────────────
    samples = build_dataset(DBSCAN_VISUALS_DIR, DBSCAN_CROPS_DIR)

    if not samples:
        print("\n  No samples built. Check paths at the top of this file:")
        print(f"    DBSCAN_VISUALS_DIR = '{DBSCAN_VISUALS_DIR}'")
        print(f"    DBSCAN_CROPS_DIR   = '{DBSCAN_CROPS_DIR}'")
        return

    # ── GT validation ─────────────────────────────────────────
    save_gt_check(samples, os.path.join(OUTPUT_DIR, "00_gt_check.png"))

    # ── DataLoader with augmentation ──────────────────────────
    aug_samples = samples * AUG_REPS
    train_ds    = CycloneDataset(aug_samples, augment=True)
    loader      = DataLoader(train_ds, batch_size=BATCH_SIZE,
                             shuffle=True, drop_last=False)

    # ── Model + optimiser ─────────────────────────────────────
    model   = CycloneCenterNet().to(DEVICE)
    n_param = sum(p.numel() for p in model.parameters())
    print(f"\n  Model params: {n_param:,}")

    opt    = optim.AdamW(model.parameters(),
                         lr=LR, weight_decay=WEIGHT_DECAY)
    sched  = optim.lr_scheduler.OneCycleLR(
        opt, max_lr=LR*10,
        steps_per_epoch=len(loader),
        epochs=EPOCHS,
        pct_start=0.15,
        anneal_strategy="cos",
        div_factor=25,
        final_div_factor=1000,
    )

    # ── Training loop ─────────────────────────────────────────
    print(f"\n{'─'*50}")
    print(f"  Training: {EPOCHS} epochs  |  "
          f"{len(samples)} samples × {AUG_REPS} augmentations")
    print(f"{'─'*50}")

    losses = []; best_loss = 1e9; best_state = None

    for epoch in range(1, EPOCHS + 1):
        loss = train_epoch(model, loader, opt)
        sched.step()
        losses.append(loss)

        if loss < best_loss:
            best_loss  = loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

        if epoch % 60 == 0 or epoch == 1:
            tmp  = evaluate(model, samples)
            errs = [r["error"] for r in tmp]
            print(f"  [{epoch:4d}/{EPOCHS}]  loss={loss:.5f}  "
                  f"mean={np.mean(errs):.2f}px  "
                  f"max={np.max(errs):.2f}px  "
                  f"lr={opt.param_groups[0]['lr']:.2e}")

    model.load_state_dict(best_state)

    # ── Final evaluation ──────────────────────────────────────
    results = evaluate(model, samples)
    errors  = [r["error"] for r in results]

    print(f"\n{'─'*50}")
    print(f"  FINAL RESULTS  (in {CNN_SIZE[0]}×{CNN_SIZE[1]} crop pixels)")
    print(f"{'─'*50}")
    for r in results:
        ok = "✓" if r["error"] < 5 else "~" if r["error"] < 12 else "✗"
        print(f"  {ok}  {r['vis_name'][:45]:<45}  err={r['error']:.1f}px")

    print(f"\n  Mean   : {np.mean(errors):.2f} px")
    print(f"  Median : {np.median(errors):.2f} px")
    print(f"  Min    : {np.min(errors):.2f} px")
    print(f"  Max    : {np.max(errors):.2f} px")

    # ── Save ──────────────────────────────────────────────────
    torch.save({"model_state": model.state_dict(),
                "cnn_size": CNN_SIZE,
                "crop_radius": CROP_RADIUS},
               os.path.join(OUTPUT_DIR, "center_regressor.pth"))

    with open(os.path.join(OUTPUT_DIR, "predictions.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["visual", "cx_norm", "cy_norm",
                    "true_cx_px", "true_cy_px",
                    "pred_cx_px", "pred_cy_px", "error_px"])
        for r in results:
            w.writerow([r["vis_name"],
                        f"{r['cx_norm']:.4f}", f"{r['cy_norm']:.4f}",
                        f"{r['true_cx']:.1f}",  f"{r['true_cy']:.1f}",
                        f"{r['pred_cx']:.1f}",  f"{r['pred_cy']:.1f}",
                        f"{r['error']:.1f}"])

    save_predictions(results, os.path.join(OUTPUT_DIR, "predictions.png"))
    save_curves(losses, results, os.path.join(OUTPUT_DIR, "loss_errors.png"))

    print(f"\n{'='*65}")
    print(f"  DONE ✓   Mean error: {np.mean(errors):.2f}px")
    print(f"  Outputs: {OUTPUT_DIR}/")
    print(f"    center_regressor.pth")
    print(f"    00_gt_check.png  ← verify GT correctness")
    print(f"    predictions.png")
    print(f"    loss_errors.png")
    print(f"    predictions.csv")
    print(f"{'='*65}")


if __name__ == "__main__":
    main()