"""
============================================================
  Stage 2 — ROI Dataset & Online Spatial Augmentation Engine
  Collaborative Pipeline: IIT Patna & IMD Bhopal Project

  Key Features:
  1. Standardized ROI Extraction: Standardizes Stage 1 crops into fixed 128x128 patches.
  2. Target Offset Calculation: Computes relative offsets (dx, dy) = (x_gt - x_stage1, y_gt - y_stage1) / 128.
  3. Online Synchronized Augmentation: Rotates/flips ROI patches while correctly transforming target offset vectors.
  4. Dataset Expansion: Expands 12 training samples into 300+ diverse samples per epoch.
============================================================
"""

import os
import random
import numpy as np
import cv2
import torch
from torch.utils.data import Dataset

PATCH_SIZE = 128


def extract_roi_patch(gray_img, cx, cy, patch_size=PATCH_SIZE):
    """
    Extracts a (patch_size x patch_size) ROI patch centered around (cx, cy).
    Uses reflection padding if the patch bounds exceed image borders.
    """
    H, W = gray_img.shape[:2]
    half = patch_size // 2

    x1 = int(round(cx)) - half
    y1 = int(round(cy)) - half
    x2 = x1 + patch_size
    y2 = y1 + patch_size

    # Calculate padding needed if x1, y1, x2, y2 fall outside [0, W] x [0, H]
    pad_left   = max(0, -x1)
    pad_top    = max(0, -y1)
    pad_right  = max(0, x2 - W)
    pad_bottom = max(0, y2 - H)

    # Sub-image coordinates clamped to image bounds
    src_x1 = max(0, x1)
    src_y1 = max(0, y1)
    src_x2 = min(W, x2)
    src_y2 = min(H, y2)

    cropped = gray_img[src_y1:src_y2, src_x1:src_x2]

    # Apply reflection border padding if needed
    if pad_left > 0 or pad_top > 0 or pad_right > 0 or pad_bottom > 0:
        patch = cv2.copyMakeBorder(cropped, pad_top, pad_bottom, pad_left, pad_right, cv2.BORDER_REFLECT)
    else:
        patch = cropped

    # Guarantee exact patch_size x patch_size dimensions
    if patch.shape[0] != patch_size or patch.shape[1] != patch_size:
        patch = cv2.resize(patch, (patch_size, patch_size), interpolation=cv2.INTER_AREA)

    return patch.astype(np.float32)


def compute_target_offset(cx_stage1, cy_stage1, cx_gt, cy_gt, patch_size=PATCH_SIZE):
    """
    Calculates normalized offset targets (dx, dy) in range [-0.5, 0.5] relative to patch scale.
    dx = (x_gt - x_stage1) / patch_size
    dy = (y_gt - y_stage1) / patch_size
    """
    dx = (cx_gt - cx_stage1) / float(patch_size)
    dy = (cy_gt - cy_stage1) / float(patch_size)
    return np.array([dx, dy], dtype=np.float32)


class CycloneROIDataset(Dataset):
    """
    PyTorch Dataset for Stage 3 CNN Regression.
    Generates online synchronized spatial augmentations.
    """
    def __init__(self, samples, is_training=True, augment_factor=25, patch_size=PATCH_SIZE):
        """
        samples: list of dicts with keys:
                 'patch': (128, 128) float32 numpy array
                 'offset': (2,) float32 numpy array [dx, dy]
                 'img_name': str
        """
        self.samples = samples
        self.is_training = is_training
        self.augment_factor = augment_factor if is_training else 1
        self.patch_size = patch_size

    def __len__(self):
        return len(self.samples) * self.augment_factor

    def __getitem__(self, idx):
        sample_idx = idx % len(self.samples)
        sample = self.samples[sample_idx]

        patch  = sample['patch'].copy()
        offset = sample['offset'].copy()  # [dx, dy]

        if self.is_training:
            patch, offset = self._apply_augmentation(patch, offset)

        # Normalize patch to [0, 1] range & add channel dimension: (1, 128, 128)
        patch_tensor  = torch.from_numpy(patch).unsqueeze(0).float()
        offset_tensor = torch.from_numpy(offset).float()

        return patch_tensor, offset_tensor, sample.get('img_name', f'sample_{sample_idx}')

    def _apply_augmentation(self, patch, offset):
        dx, dy = offset[0], offset[1]

        # 1. Random 90-degree Rotation
        k = random.choice([0, 1, 2, 3])
        if k > 0:
            patch = np.rot90(patch, k=k).copy()
            for _ in range(k):
                # 90 deg counter-clockwise rotation of vector (dx, dy) -> (-dy, dx)
                dx, dy = -dy, dx

        # 2. Random Horizontal Flip
        if random.random() < 0.5:
            patch = np.fliplr(patch).copy()
            dx = -dx

        # 3. Random Vertical Flip
        if random.random() < 0.5:
            patch = np.flipud(patch).copy()
            dy = -dy

        # 4. Random Intensity Scaling (Contrast Jitter)
        if random.random() < 0.5:
            factor = random.uniform(0.85, 1.15)
            patch = np.clip(patch * factor, 0.0, 1.0)

        # 5. Random Sub-pixel Translation Shift (+/- 6 pixels)
        if random.random() < 0.5:
            shift_x = random.randint(-6, 6)
            shift_y = random.randint(-6, 6)

            M = np.float32([[1, 0, shift_x], [0, 1, shift_y]])
            patch = cv2.warpAffine(patch, M, (self.patch_size, self.patch_size), borderMode=cv2.BORDER_REFLECT)

            # Adjust offset targets according to spatial translation shift
            dx -= float(shift_x) / float(self.patch_size)
            dy -= float(shift_y) / float(self.patch_size)

        updated_offset = np.array([dx, dy], dtype=np.float32)
        return patch, updated_offset
