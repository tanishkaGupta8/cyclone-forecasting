"""
============================================================
  Stage 3 — Spatial-Attention CNN Regressor Model & Trainer
  Collaborative Pipeline: IIT Patna & IMD Bhopal Project

  Key Architecture Components:
  1. 4-Stage ConvNet: Feature extraction backbone for cloud top gradients & eye wall geometry.
  2. Dual Spatial-Channel Attention: Squeeze-and-Excitation / Spatial Attention focus on core convection.
  3. Continuous Regression Head: Predicts (dx_hat, dy_hat) relative offsets in range [-0.5, 0.5].
  4. Robust Loss Function: Smooth L1 (Huber) loss for outlier-resistant training.
============================================================
"""

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

MODEL_WEIGHTS_PATH = "stage3_cnn_weights.pth"


# ─────────────────────────────────────────────
#  1. DUAL CHANNEL & SPATIAL ATTENTION MODULE
# ─────────────────────────────────────────────
class SpatialChannelAttention(nn.Module):
    """CBAM-style Spatial and Channel Attention for Convective Feature Maps."""
    def __init__(self, in_channels, reduction=16):
        super(SpatialChannelAttention, self).__init__()
        # Channel Attention
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // reduction, 1, bias=False),
            nn.ReLU(),
            nn.Conv2d(in_channels // reduction, in_channels, 1, bias=False)
        )
        self.sigmoid_channel = nn.Sigmoid()

        # Spatial Attention
        self.conv_spatial = nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False)
        self.sigmoid_spatial = nn.Sigmoid()

    def forward(self, x):
        # Channel Attention
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        channel_att = self.sigmoid_channel(avg_out + max_out)
        x = x * channel_att

        # Spatial Attention
        avg_spatial = torch.mean(x, dim=1, keepdim=True)
        max_spatial, _ = torch.max(x, dim=1, keepdim=True)
        spatial_in = torch.cat([avg_spatial, max_spatial], dim=1)
        spatial_att = self.sigmoid_spatial(self.conv_spatial(spatial_in))
        x = x * spatial_att

        return x


# ─────────────────────────────────────────────
#  2. CYCLONE CENTER CNN REGRESSOR ARCHITECTURE
# ─────────────────────────────────────────────
class CycloneCenterCNN(nn.Module):
    """Lightweight Attention CNN for sub-pixel cyclone center offset regression."""
    def __init__(self):
        super(CycloneCenterCNN, self).__init__()

        # Conv Block 1: 128x128 -> 64x64
        self.layer1 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.1, inplace=True),
            nn.MaxPool2d(2, 2)
        )

        # Conv Block 2: 64x64 -> 32x32
        self.layer2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.1, inplace=True),
            nn.MaxPool2d(2, 2)
        )

        # Conv Block 3 + Attention: 32x32 -> 16x16
        self.layer3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.1, inplace=True),
            nn.MaxPool2d(2, 2)
        )
        self.attention = SpatialChannelAttention(128, reduction=16)

        # Conv Block 4: 16x16 -> 8x8 -> AdaptivePool (4x4)
        self.layer4 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.1, inplace=True),
            nn.AdaptiveAvgPool2d((4, 4))
        )

        # Dense Regression Head: 256*4*4 = 4096 -> 2 (dx, dy)
        self.regressor = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 4 * 4, 256),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, 64),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Dropout(0.2),
            nn.Linear(64, 2)
        )

    def forward(self, x):
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.attention(x)
        x = self.layer4(x)
        out = self.regressor(x)
        return out


# ─────────────────────────────────────────────
#  3. MODEL TRAINER
# ─────────────────────────────────────────────
def train_stage3_cnn(dataset, epochs=60, batch_size=16, lr=1e-3, save_path=MODEL_WEIGHTS_PATH):
    """
    Trains CycloneCenterCNN regressor on augmented ROI dataset.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  Stage 3 Training Device: {device}")

    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=False)
    model = CycloneCenterCNN().to(device)

    criterion = nn.SmoothL1Loss()
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    best_loss = float("inf")

    print(f"  Starting CNN Training for {epochs} epochs ({len(dataset)} augmented samples per epoch) ...")
    model.train()

    for epoch in range(epochs):
        epoch_loss = 0.0
        count = 0

        for patches, offsets, _ in dataloader:
            patches = patches.to(device)
            offsets = offsets.to(device)

            optimizer.zero_grad()
            predictions = model(patches)
            loss = criterion(predictions, offsets)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item() * patches.size(0)
            count += patches.size(0)

        scheduler.step()
        avg_loss = epoch_loss / max(1, count)

        if (epoch + 1) % 10 == 0 or epoch == 0 or epoch == epochs - 1:
            print(f"    Epoch [{epoch+1:2d}/{epochs}]  Loss: {avg_loss:.6f}  LR: {scheduler.get_last_lr()[0]:.6f}")

        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(model.state_dict(), save_path)

    print(f"  Stage 3 Training Complete. Best Loss: {best_loss:.6f}")
    print(f"  Saved CNN Weights: {save_path}\n")
    return model


def load_trained_stage3_model(weights_path=MODEL_WEIGHTS_PATH):
    """Loads pre-trained Stage 3 CNN weights for inference."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CycloneCenterCNN().to(device)
    if os.path.exists(weights_path):
        model.load_state_dict(torch.load(weights_path, map_location=device))
        print(f"  Loaded Stage 3 CNN Weights from {weights_path}")
    else:
        print(f"  Warning: {weights_path} not found. Using randomly initialized weights.")
    model.eval()
    return model, device
