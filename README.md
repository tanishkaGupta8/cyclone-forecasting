# Cyclone Forecasting: Multi-Stage Deep Learning & Spatial Attention Pipeline

A high-precision end-to-end cyclone center localization and intensity analysis pipeline developed as part of a collaborative research project (IIT Patna & IMD Bhopal).

## 📌 Features

- **Stage 1: Genetic DBSCAN Clustering**: Coarse cyclone eye/core centroid detection based on cloud-top temperature gradient patterns and spatial density.
- **Stage 2: ROI Extraction & Dataset Builder**: Extract standardized $128 \times 128$ Region-of-Interest (ROI) patches around candidate centroids with sub-pixel offset target calculation.
- **Stage 3: Spatial-Channel Attention CNN Regressor**: Deep Convolutional Neural Network with CBAM (Convolutional Block Attention Module) mechanism for predicting sub-pixel center offset fine-tuning ($\hat{dx}, \hat{dy}$).
- **End-to-End Pipeline**: Fully integrated pipeline for coarse-to-fine localization and ROI export ready for downstream classification models.

## 📁 Repository Structure

```
cyclone-forecasting/
├── GeneticClusteringDBSCAN.py      # Stage 1: Genetic DBSCAN coarse localization
├── stage2_roi_dataset.py           # Stage 2: ROI patch extraction & dataset loader
├── stage3_cnn_regressor.py          # Stage 3: CBAM Spatial-Attention CNN Regressor
├── run_stage2_stage3_pipeline.py    # Main execution pipeline (Stage 1 -> Stage 2 -> Stage 3)
├── claude_regression.py            # Baseline regression models for comparative evaluation
├── claude_regression_optimized.py  # Optimized baseline regression module
├── print_benchmark_summary.py      # Benchmarking script for evaluation metrics
├── stage3_cnn_weights.pth          # Pretrained weights for Stage 3 CNN Regressor
├── data/                           # Sample satellite imagery dataset (training & target)
├── .gitignore                      # Git ignore file
└── README.md                       # Project documentation
```

## ⚙️ Architecture & Pipeline Workflow

1. **Stage 1 Coarse Localization**: Reads satellite thermal/IR imagery, extracts convective features, and runs Genetic DBSCAN to find candidate eye cluster centroids.
2. **Stage 2 Patch Crop**: Extracts $128 \times 128$ bounding patches centered at the coarse estimates and computes ground-truth offset targets.
3. **Stage 3 Sub-pixel Refinement**: Passes ROI patches through the 4-stage Spatial-Channel Attention CNN to output residual coordinate adjustments ($\hat{dx}, \hat{dy}$).
4. **Final Refined Output**: Combines coarse coordinates and predicted offsets to produce high-precision cyclone eye coordinates ($x_{\text{refined}}, y_{\text{refined}}$).

## 🚀 Getting Started

### 1. Prerequisites

- Python 3.8+
- PyTorch
- OpenCV (`opencv-python`)
- NumPy, Matplotlib, Scikit-learn, SciPy

### 2. Run Pipeline

Execute the end-to-end training and inference pipeline:

```bash
python run_stage2_stage3_pipeline.py
```

### 3. Evaluate Benchmark

Print model performance metrics and benchmark comparison:

```bash
python print_benchmark_summary.py
```

## 🔬 Research & Collaboration

Developed in collaboration with **IIT Patna** & **IMD Bhopal** for satellite-based tropical cyclone center detection and intensity tracking.
